"""Deep Q-learning with a Hierarchical Reasoning Model (HRM) over lattice-site tokens.

The HRM (Wang et al., 2025) is a pure-PyTorch port of graph_mixer/hrm.py from
neogyk/ParticleVIT-Mixer. Here it reasons over one token per lattice site plus a
global budget token, without a causal mask. Each joint beam command is scored from
the final states of its origin and destination sites, the global token and a vector
of command features (progress if the swap succeeds, synthetic outcome rates, dose).
Training is Double DQN with a replay buffer and a soft-updated target network.
Every interaction goes through env.reset and env.step.
"""
from contextlib import nullcontext
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from torch import nn

from atomfab_gym import decode_action, silicon_sites

FORMAT = "atomfab-hrm-q-v1"

HRM_Q_DEFAULTS = dict(
    # HRM over site tokens
    dim=64, heads=4,
    depth=1,              # Transformer blocks inside each reasoning module
    levels=2,             # Hierarchy: low (fast) ... high (slow)
    period=2,             # A level runs once per `period` updates of the level below
    cycles=2,             # High-level updates per forward pass (N in the HRM paper)
    one_step_grad=True,   # Backpropagate only through the final update (HRM 1-step gradient)
    dropout=0.,
    # Double DQN
    gamma=0.95, lr=1e-3, weight_decay=1e-5, batch_size=64, grad_clip=1.0,
    warmup=128,           # Beam commands before the first update
    updates_per_step=1, target_tau=0.02,
    epsilon_start=1.0, epsilon_end=0.05, epsilon_fraction=0.6,
)


# ----------------------------------------------------------------- observations

@lru_cache(maxsize=8)
def _hops(neighbor_bytes, protected_bytes, targets):
    neighbors = np.frombuffer(neighbor_bytes, np.int32).reshape(-1, 3)
    protected = np.frombuffer(protected_bytes, np.int8).astype(bool)
    origins, directions = np.where(neighbors >= 0)
    destinations = neighbors[origins, directions]
    allowed = ~(protected[origins] | protected[destinations])
    n = len(neighbors)
    graph = csr_matrix((np.ones(allowed.sum()), (origins[allowed], destinations[allowed])), shape=(n, n))
    hops = shortest_path(graph, directed=False, unweighted=True, indices=list(targets)).T
    hops = np.where(np.isfinite(hops), hops, 1e3)
    hops.flags.writeable = False
    return hops


def hop_table(obs):
    """Editable-graph hops from every site to every target site (N × K)."""
    return _hops(np.ascontiguousarray(obs["neighbors"], np.int32).tobytes(),
                 np.ascontiguousarray(obs["protected"], np.int8).tobytes(),
                 tuple(np.flatnonzero(obs["target_si"][0]).tolist()))


def matching(hops, sites):
    costs = hops[list(sites)]
    return float(costs[linear_sum_assignment(costs)].sum())


SITE_FEATURES, GLOBAL_FEATURES, COMMAND_FEATURES = 9, 4, 13


class Encoder:
    """Turn an observation into site, global and per-command arrays.

    Site: Si, target, protected, filled target, hops to nearest target, exchange and
    damage rate at one unit, JAX MD force and speed on the occupant.
    Command (one row per joint action): legal, dose one-hot, hop reduction if the
    intended swap succeeds, destination and origin on target, the four synthetic
    outcome rates at that site and dose, expected hop reduction, remaining exposure.
    """

    def __init__(self, si_slots, max_actions, max_exposure):
        self.si_slots, self.max_actions, self.max_exposure = si_slots, max_actions, max_exposure

    def __call__(self, obs):
        hops = hop_table(obs)
        si = obs["si_at_site"].astype(np.float32)
        target = obs["target_si"][0].astype(np.float32)
        n, K = len(si), max(1., target.sum())
        rates = obs["site_rates"]
        site = np.zeros((n, SITE_FEATURES), np.float32)
        site[:, 0], site[:, 1], site[:, 2], site[:, 3] = si, target, obs["protected"], si * target
        site[:, 4] = np.minimum(hops.min(axis=1), 8) / 8
        site[:, 5], site[:, 6] = rates[:, 0, 0], rates[:, 0, 2]
        if "forces" in obs:
            occupant = obs["atom_at_site"]
            site[:, 7] = np.tanh(np.linalg.norm(np.asarray(obs["forces"])[occupant], axis=1) / 5)
            site[:, 8] = np.tanh(10 * np.linalg.norm(np.asarray(obs["velocities"])[occupant], axis=1))
        sites = silicon_sites(obs)
        now = matching(hops, sites) if sites else 0.
        budget = obs["budget"].astype(np.float32)
        glob = np.array([budget[0] / self.max_actions, budget[1] / self.max_exposure,
                         min(now, 4 * K) / (4 * K), (si * target).sum() / K], np.float32)
        A = 9 * self.si_slots
        mask = obs["action_mask"].astype(bool)
        command = np.zeros((A, COMMAND_FEATURES), np.float32)
        origin, dest = np.zeros(A, np.int64), np.zeros(A, np.int64)
        progress = {}
        for a in np.flatnonzero(mask):
            slot, direction, dose = decode_action(int(a))
            o = sites[slot]
            d = int(obs["neighbors"][o, direction])
            if (slot, d) not in progress:
                moved = list(sites)
                moved[slot] = d
                progress[slot, d] = now - matching(hops, moved)
            gain = progress[slot, d]
            r = rates[d, dose - 1]
            command[a] = (1, dose == 1, dose == 2, dose == 3, gain, target[d], target[o],
                          *r, r[0] * gain, (budget[1] - dose) / self.max_exposure)
            origin[a], dest[a] = o, d
        return dict(site=site, glob=glob, command=command, mask=mask, origin=origin, dest=dest)


def stack(encoded):
    return {k: torch.as_tensor(np.stack([e[k] for e in encoded])) for k in encoded[0]}


# ------------------------------------------------------------------------- HRM

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class Block(nn.Module):
    """Pre-norm self-attention and MLP. mask=None lets every site read every site."""

    def __init__(self, dim, heads, dropout):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads, self.dropout = heads, dropout
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, T, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                           dropout_p=self.dropout if self.training else 0.)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.mlp(self.norm2(x)))


class Reasoner(nn.Module):
    """One recurrent module of the hierarchy: a short stack of attention blocks."""

    def __init__(self, dim, heads, depth, dropout):
        super().__init__()
        self.blocks = nn.ModuleList(Block(dim, heads, dropout) for _ in range(depth))
        self.norm = RMSNorm(dim)

    def forward(self, x, mask=None):
        for block in self.blocks:
            x = block(x, mask)
        return self.norm(x)


class CombineHiddens(nn.Module):
    """Normalize, concatenate and project [input, z_level, ..., z_top] into one stream.

    The reference zips its norms with *all* hiddens instead of the selected slice,
    so higher levels received the wrong streams. Here norms follow the slice.
    """

    def __init__(self, dim, count):
        super().__init__()
        self.norms = nn.ModuleList(RMSNorm(dim) for _ in range(count))
        self.proj = nn.Linear(dim * count, dim, bias=False)

    def forward(self, streams):
        assert len(streams) == len(self.norms)
        return self.proj(torch.cat([norm(s) for norm, s in zip(self.norms, streams)], dim=-1))


class HRM(nn.Module):
    """Hierarchical reasoning over a token sequence.

    Level 0 updates every iteration, level i every period**i iterations, for
    cycles * period**(levels-1) iterations. Level i reads (tokens, z_0, ..., z_top)[i:].
    With one_step_grad, all but the last iteration run without autograd.
    """

    def __init__(self, dim, *, heads=4, depth=1, levels=2, period=2, cycles=2,
                 dropout=0., one_step_grad=True):
        super().__init__()
        if levels < 1 or period < 1 or cycles < 1:
            raise ValueError("levels, period and cycles must be positive")
        self.networks = nn.ModuleList(Reasoner(dim, heads, depth, dropout) for _ in range(levels))
        self.every = [period ** i for i in range(levels)]
        self.combiners = nn.ModuleList(CombineHiddens(dim, levels + 1 - i) for i in range(levels))
        self.init = nn.Parameter(torch.zeros(levels, dim))
        self.cycles, self.one_step_grad = cycles, one_step_grad

    def forward(self, tokens, mask=None, cycles=None):
        hidden = [self.init[i].expand_as(tokens) for i in range(len(self.networks))]
        total = (cycles or self.cycles) * self.every[-1]
        for index in range(total):
            last = index == total - 1
            with torch.no_grad() if self.one_step_grad and not last else nullcontext():
                for level, (network, combine, every) in enumerate(zip(self.networks, self.combiners, self.every)):
                    if (index + 1) % every:
                        continue
                    hidden[level] = network(combine([tokens, *hidden][level:]), mask)
        return hidden[-1]


class HRMQNetwork(nn.Module):
    """Q(s, command) from HRM states of the command's origin and destination sites."""

    def __init__(self, n_sites, *, dim=64, heads=4, depth=1, levels=2, period=2, cycles=2,
                 dropout=0., one_step_grad=True):
        super().__init__()
        self.site = nn.Sequential(nn.Linear(SITE_FEATURES, dim), nn.GELU(), nn.Linear(dim, dim))
        self.where = nn.Embedding(n_sites, dim)  # site identity on the fixed lattice
        self.glob = nn.Linear(GLOBAL_FEATURES, dim)
        self.hrm = HRM(dim, heads=heads, depth=depth, levels=levels, period=period, cycles=cycles,
                       dropout=dropout, one_step_grad=one_step_grad)
        self.command = nn.Sequential(nn.Linear(COMMAND_FEATURES, dim), nn.GELU(), nn.Linear(dim, dim))
        self.q = nn.Sequential(nn.Linear(4 * dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, 1))

    def forward(self, site, glob, command, origin, dest, **_):
        B, n, _ = site.shape
        sites = self.site(site) + self.where.weight[None, :n]
        hidden = self.hrm(torch.cat([self.glob(glob)[:, None], sites], dim=1))
        g, s = hidden[:, 0], hidden[:, 1:]
        D = s.shape[-1]
        pick = lambda index: s.gather(1, index[..., None].expand(-1, -1, D))
        x = torch.cat([pick(origin), pick(dest), g[:, None].expand(-1, origin.shape[1], -1),
                       self.command(command)], dim=-1)
        return self.q(x).squeeze(-1)


# ------------------------------------------------------------------------ agent

class HRMQAgent:
    """Greedy (argmax) policy over the masked Q values of a trained HRM Q network."""

    def __init__(self, network, config):
        self.network, self.config = network.eval(), config
        self.encode = Encoder(config["si_slots"], config["max_actions"], config["max_exposure"])
        self.log = {}

    def q_values(self, obs):
        with torch.no_grad():
            return self.network(**stack([self.encode(obs)]))[0].numpy().astype(np.float64)

    def __call__(self, obs):
        legal = np.flatnonzero(obs["action_mask"])
        return int(legal[np.argmax(self.q_values(obs)[legal])])

    @classmethod
    def train(cls, env, *, steps, seed, **overrides):
        unknown = set(overrides) - set(HRM_Q_DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown HRM-Q settings {sorted(unknown)}")
        cfg = HRM_Q_DEFAULTS | overrides
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        base = env.unwrapped
        obs, _ = env.reset(seed=seed)
        cfg.update(si_slots=int(base.si_slots), max_actions=int(base.settings.actions),
                   max_exposure=int(base.settings.exposure), n_sites=int(len(obs["si_at_site"])),
                   steps=int(steps), seed=int(seed))
        network = HRMQNetwork(cfg["n_sites"], **{k: cfg[k] for k in (
            "dim", "heads", "depth", "levels", "period", "cycles", "dropout", "one_step_grad")})
        target = deepcopy(network).eval()
        agent = cls(network, cfg)
        optimizer = torch.optim.AdamW(network.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        replay, log = [], dict(loss=[], episodes=[], epsilon=[])
        started, state, ret, length = perf_counter(), agent.encode(obs), 0., 0
        decay = max(1, int(cfg["epsilon_fraction"] * steps))
        for step in range(steps):
            epsilon = cfg["epsilon_end"] + (cfg["epsilon_start"] - cfg["epsilon_end"]) * max(0., 1 - step / decay)
            legal = np.flatnonzero(obs["action_mask"])
            if rng.random() < epsilon:
                action = int(rng.choice(legal))
            else:
                network.eval()
                with torch.no_grad():
                    q = network(**stack([state]))[0].numpy()
                action = int(legal[np.argmax(q[legal])])
            obs, reward, done, cut, info = env.step(action)
            following = agent.encode(obs)
            replay.append((state, action, float(reward), following, bool(done or cut)))
            ret, length = ret + reward, length + 1
            if done or cut:
                log["episodes"].append(dict(step=step + 1, ret=float(ret), length=length,
                                            success=bool(info["success"]), epsilon=epsilon))
                obs, _ = env.reset()
                following, ret, length = agent.encode(obs), 0., 0
            state = following
            log["epsilon"].append(epsilon)
            if step + 1 >= cfg["warmup"]:
                for _ in range(cfg["updates_per_step"]):
                    log["loss"].append(_update(network, target, optimizer, replay, rng, cfg))
        network.eval()
        cfg["train_seconds"] = perf_counter() - started
        agent.log = log
        return agent

    def save(self, path):
        torch.save(dict(format=FORMAT, config=self.config, state_dict=self.network.state_dict()), path)

    @classmethod
    def load(cls, path):
        data = torch.load(Path(path), weights_only=True)
        if data["format"] != FORMAT:
            raise ValueError("Expected an HRM Q-network checkpoint")
        c = data["config"]
        network = HRMQNetwork(c["n_sites"], **{k: c[k] for k in (
            "dim", "heads", "depth", "levels", "period", "cycles", "dropout", "one_step_grad")})
        network.load_state_dict(data["state_dict"])
        return cls(network, c)


def _update(network, target, optimizer, replay, rng, cfg):
    """One Double DQN step on a uniform minibatch with a Huber loss."""
    rows = [replay[i] for i in rng.integers(len(replay), size=cfg["batch_size"])]
    now, following = stack([r[0] for r in rows]), stack([r[3] for r in rows])
    action = torch.as_tensor([r[1] for r in rows])
    reward = torch.as_tensor([r[2] for r in rows], dtype=torch.float32)
    done = torch.as_tensor([r[4] for r in rows], dtype=torch.float32)
    network.train()
    q = network(**now).gather(1, action[:, None]).squeeze(1)
    with torch.no_grad():
        legal = following["mask"]
        best = network(**following).masked_fill(~legal, -1e9).argmax(1, keepdim=True)
        value = target(**following).gather(1, best).squeeze(1) * legal.any(1)
        goal = reward + cfg["gamma"] * (1 - done) * value
    loss = F.smooth_l1_loss(q, goal)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(network.parameters(), cfg["grad_clip"])
    optimizer.step()
    with torch.no_grad():
        for p, t in zip(network.parameters(), target.parameters()):
            t.lerp_(p, cfg["target_tau"])
    return loss.item()


class Controller:
    """Evaluation wrapper: forwards reset() to stateful agents and validates commands."""

    def __init__(self, agent, rule):
        self.agent, self.rule = agent, rule

    def reset(self):
        if hasattr(self.agent, "reset"):
            self.agent.reset()

    def __call__(self, observation):
        return self.rule(observation, self.agent)
