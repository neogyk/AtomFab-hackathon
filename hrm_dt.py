"""Decision Transformer with a Hierarchical Reasoning Model (HRM) backbone for AtomFab.

The causal transformer of a Decision Transformer (Chen et al., 2021) is replaced by
an HRM (Wang et al., 2025): a fast low-level reasoner and a slow high-level reasoner
that are applied recurrently to the (return-to-go, state, action) token sequence.
The HRM is a pure-PyTorch port of graph_mixer/hrm.py from neogyk/ParticleVIT-Mixer.

Training follows the online Decision Transformer recipe (Zheng et al., 2022):
an offline phase on behavior episodes, then rounds of return-conditioned rollouts
of the model itself. Every interaction goes through env.reset and env.step.
"""
from collections.abc import Mapping
from contextlib import nullcontext
from copy import copy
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

from atomfab_gym import RewardTransition, silicon_sites
from atomfab_gym.agents.reference import baseline

FORMAT = "atomfab-hrm-decision-transformer-v1"

HRM_DT_DEFAULTS = dict(
    # Sequence model
    context=8,            # Timesteps per window; 3 tokens (R, s, a) each
    dim=64, heads=4,
    depth=1,              # Transformer blocks inside each reasoning module
    levels=2,             # Hierarchy: low (fast) ... high (slow)
    period=2,             # A level runs once per `period` updates of the level below
    cycles=2,             # High-level updates per forward pass (N in the HRM paper)
    one_step_grad=True,   # Backpropagate only through the final update (HRM 1-step gradient)
    dropout=0.1,
    # Data collection, counted in beam commands on the supplied environment
    offline_fraction=0.5,
    behaviors=dict(greedy=0.25, dose_aware=0.25, noisy_greedy=0.25, random=0.25),
    noise=0.3,            # Random-command probability of noisy_greedy
    online_rounds=4,
    explore_temperature=1.0, explore_epsilon=0.1,
    # Optimization
    batch_size=64, lr=3e-4, weight_decay=1e-4, grad_clip=1.0,
    offline_updates=600, online_updates=150,
    # Return conditioning at inference: quantile of training returns, scaled by boost
    return_quantile=0.9, return_boost=1.0,
)


# ----------------------------------------------------------------------------- HRM

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class CausalBlock(nn.Module):
    """Pre-norm self-attention and MLP. The mask marks which keys each query may read."""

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

    def forward(self, x, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                           dropout_p=self.dropout if self.training else 0.)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.mlp(self.norm2(x)))


class Reasoner(nn.Module):
    """One recurrent module of the hierarchy: a short stack of causal blocks."""

    def __init__(self, dim, heads, depth, dropout):
        super().__init__()
        self.blocks = nn.ModuleList(CausalBlock(dim, heads, dropout) for _ in range(depth))
        self.norm = RMSNorm(dim)

    def forward(self, x, mask):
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

    Level 0 updates every iteration, level i every period**i iterations. Level i reads
    (tokens, z_0, ..., z_top)[i:], i.e. the low level sees the input and all states, the
    high level sees the states at or above its own level. With one_step_grad, all but
    the last iteration run without autograd (the HRM 1-step gradient approximation).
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

    def forward(self, tokens, mask, cycles=None):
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


class HRMDecisionTransformer(nn.Module):
    """Predict a_t from (R_1, s_1, a_1, ..., R_t, s_t) with an HRM instead of a transformer."""

    def __init__(self, state_dim, n_actions, max_steps, *, dim=64, heads=4, depth=1, levels=2,
                 period=2, cycles=2, dropout=0.1, one_step_grad=True):
        super().__init__()
        self.n_actions = n_actions
        self.state = nn.Sequential(nn.Linear(state_dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.ret = nn.Linear(1, dim)
        self.act = nn.Embedding(n_actions + 1, dim)  # last index: no action yet / padding
        self.time = nn.Embedding(max_steps + 2, dim)
        self.kind = nn.Parameter(0.02 * torch.randn(3, dim))
        self.hrm = HRM(dim, heads=heads, depth=depth, levels=levels, period=period, cycles=cycles,
                       dropout=dropout, one_step_grad=one_step_grad)
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, n_actions)

    def forward(self, rtg, states, actions, steps, valid):
        B, K = rtg.shape
        t = self.time(steps)
        tokens = torch.stack([self.ret(rtg[..., None]) + t + self.kind[0],
                              self.state(states) + t + self.kind[1],
                              self.act(actions) + t + self.kind[2]], dim=2).reshape(B, 3 * K, -1)
        keep = valid.repeat_interleave(3, dim=1)
        T = 3 * K
        causal = torch.ones(T, T, dtype=torch.bool, device=rtg.device).tril()
        eye = torch.eye(T, dtype=torch.bool, device=rtg.device)
        mask = (causal[None] & keep[:, None, :]) | eye[None]  # padded queries read themselves only
        hidden = self.hrm(tokens, mask[:, None])
        return self.head(self.norm(hidden[:, 1::3]))  # read actions off the state tokens


# ------------------------------------------------------------------ observations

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
    hops.flags.writeable = False
    return hops


def hop_table(obs):
    """Editable-graph hops from every site to every target site (N × K)."""
    return _hops(np.ascontiguousarray(obs["neighbors"], np.int32).tobytes(),
                 np.ascontiguousarray(obs["protected"], np.int8).tobytes(),
                 tuple(np.flatnonzero(obs["target_si"][0]).tolist()))


def matching(obs):
    """Minimum total hops between current Si sites and the target (as in the environment)."""
    costs = hop_table(obs)[np.flatnonzero(obs["si_at_site"])]
    costs = np.where(np.isfinite(costs), costs, 1e6)
    return int(costs[linear_sum_assignment(costs)].sum())


class Featurizer:
    """Flatten one observation into per-site features plus global budgets.

    Per site: Si, target, protected, filled target, hops to nearest target, persistent
    Si slot one-hot, synthetic rates at the three doses, and the JAX MD force and speed
    on the site's occupant.
    """

    def __init__(self, si_slots, max_actions, max_exposure):
        self.si_slots, self.max_actions, self.max_exposure = si_slots, max_actions, max_exposure

    def __call__(self, obs):
        si = obs["si_at_site"].astype(np.float32)
        target = obs["target_si"][0].astype(np.float32)
        n = len(si)
        hops = hop_table(obs)
        nearest = np.minimum(np.where(np.isfinite(hops), hops, 8).min(axis=1), 8) / 8
        slots = np.zeros((n, self.si_slots), np.float32)
        for slot, site in enumerate(silicon_sites(obs)[:self.si_slots]):
            slots[site, slot] = 1
        columns = [si, target, obs["protected"].astype(np.float32), si * target, nearest]
        if "forces" in obs:
            occupant = obs["atom_at_site"]
            force = np.asarray(obs["forces"])[occupant]
            speed = np.linalg.norm(np.asarray(obs["velocities"])[occupant], axis=1)
            columns += [*np.tanh(force.T / 5), np.tanh(np.linalg.norm(force, axis=1) / 5), np.tanh(10 * speed)]
        else:
            columns += [np.zeros(n)] * 5
        sites = np.column_stack(columns + [obs["site_rates"].reshape(n, -1), slots])
        filled = (si * target).sum() / max(1, target.sum())
        budget = obs["budget"].astype(np.float32) / np.array([self.max_actions, self.max_exposure], np.float32)
        glob = np.array([*budget, matching(obs) / (4 * max(1, target.sum())), filled], np.float32)
        return np.concatenate([sites.ravel(), glob]).astype(np.float32)


def observed_reward(objective, previous, action, current):
    """Re-evaluate the training objective from two observations (non-terminal steps).

    Evaluation policies only see observations, so the return-to-go is decremented with
    the reward that the objective would pay, rebuilt from public quantities.
    """
    d0, d1 = matching(previous), matching(current)
    target = previous["target_si"][0].astype(bool)
    occupied = [int((s["si_at_site"].astype(bool) & target).sum()) for s in (previous, current)]
    moved = not np.array_equal(previous["si_at_site"], current["si_at_site"])
    info = dict(distance_delta=d1 - d0, occupancy_delta=occupied[1] - occupied[0], success=d1 == 0,
                event="exchange" if moved else "miss", backend="hybrid", relaxation_fs=0.,
                step_exposure=int(previous["budget"][1] - current["budget"][1]),
                distance=d1, occupied=occupied[1], damage=0)
    try:
        value = objective(RewardTransition(previous, action, current, False, False, info))
    except KeyError as missing:
        raise KeyError(f"observed_reward does not reconstruct info[{missing}]; extend it in hrm_dt.py") from None
    return float(sum(value.values())) if isinstance(value, Mapping) else float(value)


# ------------------------------------------------------------------------ agent

class HRMDTAgent:
    """A return-conditioned policy. Call reset() at each episode start (evaluate does)."""

    def __init__(self, model, config, objective=None):
        self.model, self.config, self.objective = model.eval(), config, objective
        self.featurize = Featurizer(config["si_slots"], config["max_actions"], config["max_exposure"])
        self.log = {}
        self.reset()

    # -- inference
    def reset(self):
        self._states, self._actions, self._rtg = [], [], []
        self._previous = None

    def with_target(self, target_return):
        """A copy sharing the weights, conditioned on another initial return-to-go."""
        clone = copy(self)
        clone.config = dict(self.config, target_return=float(target_return))
        clone.reset()
        return clone

    def _observe(self, obs):
        previous = self._previous
        if previous is None or obs["budget"][0] >= previous["budget"][0]:
            self.reset()  # new episode, also when reset() was not called
            self._rtg.append(self.config["target_return"])
        else:
            reward = 0. if self.objective is None else observed_reward(
                self.objective, previous, self._actions[-1], obs)
            self._rtg.append(self._rtg[-1] - reward)
        self._states.append(self.featurize(obs))
        self._previous = {k: np.array(v, copy=True) for k, v in obs.items()}

    def logits(self, obs):
        self._observe(obs)
        K = self.config["context"]
        rtg = np.asarray(self._rtg[-K:], np.float32) / self.config["return_scale"]
        actions = np.asarray(self._actions[-K:] + [self.model.n_actions], np.int64)[-K:]
        start = len(self._states) - len(rtg)
        batch = _window(rtg, np.stack(self._states[-K:]), actions, np.arange(start, start + len(rtg)), K)
        with torch.no_grad():
            return self.model(*batch)[0, -1].numpy().astype(np.float64)

    def act(self, obs, *, rng=None, temperature=0., epsilon=0.):
        logits = self.logits(obs)
        legal = np.flatnonzero(obs["action_mask"])
        if rng is not None and rng.random() < epsilon:
            action = int(rng.choice(legal))
        elif rng is not None and temperature > 0:
            z = logits[legal] / temperature
            p = np.exp(z - z.max())
            action = int(rng.choice(legal, p=p / p.sum()))
        else:
            action = int(legal[np.argmax(logits[legal])])
        self._actions.append(action)
        return action

    def __call__(self, obs):
        return self.act(obs)

    # -- training
    @classmethod
    def train(cls, env, *, steps, seed, objective=None, **overrides):
        unknown = set(overrides) - set(HRM_DT_DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown HRM-DT settings {sorted(unknown)}")
        cfg = HRM_DT_DEFAULTS | overrides
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        base = env.unwrapped
        settings = base.settings
        obs, _ = env.reset(seed=seed)
        cfg.update(si_slots=int(base.si_slots), max_actions=int(settings.actions),
                   max_exposure=int(settings.exposure), n_actions=int(env.action_space.n),
                   steps=int(steps), seed=int(seed))
        featurize = Featurizer(cfg["si_slots"], cfg["max_actions"], cfg["max_exposure"])
        cfg["state_dim"] = int(len(featurize(obs)))
        model = HRMDecisionTransformer(cfg["state_dim"], cfg["n_actions"], cfg["max_actions"],
                                       **{k: cfg[k] for k in ("dim", "heads", "depth", "levels", "period",
                                                             "cycles", "dropout", "one_step_grad")})
        agent = cls(model, dict(cfg, return_scale=1., target_return=0.), objective)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        buffer, log = [], dict(loss=[], episodes=[], phase_steps={})
        used, started = 0, perf_counter()
        state = dict(obs=obs)

        def rollout(choose, source, limit):
            nonlocal used
            o, record = state["obs"], dict(states=[], actions=[], rewards=[], masks=[])
            while used < limit:
                action = choose(o)
                record["states"].append(featurize(o))
                record["masks"].append(o["action_mask"].astype(bool))
                o, reward, done, cut, info = env.step(action)
                used += 1
                record["actions"].append(action)
                record["rewards"].append(float(reward))
                if done or cut:
                    state["obs"], _ = env.reset()
                    episode = {k: np.asarray(v) for k, v in record.items()}
                    episode["rtg"] = np.cumsum(episode["rewards"][::-1])[::-1].astype(np.float32)
                    buffer.append(episode)
                    log["episodes"].append(dict(source=source, ret=float(episode["rtg"][0]),
                                                length=len(episode["actions"]), success=bool(info["success"]),
                                                step=used))
                    return
                state["obs"] = o
            state["obs"] = o  # budget exhausted mid-episode: drop the partial record

        # Phase 1 · behavior episodes (offline data for the Decision Transformer)
        names, weights = zip(*cfg["behaviors"].items())
        weights = np.asarray(weights, float) / sum(weights)
        controllers = {name: baseline(name, seed=seed + i) for i, name in
                       enumerate(("random", "greedy", "dose_aware"))}

        def noisy_greedy(o):
            if rng.random() < cfg["noise"]:
                return int(rng.choice(np.flatnonzero(o["action_mask"])))
            return controllers["greedy"](o)

        controllers["noisy_greedy"] = noisy_greedy
        offline = int(round(cfg["offline_fraction"] * steps))
        while used < offline:
            name = names[rng.choice(len(names), p=weights)]
            rollout(controllers[name], name, offline)
        if not buffer:
            raise ValueError("No complete behavior episode; increase steps or offline_fraction")
        returns = np.array([e["rtg"][0] for e in buffer])
        agent.config["return_scale"] = float(max(1., np.abs(returns).max()))
        log["phase_steps"]["offline"] = used
        _fit(agent, buffer, optimizer, cfg["offline_updates"], rng, log)

        # Phase 2 · online rounds with the model's own return-conditioned rollouts
        remaining = steps - used
        for r in range(cfg["online_rounds"]):
            limit = used + remaining // cfg["online_rounds"] if r < cfg["online_rounds"] - 1 else steps
            agent.config["target_return"] = _target(buffer, cfg)
            agent.model.eval()
            while used < limit:
                agent.reset()
                rollout(lambda o: agent.act(o, rng=rng, temperature=cfg["explore_temperature"],
                                            epsilon=cfg["explore_epsilon"]), "online", limit)
            _fit(agent, buffer, optimizer, cfg["online_updates"], rng, log)
        log["phase_steps"]["online"] = used - log["phase_steps"]["offline"]
        agent.config["target_return"] = _target(buffer, cfg)
        agent.config["train_seconds"] = perf_counter() - started
        agent.model.eval()
        agent.reset()
        agent.log = log
        return agent

    # -- checkpoints
    def save(self, path):
        torch.save(dict(format=FORMAT, config=self.config, state_dict=self.model.state_dict()), path)

    @classmethod
    def load(cls, path, objective=None):
        data = torch.load(Path(path), weights_only=True)
        if data["format"] != FORMAT:
            raise ValueError("Expected an HRM Decision Transformer checkpoint")
        c = data["config"]
        model = HRMDecisionTransformer(c["state_dim"], c["n_actions"], c["max_actions"],
                                       **{k: c[k] for k in ("dim", "heads", "depth", "levels", "period",
                                                           "cycles", "dropout", "one_step_grad")})
        model.load_state_dict(data["state_dict"])
        return cls(model, c, objective)


def _target(buffer, cfg):
    returns = np.array([e["rtg"][0] for e in buffer])
    return float(cfg["return_boost"] * np.quantile(returns, cfg["return_quantile"]))


def _window(rtg, states, actions, steps, K):
    """Left-pad one segment to K timesteps and add a batch axis."""
    n, pad = len(rtg), K - len(rtg)
    out = (np.pad(rtg, (pad, 0)), np.pad(states, ((pad, 0), (0, 0))),
           np.pad(actions, (pad, 0), constant_values=actions[-1] if n else 0),
           np.pad(steps, (pad, 0)), np.r_[np.zeros(pad, bool), np.ones(n, bool)])
    return tuple(torch.as_tensor(x)[None] for x in out)


def _fit(agent, buffer, optimizer, updates, rng, log):
    cfg, model = agent.config, agent.model
    K, scale = cfg["context"], cfg["return_scale"]
    lengths = np.array([len(e["actions"]) for e in buffer], float)
    model.train()
    for _ in range(updates):
        rows = [[] for _ in range(6)]
        for i in rng.choice(len(buffer), size=cfg["batch_size"], p=lengths / lengths.sum()):
            e = buffer[i]
            end = int(rng.integers(len(e["actions"]))) + 1
            start = max(0, end - K)
            window = _window(e["rtg"][start:end] / scale, e["states"][start:end], e["actions"][start:end],
                             np.arange(start, end), K)
            for row, x in zip(rows, window):
                row.append(x)
            m = np.zeros((K, cfg["n_actions"]), bool)
            m[K - (end - start):] = e["masks"][start:end]
            rows[5].append(torch.as_tensor(m)[None])
        rtg, states, actions, steps, valid, masks = (torch.cat(r) for r in rows)
        logits = model(rtg, states, actions, steps, valid).masked_fill(~masks, -1e9)
        loss = F.cross_entropy(logits[valid], actions[valid])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        optimizer.step()
        log["loss"].append(loss.item())
    model.eval()


class Controller:
    """Evaluation wrapper: forwards reset() to stateful agents and validates commands."""

    def __init__(self, agent, rule):
        self.agent, self.rule = agent, rule

    def reset(self):
        if hasattr(self.agent, "reset"):
            self.agent.reset()

    def __call__(self, observation):
        return self.rule(observation, self.agent)
