"""Deep Q-learning with a liquid neural network (CfC or LTC) for AtomFab.

Liquid time-constant networks (Hasani et al., 2021) are continuous-time recurrent
networks whose neurons have input-dependent time constants. The closed-form CfC
variant (Hasani et al., 2022) avoids the ODE solver. Here the liquid state carries
memory across the beam commands of one episode, and simulated time between two
decisions is the exposure the previous command used. Each joint beam command is
scored from the liquid state, the encoded observation and a vector of command
features. Training is Double DQN on whole episodes (DRQN) with a soft-updated
target network. Every interaction goes through env.reset and env.step.
"""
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

FORMAT = "atomfab-liquid-q-v1"

LIQUID_Q_DEFAULTS = dict(
    # Liquid network
    cell="cfc",           # "cfc" (closed form) or "ltc" (ODE neurons, semi-implicit Euler)
    dim=64,               # Liquid neurons and encoder width
    backbone=64,          # CfC backbone width
    unfolds=6,            # LTC solver steps per decision
    # Double DQN on whole episodes
    gamma=0.95, lr=1e-3, weight_decay=1e-5, batch_size=16, grad_clip=1.0,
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


# --------------------------------------------------------------- liquid cells

class CfCCell(nn.Module):
    """Closed-form continuous-time cell (Hasani et al., 2022), the ncps default mode.

    h' = ff1 · (1 − σ(t_a·Δt + t_b)) + σ(t_a·Δt + t_b) · ff2, with every term computed
    from [input, h] by a shared backbone. Δt is the elapsed time since the last update.
    """

    def __init__(self, inputs, hidden, backbone=64):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(inputs + hidden, backbone), nn.SiLU())
        self.ff1, self.ff2 = nn.Linear(backbone, hidden), nn.Linear(backbone, hidden)
        self.time_a, self.time_b = nn.Linear(backbone, hidden), nn.Linear(backbone, hidden)

    def forward(self, x, h, elapsed):
        z = self.backbone(torch.cat([x, h], dim=-1))
        gate = torch.sigmoid(self.time_a(z) * elapsed + self.time_b(z))
        return torch.tanh(self.ff1(z)) * (1 - gate) + gate * torch.tanh(self.ff2(z))


class LTCCell(nn.Module):
    """Liquid time-constant neurons (Hasani et al., 2021), fused semi-implicit Euler.

    C dv/dt = g_leak (v_leak − v) + f(x, v) (A − v), with a learned synaptic
    conductance f = σ(W [x, v] + b). The effective time constant C / (g_leak + f)
    depends on the input. Δt is split into `unfolds` solver steps.
    """

    def __init__(self, inputs, hidden, unfolds=6):
        super().__init__()
        self.gate = nn.Linear(inputs + hidden, hidden)
        self.reversal = nn.Parameter(0.5 * torch.randn(hidden))      # A
        self.v_leak = nn.Parameter(torch.zeros(hidden))
        self.log_capacitance = nn.Parameter(torch.zeros(hidden))    # C = softplus(.)
        self.log_leak = nn.Parameter(torch.zeros(hidden))           # g_leak = softplus(.)
        self.unfolds = unfolds

    def forward(self, x, v, elapsed):
        capacitance, leak = F.softplus(self.log_capacitance), F.softplus(self.log_leak)
        dt = elapsed / self.unfolds
        for _ in range(self.unfolds):
            f = torch.sigmoid(self.gate(torch.cat([x, v], dim=-1)))
            v = (capacitance * v + dt * (leak * self.v_leak + f * self.reversal)) / (capacitance + dt * (leak + f))
        return v

    def time_constants(self, x, v):
        """Effective τ = C / (g_leak + f) of every neuron for one input."""
        f = torch.sigmoid(self.gate(torch.cat([x, v], dim=-1)))
        return F.softplus(self.log_capacitance) / (F.softplus(self.log_leak) + f)


class LiquidQNetwork(nn.Module):
    """A recurrent Q network: liquid state over the episode, one score per command.

    Between decisions, simulated time advances by the exposure units the previous
    command used, so a 3-unit dwell evolves the liquid state longer than a 1-unit dwell.
    """

    def __init__(self, n_sites, *, dim=64, cell="cfc", backbone=64, unfolds=6):
        super().__init__()
        state = n_sites * SITE_FEATURES + GLOBAL_FEATURES
        self.encode = nn.Sequential(nn.Linear(state, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        if cell == "cfc":
            self.cell = CfCCell(dim, dim, backbone)
        elif cell == "ltc":
            self.cell = LTCCell(dim, dim, unfolds)
        else:
            raise ValueError("cell must be 'cfc' or 'ltc'")
        self.command = nn.Sequential(nn.Linear(COMMAND_FEATURES, dim), nn.GELU(), nn.Linear(dim, dim))
        self.q = nn.Sequential(nn.Linear(3 * dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, 1))
        self.dim = dim

    def initial(self, batch):
        return torch.zeros(batch, self.dim)

    def step(self, h, site, glob, command, elapsed, **_):
        x = self.encode(torch.cat([site.flatten(1), glob], dim=-1))
        h = self.cell(x, h, elapsed[:, None])
        A = command.shape[1]
        z = torch.cat([h[:, None].expand(-1, A, -1), x[:, None].expand(-1, A, -1), self.command(command)], -1)
        return self.q(z).squeeze(-1), h

    def unroll(self, batch):
        """Q values at every timestep of padded episodes (B, T, A)."""
        B, T = batch["elapsed"].shape
        h, out = self.initial(B), []
        for t in range(T):
            q, h = self.step(h, **{k: v[:, t] for k, v in batch.items() if k in (
                "site", "glob", "command", "elapsed")})
            out.append(q)
        return torch.stack(out, dim=1)


# ------------------------------------------------------------------------ agent

class LiquidQAgent:
    """Greedy policy over masked Q values. Keeps the liquid state within an episode."""

    def __init__(self, network, config):
        self.network, self.config = network.eval(), config
        self.encode = Encoder(config["si_slots"], config["max_actions"], config["max_exposure"])
        self.log = {}
        self.reset()

    def reset(self):
        self._h, self._previous = self.network.initial(1), None

    def _elapsed(self, obs):
        previous = self._previous
        if previous is None or obs["budget"][0] >= previous[0]:
            self.reset()  # new episode, also when reset() was not called
            return 1.
        return float(max(1, previous[1] - obs["budget"][1]))  # exposure units of the last command

    def q_values(self, obs):
        elapsed = self._elapsed(obs)
        encoded = stack([dict(self.encode(obs), elapsed=np.float32(elapsed))])
        with torch.no_grad():
            q, self._h = self.network.step(self._h, **encoded)
        self._previous = obs["budget"].copy()
        return q[0].numpy().astype(np.float64)

    def __call__(self, obs):
        legal = np.flatnonzero(obs["action_mask"])
        return int(legal[np.argmax(self.q_values(obs)[legal])])

    @classmethod
    def train(cls, env, *, steps, seed, **overrides):
        unknown = set(overrides) - set(LIQUID_Q_DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown liquid Q settings {sorted(unknown)}")
        cfg = LIQUID_Q_DEFAULTS | overrides
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        base = env.unwrapped
        obs, _ = env.reset(seed=seed)
        cfg.update(si_slots=int(base.si_slots), max_actions=int(base.settings.actions),
                   max_exposure=int(base.settings.exposure), n_sites=int(len(obs["si_at_site"])),
                   steps=int(steps), seed=int(seed))
        network = LiquidQNetwork(cfg["n_sites"], **{k: cfg[k] for k in ("dim", "cell", "backbone", "unfolds")})
        target = deepcopy(network).eval()
        agent = cls(network, cfg)
        optimizer = torch.optim.AdamW(network.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        episodes, log = [], dict(loss=[], episodes=[], epsilon=[])
        started, decay = perf_counter(), max(1, int(cfg["epsilon_fraction"] * steps))
        agent.reset()
        record = dict(frames=[], actions=[], rewards=[])
        for step in range(steps):
            epsilon = cfg["epsilon_end"] + (cfg["epsilon_start"] - cfg["epsilon_end"]) * max(0., 1 - step / decay)
            elapsed = agent._elapsed(obs)
            frame = dict(agent.encode(obs), elapsed=np.float32(elapsed))
            with torch.no_grad():
                network.eval()
                q, agent._h = network.step(agent._h, **stack([frame]))
            agent._previous = obs["budget"].copy()
            legal = np.flatnonzero(obs["action_mask"])
            action = int(rng.choice(legal)) if rng.random() < epsilon else int(legal[np.argmax(q[0].numpy()[legal])])
            obs, reward, done, cut, info = env.step(action)
            record["frames"].append(frame)
            record["actions"].append(action)
            record["rewards"].append(float(reward))
            if done or cut:
                # Store the terminal observation too; its empty mask stops bootstrapping.
                record["frames"].append(dict(agent.encode(obs), elapsed=np.float32(max(1, agent._previous[1] - obs["budget"][1]))))
                episodes.append(record)
                log["episodes"].append(dict(step=step + 1, ret=float(sum(record["rewards"])),
                                            length=len(record["actions"]), success=bool(info["success"]),
                                            epsilon=epsilon))
                record = dict(frames=[], actions=[], rewards=[])
                obs, _ = env.reset()
                agent.reset()
            log["epsilon"].append(epsilon)
            if step + 1 >= cfg["warmup"] and episodes:
                for _ in range(cfg["updates_per_step"]):
                    log["loss"].append(_update(network, target, optimizer, episodes, rng, cfg))
        network.eval()
        agent.reset()
        cfg["train_seconds"] = perf_counter() - started
        agent.log = log
        return agent

    def save(self, path):
        torch.save(dict(format=FORMAT, config=self.config, state_dict=self.network.state_dict()), path)

    @classmethod
    def load(cls, path):
        data = torch.load(Path(path), weights_only=True)
        if data["format"] != FORMAT:
            raise ValueError("Expected a liquid Q-network checkpoint")
        c = data["config"]
        network = LiquidQNetwork(c["n_sites"], **{k: c[k] for k in ("dim", "cell", "backbone", "unfolds")})
        network.load_state_dict(data["state_dict"])
        return cls(network, c)


def _batch(episodes):
    """Pad whole episodes to a common length. Each has T actions and T + 1 frames."""
    T = max(len(e["actions"]) for e in episodes)
    out = {k: [] for k in ("site", "glob", "command", "mask", "elapsed")}
    actions, rewards, valid = (np.zeros((len(episodes), T), t) for t in (np.int64, np.float32, bool))
    for i, e in enumerate(episodes):
        n = len(e["actions"])
        frames = e["frames"] + [e["frames"][-1]] * (T + 1 - len(e["frames"]))
        for k in out:
            out[k].append(np.stack([f[k] for f in frames]))
        actions[i, :n], rewards[i, :n], valid[i, :n] = e["actions"], e["rewards"], True
        out["mask"][-1][n:] = False  # frames after the end cannot bootstrap
    batch = {k: torch.as_tensor(np.stack(v)) for k, v in out.items()}
    return batch, torch.as_tensor(actions), torch.as_tensor(rewards), torch.as_tensor(valid)


def _update(network, target, optimizer, episodes, rng, cfg):
    """Double DQN on whole episodes (DRQN without burn-in: episodes are short)."""
    chosen = [episodes[i] for i in rng.integers(len(episodes), size=cfg["batch_size"])]
    batch, actions, rewards, valid = _batch(chosen)
    network.train()
    q_all = network.unroll(batch)
    q = q_all[:, :-1].gather(2, actions[..., None]).squeeze(-1)
    with torch.no_grad():
        legal = batch["mask"][:, 1:]
        best = q_all[:, 1:].masked_fill(~legal, -1e9).argmax(-1, keepdim=True)
        value = target.unroll(batch)[:, 1:].gather(2, best).squeeze(-1) * legal.any(-1)
        goal = rewards + cfg["gamma"] * value
    loss = F.smooth_l1_loss(q[valid], goal[valid])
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
