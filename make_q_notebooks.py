"""Build hrm_q_starter.ipynb and liquid_q_starter.ipynb from starter.ipynb and the agent modules.

Run from this folder: python make_q_notebooks.py
"""
import copy, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIGINAL = json.loads((HERE / "starter.ipynb").read_text())

SPECS = {
    "hrm": dict(
        notebook="hrm_q_starter.ipynb", module="hrm_q", agent="HRMQAgent", defaults="HRM_Q_DEFAULTS",
        short="HRM-Q", files=("hrm-q-shaped.pt", "hrm-q-sparse.pt"),
        description="Double DQN with a Hierarchical Reasoning Model over lattice-site tokens",
        title="AtomFab challenge · HRM Q-learner",
        idea=r"""
This version of the starter replaces the tabular Q learner with a **deep Q network whose backbone is a Hierarchical Reasoning Model (HRM)**. Everything else — target designer, reward cell, paired evaluation against the baselines, replay viewer and the verified `fabrication.zip` — follows the official `starter.ipynb`.

### The idea, adapted to AtomFab

| Ingredient | Adaptation in this notebook |
|---|---|
| **Tokens** | One token per lattice site plus one global token. A site token holds Si, target, protected, filled target, hops to the nearest target, exchange and damage rates, and the **JAX MD force and speed on its occupant**, plus a learned site embedding. The global token holds the remaining actions, exposure, matching distance and filled fraction. |
| **HRM** | Two reasoning modules with full attention over the sites. The fast low level `L` updates every iteration from `(tokens, z_L, z_H)`. The slow high level `H` updates every `period` iterations from `(z_L, z_H)`. With `cycles=2` and `period=2`, a forward pass runs **4 iterations**: `L` ×4, `H` ×2. Only the final iteration is differentiated (HRM one‑step gradient). This is a pure‑PyTorch port of `graph_mixer/hrm.py`. The port fixes its `CombineHiddens`, which normalized the wrong slice of hidden states. |
| **Command head** | Joint commands are numbered by persistent atom ID, so a fixed output index means a different site in every layout. Each legal command is therefore scored from its own parts: `Q = MLP(z[origin], z[destination], z[global], command features)`. Command features are dose, hop reduction if the intended swap succeeds, destination and origin on target, the four synthetic outcome rates at that site and dose, and remaining exposure. |
| **Learning** | Double DQN with a Huber loss, uniform replay of every transition, a soft-updated target network and ε‑greedy exploration decaying from 1 to 0.05. It uses the same beam‑command budget and the same reward cell as the tabular learner. |

```
site tokens + global token ─► ┌ HRM ×cycles ─────────────────────────┐ ─► z[origin], z[dest], z[global]
                              │ z_L ← L(x, z_L, z_H)   every iteration│        + command features
                              │ z_H ← H(z_L, z_H)      every period   │ ─► MLP ─► Q(s, command), masked
                              └──────────────────────────────────────┘
```
""",
        things=r"""
* **Reasoning depth:** `cycles=1` (2 iterations) or `cycles=4` (8 iterations). `levels=1, cycles=1` is a plain one‑block transformer, the ablation that tells you whether the hierarchy helps.
* **Capacity:** `dim`, `depth` and `heads`.
* **Learning:** `updates_per_step`, `lr`, `gamma`, `epsilon_fraction` and `target_tau`.
* **Features:** edit `Encoder` in the module, for example to add positions or the force projected onto the bond.
""",
        config=r"""
# EDIT 3 · HRM Q-learner settings. Every option is listed in HRM_Q_DEFAULTS.
QNET = dict(dim=64, heads=4, depth=1,
            levels=2, period=2, cycles=2,      # HRM: L every iteration, H every 2nd, 2 cycles = 4 iterations
            gamma=0.95, lr=1e-3, batch_size=64, updates_per_step=1, target_tau=0.02,
            epsilon_start=1.0, epsilon_end=0.05, epsilon_fraction=0.6)
""",
        extra_md=r"""
### 7b · Look inside the HRM

The table lists the commands with the highest Q values at the start used in sections 3–4, with the features that drove them. The plot shows how the greedy command's Q value changes as the HRM runs for more cycles at inference than it was trained with. If the value settles, the reasoning has reached a fixed point.
""",
        extra=r"""
agent = agents["policy"]
encoded = agent.encode(obs)
q = agent.q_values(obs)
legal = legal_actions(obs)
top = legal[np.argsort(q[legal])[::-1][:8]]
names = ["legal", "dose 1", "dose 2", "dose 3", "hop gain", "dest on target", "origin on target",
         "p exchange", "p unintended", "p damage", "p miss", "expected gain", "exposure left"]
table = pd.DataFrame([dict(explain(obs, int(a)), Q=q[a], **dict(zip(names[4:], encoded["command"][a][4:])))
                      for a in top])
display(table.round(3))

from hrm_q import stack
batch = stack([encoded])
best = int(top[0])
values = []
with torch.no_grad():
    for cycles in range(1, 9):
        agent.network.hrm.cycles = cycles
        values.append(float(agent.network(**batch)[0, best]))
agent.network.hrm.cycles = agent.config["cycles"]
fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
ax.plot(range(1, 9), values, "o-", color="#147680", lw=2, ms=8)
ax.axvline(agent.config["cycles"], color="0.75", ls=":", lw=1)
ax.set(title=f"Q of command {best} vs. HRM cycles", xlabel="High-level cycles at inference", ylabel="Q value")
plt.show()
""",
        policy_text="Double DQN with an HRM backbone over site tokens (L every iteration, H every 2nd, 2 cycles, one-step gradient) and a per-command Q head.",
    ),
    "liquid": dict(
        notebook="liquid_q_starter.ipynb", module="liquid_q", agent="LiquidQAgent", defaults="LIQUID_Q_DEFAULTS",
        short="Liquid-Q", files=("liquid-q-shaped.pt", "liquid-q-sparse.pt"),
        description="Recurrent Double DQN with a liquid neural network (CfC/LTC) over the episode",
        title="AtomFab challenge · Liquid neural network Q-learner",
        idea=r"""
This version of the starter replaces the tabular Q learner with a **recurrent deep Q network built from liquid neurons**. Everything else — target designer, reward cell, paired evaluation against the baselines, replay viewer and the verified `fabrication.zip` — follows the official `starter.ipynb`.

### The idea, adapted to AtomFab

| Ingredient | Adaptation in this notebook |
|---|---|
| **Liquid neurons** | Liquid time-constant (LTC) networks (Hasani et al., 2021) are continuous-time recurrent networks. Each neuron's time constant depends on its input: `C dv/dt = g_leak (v_leak − v) + f(x, v) (A − v)`. The closed-form CfC cell (Hasani et al., 2022) approximates the solution without an ODE solver. Both are implemented in pure PyTorch. Choose `cell="cfc"` (default) or `cell="ltc"` (fused semi-implicit Euler with `unfolds` steps). |
| **Time = exposure** | A liquid network needs the elapsed time between observations. Here time advances by the **exposure units of the previous command**: a 3‑unit dwell evolves the hidden state longer than a 1‑unit dwell. The synthetic exposure unit has no physical time conversion, so this is a modelling choice, not physics. |
| **Memory** | The liquid state runs across the commands of an episode, so the agent can react to a recent miss or unintended exchange. Evaluation resets it at every episode start. |
| **Command head** | Joint commands are numbered by persistent atom ID, so a fixed output index means a different site in every layout. Each legal command is therefore scored from its own parts: `Q = MLP(h_liquid, x_obs, command features)`. Command features are dose, hop reduction if the intended swap succeeds, destination and origin on target, the four synthetic outcome rates and remaining exposure. |
| **Learning** | Recurrent Double DQN (DRQN) on **whole episodes**. Episodes last at most the action budget, so no burn‑in is needed. It uses a soft-updated target network, ε‑greedy exploration, the same beam‑command budget and the same reward cell as the tabular learner. |

```
obs_t ─► encoder ─► x_t ─┐                      ┌─► Q(s_t, command) = MLP(h_t, x_t, command features), masked
                         ├─► liquid cell(Δt) ─► h_t
h_{t-1} ─────────────────┘   Δt = exposure units of the previous command
```
""",
        things=r"""
* **Cell:** `cell="ltc"` uses true ODE neurons with input-dependent time constants. Compare it with `cfc` at equal `dim`.
* **Time:** set every `Δt` to 1 in `LiquidQAgent._elapsed` to test whether exposure-as-time matters.
* **Memory:** compare with a feed-forward network by replacing the cell with `h = x` in `LiquidQNetwork.step`.
* **Learning:** `updates_per_step`, `batch_size` (episodes per update), `lr`, `gamma` and `epsilon_fraction`.
""",
        config=r"""
# EDIT 3 · Liquid Q-learner settings. Every option is listed in LIQUID_Q_DEFAULTS.
QNET = dict(cell="cfc", dim=64, backbone=64, unfolds=6,   # cell: "cfc" (closed form) or "ltc" (ODE neurons)
            gamma=0.95, lr=1e-3, batch_size=16, updates_per_step=1, target_tau=0.02,
            epsilon_start=1.0, epsilon_end=0.05, epsilon_fraction=0.6)
""",
        extra_md=r"""
### 7b · Look inside the liquid state

The table lists the commands with the highest Q values at the start used in sections 3–4. The plot replays one evaluation episode of the shaped learner and shows how its liquid state moves after each command. Large jumps mark surprising transitions such as misses or unintended exchanges. With `cell="ltc"`, the right panel shows the neurons' input-dependent time constants.
""",
        extra=r"""
agent = agents["policy"]
agent.reset()
encoded = agent.encode(obs)
q = agent.q_values(obs)
legal = legal_actions(obs)
top = legal[np.argsort(q[legal])[::-1][:8]]
names = ["legal", "dose 1", "dose 2", "dose 3", "hop gain", "dest on target", "origin on target",
         "p exchange", "p unintended", "p damage", "p miss", "expected gain", "exposure left"]
display(pd.DataFrame([dict(explain(obs, int(a)), Q=q[a], **dict(zip(names[4:], encoded["command"][a][4:])))
                      for a in top]).round(3))
agent.reset()

# Replay the first evaluation episode's recorded commands and track the liquid state.
episode = results["runs"]["policy"][0]
with FabricationEnv(design, settings, manual=EVAL_MANUAL, backend=BACKEND) as env:
    state, _ = env.reset(seed=episode["episode_seed"])
    agent.reset()
    moves, taus, events = [], [], []
    for frame in episode["frames"][1:]:
        before = agent._h.clone()
        agent.q_values(state)
        moves.append(float((agent._h - before).norm()))
        if hasattr(agent.network.cell, "time_constants"):
            x = agent.network.encode(torch.cat([torch.as_tensor(agent.encode(state)["site"]).flatten()[None],
                                                torch.as_tensor(agent.encode(state)["glob"])[None]], -1))
            with torch.no_grad():
                taus.append(agent.network.cell.time_constants(x, agent._h)[0].numpy())
        state, *_ = env.step(frame["action"])
        events.append(frame["event"])
agent.reset()
fig, axes = plt.subplots(1, 2 if taus else 1, figsize=(10 if taus else 6, 3.2), layout="constrained", squeeze=False)
axes[0, 0].plot(range(1, len(moves) + 1), moves, "o-", color="#147680", lw=2, ms=8)
for i, (m, e) in enumerate(zip(moves, events), start=1):
    axes[0, 0].annotate(e, (i, m), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8)
axes[0, 0].set(title="Change of liquid state per decision", xlabel="Decision", ylabel="‖h_t − h_{t−1}‖")
if taus:
    axes[0, 1].plot(np.arange(1, len(taus) + 1), np.array(taus), color="0.7", lw=.7)
    axes[0, 1].plot(np.arange(1, len(taus) + 1), np.median(taus, axis=1), color="#147680", lw=2, label="median")
    axes[0, 1].set(title="LTC time constants τ = C/(g_leak + f)", xlabel="Decision", ylabel="τ (exposure units)",
                   yscale="log")
    axes[0, 1].legend(frameon=False)
plt.show()
""",
        policy_text="Recurrent Double DQN with a liquid (CfC/LTC) cell over the episode, time step = exposure units of the previous command, per-command Q head.",
    ),
}


def build(spec):
    PPO_IMPORT = r"""
# Masked PPO comparator (sb3-contrib). Its module is copied into the submission archive.
PPOAgent = None
if INCLUDE_PPO:
    from importlib.util import find_spec
    if find_spec("sb3_contrib") is None:
        raise ImportError('Install the PPO extra with python -m pip install -e ".[ppo]" or set INCLUDE_PPO = False.')
    import ppo_baseline
    importlib.reload(ppo_baseline)
    from ppo_baseline import PPOAgent
    print("Masked PPO settings", PPOAgent.settings())
"""
    cells = []

    def md(text):
        cells.append(dict(cell_type="markdown", metadata={}, source=text.strip("\n").splitlines(True)))

    def code(text, hidden=False, edit=False):
        meta = {}
        if hidden:
            meta["jupyter"] = {"source_hidden": True}
        if edit:
            meta["tags"] = ["edit-me"]
        cells.append(dict(cell_type="code", metadata=meta, execution_count=None, outputs=[],
                          source=text.strip("\n").splitlines(True)))

    def original(i):
        cell = copy.deepcopy(ORIGINAL["cells"][i])
        if cell["cell_type"] == "code":
            cell["outputs"], cell["execution_count"] = [], None
        cells.append(cell)

    def src(i):
        return "".join(ORIGINAL["cells"][i]["source"])

    mod, cls, short, defaults = spec["module"], spec["agent"], spec["short"], spec["defaults"]
    labels = {"policy": f"Shaped {short}", "sparse": f"Sparse {short}"}

    # 1 · intro
    md(f"""
# {spec['title']}

Build a silicon structure in graphene while minimizing beam exposure, unnecessary actions and damage. Train and evaluate your agent with **hybrid JAX MD**: the simulator samples exchange proposals, then runs molecular dynamics to check each proposed structure.
{spec['idea']}
## 1 · Your first build

Choose **Run → Run All Cells** in JupyterLab. You'll train the {short} learner with the shaped and the sparse reward, the exposure learner and the original tabular Q learner, compare them with the baselines on identical trials, watch the attempts and get a verified ZIP. Then try the cells marked **EDIT**. Change one thing at a time and rerun from your edit down.

**1. Draw a target** → **2. Choose a reward** → **3. Teach an agent**
""")

    # 2 · setup
    md("""
## 2 · Set up the experiment

Install once from the repository root with `python -m pip install -e ".[notebook,physics]"`, plus PyTorch: `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`. See the [setup guide](README.md) for cloning and optional packages.

A CPU is sufficient. The first reset and exchange compile JAX kernels. Each deep fit takes about a minute on an idle laptop CPU. Each fit gets the same number of beam commands. Keep the evaluation seed fixed while comparing ideas, then use a **fresh seed** for your final test.

Expand the folded cell below the four settings for Q-learning parameters, extra training seeds, the graph planner and whether to include the tabular Q learner as a comparator.
""")
    code(src(2))
    setup = src(3)
    setup = setup.replace(
        "INCLUDE_PLANNER = False  # Add a risk-weighted graph planner\n",
        "INCLUDE_PLANNER = True   # Risk-weighted graph planner baseline, the strongest untrained controller\n"
        "INCLUDE_Q_BASELINE = True  # Also train the original tabular Q learner as a comparator\n"
        "INCLUDE_PPO = True  # Also train masked PPO (sb3-contrib, ppo extra) as a deep-RL comparator\n")
    setup = setup.replace("import json, sys\n", "import json, sys\nimport torch\n")
    setup = setup.replace(
        'print("AtomFab Gym", version("atomfab-gym"), "· Python", sys.version.split()[0], "· hybrid JAX MD")',
        '# Small networks run fastest on few threads; more oversubscribe the CPU next to JAX.\n'
        'torch.set_num_threads(2)\n'
        'print("AtomFab Gym", version("atomfab-gym"), "· Python", sys.version.split()[0], "· PyTorch",\n'
        '      torch.__version__, "· hybrid JAX MD")')
    assert "INCLUDE_PPO" in setup and "INCLUDE_Q_BASELINE" in setup and "import torch" in setup and "PyTorch" in setup
    code(setup, hidden=True)

    # 3-5 · unchanged
    for i in range(4, 11):
        original(i)

    # 6 · agent
    md(f"""
## 6 · Train the {short} learner

**EDIT 3 of 3 · Agent.** The folded cell below writes `{mod}.py` next to this notebook and imports it. The submission archive copies this file, so `fabrication_policy.py` can rebuild the network. `{cls}.train` calls `reset` and `step` only on the environment passed to `train_agent`. Its observation `Encoder` is the place to add features.

<details><summary>Things to try</summary>
{spec['things']}
</details>
""")
    code(f"%%writefile {mod}.py\n" + (HERE / f"{mod}.py").read_text(), hidden=True)
    code(f"""
import importlib
import {mod}
importlib.reload({mod})
from {mod} import {cls}, Controller, {defaults}
from atomfab_gym.agents.tabular_agent import Agent
from atomfab_gym.agents.reference import ExposureAgent
""")
    code("%%writefile ppo_baseline.py\n" + (HERE / "ppo_baseline.py").read_text(), hidden=True)
    code("import importlib\n" + PPO_IMPORT)
    code(spec["config"].strip("\n") + f"""

# Both the shaped and sparse fits use this learner.
def train_agent(env, seed):
    return {cls}.train(env, steps=LEARNING["steps"], seed=seed, **QNET)

# Both deep fits and the tabular Q learner use this rule in evaluation and replay.
def policy(observation, agent=None):
    if agent is None:
        agent = learned  # Default fit, also available after checkpoint reload
    action = agent(observation)
    if action not in legal_actions(observation):
        raise ValueError("Select a joint command from the current action mask.")
    return action
""", edit=True)
    code(r"""
def evaluation_policies(models):
    # Controller forwards evaluate()'s per-episode reset to stateful agents.
    primary = Controller(models["policy"], policy)
    others = {"sparse": Controller(models["sparse"], policy), "exposure": models["exposure"]}
    if "q_learner" in models:
        others["q_learner"] = Controller(models["q_learner"], policy)
    if "ppo" in models:
        others["ppo"] = Controller(models["ppo"], policy)
    return primary, others

def training_env(reward_fn):
    return FabricationEnv(design=design, settings=settings, manual=manual, reward_fn=reward_fn, backend=BACKEND)

# Replay one legal action sequence. Changing only the objective must leave every state unchanged.
with training_env(sparse) as a, training_env(shaped) as b:
    left, _ = a.reset(seed=TRAIN_SEEDS[0])
    right, _ = b.reset(seed=TRAIN_SEEDS[0])
    for step in range(settings.actions):
        command = int(legal_actions(left)[0])
        left, r1, done, cut, first = a.step(command)
        right, r2, done2, cut2, second = b.step(command)
        assert (done, cut, first["event"]) == (done2, cut2, second["event"])
        assert all(np.array_equal(left[k], right[k]) for k in left)
        if step == 0:
            print("Same event", first["event"], "· sparse", r1, "· shaped", r2, second["reward_terms"])
        if done or cut:
            break
    print("Identical observation and stopping sequences for", step + 1, "commands.")

OBJECTIVES = {"policy": "shaped", "sparse": "sparse", "exposure": "shaped", "q_learner": "shaped", "ppo": "shaped"}

def fit(seed):
    agents, visited, relaxed = {}, {}, {}
    names = ("policy", "sparse", "exposure") + (("q_learner",) if INCLUDE_Q_BASELINE else ()) + (("ppo",) if INCLUDE_PPO else ())
    for name in names:
        objective = {"shaped": shaped, "sparse": sparse}[OBJECTIVES[name]]
        seen = set()
        relaxed[name] = 0
        def record(t):
            if t.info["backend"] != "hybrid":
                raise ValueError("Train in the supplied hybrid JAX MD environment.")
            # Count only observations on which a training decision was made.
            seen.add(silicon_sites(t.previous))
            relaxed[name] += int(t.info["relaxation_fs"] > 0)
            return objective(t)

        tic = perf_counter()
        with training_env(record) as env:
            if name == "exposure":
                agents[name] = ExposureAgent.train(env, steps=LEARNING["steps"], seed=seed)
            elif name == "q_learner":
                agents[name] = Agent.train(env, seed=seed, **LEARNING)
            elif name == "ppo":
                agents[name] = PPOAgent.train(env, steps=LEARNING["steps"], seed=seed)
            else:
                agents[name] = train_agent(env, seed)
        if not seen:
            raise ValueError(f"{name} took no training steps in the supplied environment.")
        visited[name] = seen
        print(f"{name} · swaps verified with JAX MD {relaxed[name]} · {perf_counter()-tic:.1f} s")
    return agents, visited, relaxed

started = perf_counter()
agents, visited, relaxed = fit(TRAIN_SEEDS[0])
learned = agents["policy"]
print(f"{len(agents)} fits · {LEARNING['steps']} interactions each · {perf_counter()-started:.1f} s total")
primary, comparisons = evaluation_policies(agents)
for name, controller in {"policy": primary, **comparisons}.items():
    if hasattr(controller, "reset"):
        controller.reset()
    print(name, "· unique training states", len(visited[name]), "· first decision", explain(obs, controller(obs)))
""", hidden=True)
    md("""
### Training diagnostics

The left panel shows the temporal-difference (Huber) loss, smoothed over 50 updates. The middle panel shows the return of every complete training episode against the beam commands used. The right panel shows rolling success with the exploration rate ε. Success should rise as ε falls. The table summarizes success by quarter of the training budget.
""")
    code(f"""
DEEP_NAMES = {labels!r}
COLORS = {{"policy": "#147680", "sparse": "#d69240"}}
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), layout="constrained")
for name, label in DEEP_NAMES.items():
    loss = np.asarray(agents[name].log["loss"])
    if len(loss) >= 50:
        loss = np.convolve(loss, np.ones(50) / 50, mode="valid")
    axes[0].plot(loss, color=COLORS[name], lw=1.5, label=label)
axes[0].set(title="TD loss (Huber, 50-update mean)", xlabel="Gradient update", ylabel="Loss", yscale="log")
axes[0].legend(frameon=False)
episodes = pd.DataFrame(agents["policy"].log["episodes"])
axes[1].scatter(episodes.step, episodes.ret, s=14, color=COLORS["policy"], alpha=.8, label="episode return")
axes[1].set(title=f"{{DEEP_NAMES['policy']}} · training episodes", xlabel="Beam commands used", ylabel="Return")
for name, label in DEEP_NAMES.items():
    ep = pd.DataFrame(agents[name].log["episodes"])
    axes[2].plot(ep.step, ep.success.astype(float).rolling(15, min_periods=1).mean(), color=COLORS[name], lw=2,
                 label=f"{{label}} success (15-episode mean)")
axes[2].plot(np.arange(1, len(agents["policy"].log["epsilon"]) + 1), agents["policy"].log["epsilon"],
             color="0.6", lw=1, ls="--", label="ε")
axes[2].set(title="Success and exploration", xlabel="Beam commands used", ylabel="Fraction", ylim=(0, 1.05))
axes[2].legend(frameon=False, fontsize=8)
plt.show()

rows = []
for name, label in DEEP_NAMES.items():
    ep = pd.DataFrame(agents[name].log["episodes"])
    ep["quarter"] = pd.cut(ep.step, 4, labels=["1st", "2nd", "3rd", "4th"])
    for quarter, part in ep.groupby("quarter", observed=True):
        rows.append(dict(learner=label, quarter=quarter, episodes=len(part), success=part.success.mean(),
                         mean_return=part.ret.mean(), mean_length=part.length.mean()))
display(pd.DataFrame(rows).set_index(["learner", "quarter"]).round(3))
for name, label in DEEP_NAMES.items():
    params = sum(p.numel() for p in agents[name].network.parameters())
    print(f"{{label}}: {{params:,}} parameters · {{agents[name].config['train_seconds']:.1f}} s training")
""", hidden=True)

    # 7 · compare
    md(f"""
## 7 · Compare controllers

Start with **exact completion** and **trials with damage**. Then compare actions and exposure. A failed run can be cheap. All controllers face the same starts, budgets and stochastic streams.

| Column | How actions are chosen |
|---|---|
| `policy` and `sparse` | The {short} learner with the shaped and completion-only rewards |
| `exposure` | Greedy movement with learned exposure |
| `q_learner` | The original starter's tabular Q learner (shaped reward), if `INCLUDE_Q_BASELINE` |
| `ppo` | Masked PPO, a standard deep-RL learner: sb3-contrib MLP on the full observation, shaped reward, same beam budget, if `INCLUDE_PPO` |
| `random`, `greedy`, `dose_aware`, `planner` | Untrained controllers using random legal commands, immediate progress, expected progress per cost, or a risk-weighted shortest-path plan (`INCLUDE_PLANNER`) |

The coverage table counts decisions on layouts that never occurred during training. The tabular Q learner falls back on its first legal command there. The {short} learner has **no fallback**: it generalizes from features, so its `unseen_fraction` measures extrapolation.

<details><summary>How to read the metrics</summary>

Accuracy is the share of target sites occupied. Distance is the minimum total graph hops to match the target. Efficiency divides initial distance by actions or exposure on completed builds only. Times measure computation. A dash means unavailable.

Completion rates use all trials. Damage and means ± one standard deviation use valid trials. The reward comparison gives 95% Wilson intervals among valid trials, with unknown outcomes listed separately. Check silicon count, geometry, constraints, starting displacement, budgets and rates before comparing different targets.

</details>
""")
    compare = src(15)
    compare = compare.replace(
        'training = dict(backend=BACKEND, relaxed_swaps=relaxed, seed=seed, learning=LEARNING, weights=WEIGHT, manual_start=manual,\n'
        '                    initial=design.initial, objectives={"policy": "shaped", "sparse": "sparse", "exposure": "shaped"})',
        'training = dict(backend=BACKEND, relaxed_swaps=relaxed, seed=seed, learning=LEARNING, qnet=QNET, weights=WEIGHT,\n'
        '                    manual_start=manual, initial=design.initial,\n'
        '                    objectives={k: v for k, v in OBJECTIVES.items() if k in agents})')
    compare = compare.replace('agent_description="Joint commands and learned exposure"',
                              f'agent_description="{spec["description"]}"')
    compare = compare.replace("        elif type(agent) is ExposureAgent:",
                              f"        elif type(agent) in (ExposureAgent, {cls}, PPOAgent):")
    compare = compare.replace('names = {"policy": "Shaped", "sparse": "Sparse"}', f"names = {labels!r}")
    assert "qnet=QNET" in compare and f"{cls}, PPOAgent)" in compare and labels["policy"] in compare
    code(compare, hidden=True)
    md(spec["extra_md"])
    code(spec["extra"], hidden=True)

    # 8 · replay
    original(16)
    original(17)

    # 9 · submission
    md("""
## 9 · Download your submission

**EDIT · Write‑up.** Fill in `NOTES` below. The next cell adds the numbers the [submission guide](README.md#expected-submission) asks for: training steps, seeds, evaluation episodes, distinct starts, and completion, accuracy, damage, exposure and actions for every controller. It saves the result as `SUBMISSION.md` inside the archive.

After verification, click **Download fabrication.zip**. Extract it to watch `report.html` offline. Run `python fabrication_policy.py` in that folder, with the same environment plus PyTorch, to rebuild the network from the copied module, reload the checkpoints and verify the learned trajectories. Only run code you trust.
""")
    code(f"""
# EDIT · Your short explanation. Report a failure or limitation honestly.
NOTES = dict(
    target="Bent trimer on a 3 × 2 sheet (preset). Replace with your own design.",
    difficulty="Random starts at the preset displacement; see the table for budgets.",
    reward="Shaped: hop distance, occupancy, Si–Si target bonds, completion, minus exposure, actions and damage.",
    policy={spec['policy_text']!r},
    findings="…",
    failure="…",
)
""", edit=True)
    code(f"""
def results_table(report):
    rows = []
    for name, runs in report["runs"].items():
        valid = [r["metrics"] for r in runs if r["metrics"]["valid"]]
        s = report["summaries"][name]
        rows.append({{"Controller": name, "Exact builds": f"{{sum(m['exact_completion'] for m in valid)}}/{{len(runs)}}",
                     "Mean accuracy": f"{{s['accuracy_pct']['mean']:.1f}}%",
                     "Trials with damage": f"{{sum(m['damage_events'] > 0 for m in valid)}}/{{len(valid)}}",
                     "Mean exposure": f"{{s['exposure']['mean']:.2f}}", "Mean actions": f"{{s['actions']['mean']:.2f}}"}})
    return pd.DataFrame(rows).set_index("Controller")

def markdown_table(frame):
    header = [frame.index.name, *frame.columns]
    rows = [[str(i), *map(str, row)] for i, row in zip(frame.index, frame.values)]
    return "\\n".join("| " + " | ".join(r) + " |" for r in [header, ["---"] * len(header), *rows])

def writeup(seed, report):
    starts = report["summaries"]["policy"]["distinct_starts"]
    lines = [f"# {{design.name}} · {spec['title'].split('· ')[-1]}", "",
             *(f"**{{k.capitalize()}}.** {{v}}" + "\\n" for k, v in NOTES.items()),
             "## Protocol", "",
             f"- Backend: hybrid JAX MD · lattice {{design.nx}} × {{design.ny}} · target sites {{list(design.target)}}",
             f"- Settings: {{asdict(settings)}}",
             f"- Training: {{LEARNING['steps']}} beam commands per fit · training seed {{seed}} (all seeds {{list(TRAIN_SEEDS)}})",
             f"- {short}: {{json.dumps(QNET)}}",
             f"- Evaluation: {{EPISODES}} paired episodes · evaluation seed {{EVAL_SEED}} · {{starts}} distinct starts",
             "", "## Results", "", markdown_table(results_table(report)), ""]
    return "\\n".join(lines)

display(results_table(results))
""", hidden=True)
    submit = src(19)
    submit = submit.replace(
        '# For other models, update the loaders. The shipped learners both have JSON save and load methods.\n'
        'LOADERS = {"policy": (Agent, "agent.json"), "sparse": (Agent, "sparse-agent.json"),\n'
        '           "exposure": (ExposureAgent, "exposure-agent.json")}',
        f'# Loaders: class and checkpoint file for every learner.\n'
        f'LOADERS = {{"policy": ({cls}, "{spec["files"][0]}"), "sparse": ({cls}, "{spec["files"][1]}"),\n'
        f'           "exposure": (ExposureAgent, "exposure-agent.json"), "q_learner": (Agent, "q-agent.json"),\n'
        f'           "ppo": (PPOAgent, "ppo-agent.zip")}}\n'
        f'import shutil')
    submit = submit.replace(
        '"ase", "jax", "jax-md")})',
        '"ase", "jax", "jax-md", "torch")})')
    submit = submit.replace(
        '    for name, agent in models.items():\n        agent.save(directory / LOADERS[name][1])\n',
        '    for name, agent in models.items():\n        agent.save(directory / LOADERS[name][1])\n'
        f'    shutil.copy(Path({mod}.__file__), directory / "{mod}.py")\n'
        '    (directory / "requirements.txt").write_text("\\n".join(\n'
        '        f"{p}=={version(p)}" for p in ("atomfab-gym", "jax", "jax-md", "torch", "numpy", "scipy")) + "\\n")\n'
        '    (directory / "SUBMISSION.md").write_text(writeup(report["training"]["seed"], report), encoding="utf8")\n'
        '    if "ppo" in models:\n'
        '        shutil.copy(Path(ppo_baseline.__file__), directory / "ppo_baseline.py")\n'
        '        with (directory / "requirements.txt").open("a") as requirements:\n'
        '            requirements.write("".join(f"{p}=={version(p)}\\n" for p in ("stable-baselines3", "sb3-contrib")))\n')
    submit = submit.replace(
        "from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate\n",
        "from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate\n"
        f"import torch\ntorch.set_num_threads(2)\nfrom {mod} import {cls}, Controller, {defaults}\n")
    submit = submit.replace(
        'WEIGHT, LEARNING = config["weights"], config["learning"]\n',
        'WEIGHT, LEARNING, QNET = config["weights"], config["learning"], config["qnet"]\n')
    submit = submit.replace(
        'f"    {name!r}: {cls.__name__}.load(HERE / {file!r}),\\n" for name, (cls, file) in LOADERS.items())',
        'f"    {name!r}: {cls.__name__}.load(HERE / {file!r}),\\n" for name, (cls, file) in LOADERS.items()\n'
        '        if name in models)')
    submit = submit.replace(
        'learned, sparse_agent, exposure_agent = loaded["policy"], loaded["sparse"], loaded["exposure"]\n',
        'learned = loaded["policy"]\n')
    for needle in (spec["files"][0], '"torch")}', "shutil.copy", f"from {mod} import", 'config["qnet"]',
                   "if name in models)", 'learned = loaded["policy"]\n'):
        assert needle in submit, needle
    submit = submit.replace(
        '    source += "\\n\\n".join(inspect.getsource(fn)',
        '    if "ppo" in models:\n        source += "from ppo_baseline import PPOAgent\\n"\n'
        '    source += "\\n\\n".join(inspect.getsource(fn)')
    assert 'source += "from ppo_baseline import PPOAgent' in submit and 'ppo_baseline.py")' in submit
    code(submit, hidden=True)

    # 10 · optional lab (verbatim)
    for i in range(20, len(ORIGINAL["cells"])):
        original(i)

    for index, cell in enumerate(cells):
        cell["id"] = f"{mod.replace('_', '')}-{index:02d}"
    nb = dict(cells=cells, metadata=ORIGINAL["metadata"], nbformat=4,
              nbformat_minor=max(5, ORIGINAL["nbformat_minor"]))
    (HERE / spec["notebook"]).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print(spec["notebook"], len(cells), "cells")


if __name__ == "__main__":
    for spec in SPECS.values():
        build(spec)
