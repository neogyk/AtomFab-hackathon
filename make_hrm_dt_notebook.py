"""Build hackathon/hrm_dt_starter.ipynb from the official starter and hrm_dt.py."""
import copy, json, sys
from pathlib import Path

HERE = Path(sys.argv[1])  # atomfab-gym/hackathon
orig = json.loads((HERE / "starter.ipynb").read_text())
module = (HERE / "hrm_dt.py").read_text()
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


def md(text, **meta):
    cells.append(dict(cell_type="markdown", metadata=meta, source=text.strip("\n").splitlines(True)))


def code(text, hidden=False, edit=False):
    meta = {}
    if hidden:
        meta["jupyter"] = {"source_hidden": True}
    if edit:
        meta["tags"] = ["edit-me"]
    cells.append(dict(cell_type="code", metadata=meta, execution_count=None, outputs=[],
                      source=text.strip("\n").splitlines(True)))


def original(i):
    cell = copy.deepcopy(orig["cells"][i])
    if cell["cell_type"] == "code":
        cell["outputs"], cell["execution_count"] = [], None
    cells.append(cell)


def src(i):
    return "".join(orig["cells"][i]["source"])


# ---------------------------------------------------------------- 1 · intro
md(r"""
# AtomFab challenge · HRM Decision Transformer

Build a silicon structure in graphene while minimizing beam exposure, unnecessary actions and damage. Train and evaluate your agent with **hybrid JAX MD**: the simulator samples exchange proposals, then runs molecular dynamics to check each proposed structure.

This version of the starter replaces the tabular Q learner with a **Decision Transformer** whose transformer is a **Hierarchical Reasoning Model (HRM)**. Everything else — target designer, reward cell, paired evaluation against the baselines, replay viewer and the verified `fabrication.zip` — follows the official `starter.ipynb`.

## 1 · Your first build

Choose **Run → Run All Cells** in JupyterLab. You’ll train two HRM Decision Transformers (shaped and sparse reward), the exposure learner and the original Q learner, compare them with the baselines on identical trials, watch the attempts and get a verified ZIP. Then try the cells marked **EDIT**. Change one thing at a time and rerun from your edit down.

**1. Draw a target** → **2. Choose a reward** → **3. Teach an agent** → **4. Steer it with a return**

### The idea, adapted to AtomFab

| Ingredient | Adaptation in this notebook |
|---|---|
| **Decision Transformer** — control as sequence modelling of (return‑to‑go, state, action) | One beam command is one timestep. Tokens are `R̂ₜ`, `sₜ` and `aₜ`. `sₜ` flattens per‑site features (Si, target, protected, hops to target, Si slot, synthetic rates, **JAX MD force and speed on the occupant**) plus the remaining action and exposure budgets. `aₜ` is one of the `9 × Si slots` joint commands (Si, neighbour, 1–3 exposure units). The command is read from the `sₜ` output, and the Gym action mask removes illegal commands before the softmax. |
| **HRM** instead of the transformer stack | Two causal reasoning modules run recurrently over the token window. The fast low level `L` updates every iteration from `(tokens, z_L, z_H)`. The slow high level `H` updates every `period` iterations from `(z_L, z_H)`. `cycles` sets the number of high-level updates. Only the final iteration is differentiated (HRM one‑step gradient). This is a pure‑PyTorch port of `graph_mixer/hrm.py`. The port fixes its `CombineHiddens`, which normalized the wrong slice of hidden states. |
| **Offline trajectories** | A DT learns from episodes with a spread of returns. The first `offline_fraction` of the beam budget collects episodes **in the supplied hybrid environment** with a behaviour mix of greedy, dose‑aware, noisy‑greedy and random commands. |
| **Online Decision Transformer** | The rest of the budget runs the model itself, conditioned on a high return, with softmax sampling and ε exploration. New episodes are relabelled with the returns they actually earned, and the model is refitted after each round. |
| **Return‑to‑go at evaluation** | Evaluation policies only see observations. The agent re‑evaluates **your reward function** from consecutive observations (matching distance, occupancy, exposure, geometry) to decrement `R̂`. Damage ends an episode, so it never needs reconstructing. |

```
R̂₁ s₁ a₁ … R̂ₜ sₜ ─► ┌ HRM ×cycles ──────────────────────────────┐ ─► z_H(sₜ) ─► masked logits ─► aₜ
                     │ z_L ← L(x, z_L, z_H)       every iteration │
                     │ z_H ← H(z_L, z_H)          every period    │
                     └────────────────────────────────────────────┘
```

Every learner gets the same number of beam commands (`TRAIN_STEPS`). The DT's behaviour data includes the greedy and dose‑aware baselines, so the fair question is whether return conditioning **improves on** its data. Set `behaviors=dict(random=1.)` in EDIT 3 for a demonstration‑free run.
""")

# ---------------------------------------------------------------- 2 · setup
md(r"""
## 2 · Set up the experiment

Install once from the repository root with `python -m pip install -e ".[notebook,physics]"`, plus PyTorch: `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`. See the [setup guide](README.md) for cloning and optional packages.

A CPU is sufficient. The first reset and exchange compile JAX kernels. Each HRM‑DT fit takes one to three minutes on a laptop CPU. Each fit gets the same number of beam commands. Keep the evaluation seed fixed while comparing ideas, then use a **fresh seed** for your final test.

Expand the folded cell below the four settings for Q-learning parameters, extra training seeds, the graph planner and whether to include the Q learner as a comparator.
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
    '# Small sequence models run fastest on few threads; more oversubscribe the CPU next to JAX.\n'
    'torch.set_num_threads(2)\n'
    'print("AtomFab Gym", version("atomfab-gym"), "· Python", sys.version.split()[0], "· PyTorch",\n'
    '      torch.__version__, "· hybrid JAX MD")')
assert "INCLUDE_PPO" in setup and "INCLUDE_Q_BASELINE" in setup and "import torch" in setup and "PyTorch" in setup
code(setup, hidden=True)

# ---------------------------------------------------------------- 3-5 · unchanged
for i in range(4, 11):
    original(i)

# ---------------------------------------------------------------- 6 · agent
md(r"""
## 6 · Train an HRM Decision Transformer

**EDIT 3 of 3 · Agent.** The folded cell below writes `hrm_dt.py` next to this notebook and imports it. The submission archive copies this file, so `fabrication_policy.py` can rebuild the model. It contains:

- `HRM`, the hierarchical reasoner: `levels` causal modules, each updated every `period**level` iterations for `cycles` high‑level updates.
- `HRMDecisionTransformer`, which embeds `(R̂, s, a)` with timestep and token‑type embeddings, applies the HRM with a causal and padding mask, and reads action logits from the state tokens.
- `Featurizer`, which turns the observation into the state vector. Add or remove features here, for example positions or a local force projection.
- `HRMDTAgent.train`, which collects offline behaviour episodes, fits the model, then runs online rounds. Every interaction calls `reset` and `step` on the environment passed to `train_agent`.
- `observed_reward`, which rebuilds the `RewardTransition.info` fields from observations. If your reward in section 5 reads other `info` keys, extend it.

<details><summary>Things to try</summary>

* **Ablate the hierarchy:** `levels=1, cycles=1` turns the HRM into a plain one‑block causal transformer, which is the classic DT. `cycles=4` gives more reasoning steps.
* **Context:** `context=1` makes the model Markov. Larger windows let it react to recent misses.
* **Data:** change `behaviors`, `offline_fraction` or `online_rounds`. With `offline_fraction=1.` and `online_rounds=0` you get a purely offline DT.
* **Return target:** `return_quantile` and `return_boost` set the initial `R̂`. Section 7b sweeps it after training.
* **Seeds:** add training seeds in section 2. Each fit is evaluated on the same panel.

</details>
""")
code("%%writefile hrm_dt.py\n" + module, hidden=True)
code(r"""
import importlib
import hrm_dt
importlib.reload(hrm_dt)
from hrm_dt import HRMDTAgent, Controller, HRM_DT_DEFAULTS, observed_reward
from atomfab_gym.agents.tabular_agent import Agent
from atomfab_gym.agents.reference import ExposureAgent

# The return-to-go bookkeeping must reproduce the training reward on non-terminal steps.
with FabricationEnv(design, settings, manual=manual, reward_fn=shaped, backend=BACKEND) as check:
    state, _ = check.reset(seed=TRAIN_SEED)
    command = int(legal_actions(state)[0])
    nxt, paid, done, cut, event = check.step(command)
    if not (done or cut):
        rebuilt = observed_reward(shaped, state, command, nxt)
        assert abs(rebuilt - paid) < 1e-9, (rebuilt, paid, event["reward_terms"])
        print(f"Reward rebuilt from observations {rebuilt:+.3f} = environment reward {paid:+.3f}")
""")
code("%%writefile ppo_baseline.py\n" + (HERE / "ppo_baseline.py").read_text(), hidden=True)
code("import importlib\n" + PPO_IMPORT)
code(r"""
# EDIT 3 · HRM Decision Transformer settings. Every option is listed in HRM_DT_DEFAULTS.
DT = dict(context=8, dim=64, heads=4, depth=1,
          levels=2, period=2, cycles=2,          # HRM: low level every step, high level every 2nd, 2 cycles
          offline_fraction=0.5, behaviors=dict(greedy=.25, dose_aware=.25, noisy_greedy=.25, random=.25),
          offline_updates=600, online_rounds=4, online_updates=150,
          return_quantile=0.9, return_boost=1.0)

# Both the shaped and sparse fits use this learner. objective is the reward function in use,
# needed to update the return-to-go from observations at evaluation time.
def train_agent(env, seed, objective):
    return HRMDTAgent.train(env, steps=LEARNING["steps"], seed=seed, objective=objective, **DT)

# Both HRM-DT fits and the Q learner use this rule in evaluation and replay.
def policy(observation, agent=None):
    if agent is None:
        agent = learned  # Default fit, also available after checkpoint reload
    action = agent(observation)
    if action not in legal_actions(observation):
        raise ValueError("Select a joint command from the current action mask.")
    return action
""", edit=True)
fit_cell = r"""
def evaluation_policies(models):
    # Controller forwards evaluate()'s per-episode reset to the stateful Decision Transformer.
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
                agents[name] = train_agent(env, seed, objective)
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
"""
code(fit_cell, hidden=True)
md(r"""
### Training diagnostics

The left panel shows the action cross‑entropy. Dotted lines mark the start of each online refit. The right panel shows the return of every complete training episode, coloured by who chose the commands. Online episodes should climb towards the best behaviour returns. The table reports the conditioning target the agent will use.
""")
code(r"""
DT_NAMES = {"policy": "Shaped HRM-DT", "sparse": "Sparse HRM-DT"}
COLORS = {"policy": "#147680", "sparse": "#d69240"}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
for name, label in DT_NAMES.items():
    log = agents[name].log
    axes[0].plot(log["loss"], color=COLORS[name], lw=1.5, label=label)
cfg = agents["policy"].config
for r in range(cfg["online_rounds"]):
    axes[0].axvline(cfg["offline_updates"] + r * cfg["online_updates"], color="0.8", ls=":", lw=1)
axes[0].set(title="Masked action cross-entropy", xlabel="Gradient update", ylabel="Loss")
axes[0].legend(frameon=False)

episodes = pd.DataFrame(agents["policy"].log["episodes"])
for source, color in [("random", "0.75"), ("noisy_greedy", "0.55"), ("dose_aware", "#8a7fb8"),
                      ("greedy", "#5c5c5c"), ("online", COLORS["policy"])]:
    part = episodes[episodes.source == source]
    if len(part):
        axes[1].scatter(part.step, part.ret, s=14, color=color, label=source, alpha=.85)
axes[1].axhline(cfg["target_return"], color=COLORS["policy"], ls="--", lw=1, label="target R̂₀")
axes[1].set(title="Shaped HRM-DT · training episode returns", xlabel="Beam commands used", ylabel="Return")
axes[1].legend(frameon=False, fontsize=8, ncols=2)
plt.show()

rows = []
for name, label in DT_NAMES.items():
    a = agents[name]
    ep = pd.DataFrame(a.log["episodes"])
    for source, part in ep.groupby("source"):
        rows.append(dict(learner=label, source=source, episodes=len(part), success=part.success.mean(),
                         mean_return=part.ret.mean(), mean_length=part.length.mean()))
display(pd.DataFrame(rows).set_index(["learner", "source"]).round(3))
for name, label in DT_NAMES.items():
    c = agents[name].config
    params = sum(p.numel() for p in agents[name].model.parameters())
    print(f"{label}: {params:,} parameters · R̂₀ = {c['target_return']:.2f} · return scale {c['return_scale']:.2f} "
          f"· {c['train_seconds']:.1f} s · beam commands {agents[name].log['phase_steps']}")
""", hidden=True)

# ---------------------------------------------------------------- 7 · compare
md(r"""
## 7 · Compare controllers

Start with **exact completion** and **trials with damage**. Then compare actions and exposure. A failed run can be cheap. All controllers face the same starts, budgets and stochastic streams.

| Column | How actions are chosen |
|---|---|
| `policy` and `sparse` | HRM Decision Transformer trained with the shaped and completion-only rewards |
| `exposure` | Greedy movement with learned exposure |
| `q_learner` | The original starter's tabular Q learner (shaped reward), if `INCLUDE_Q_BASELINE` |
| `ppo` | Masked PPO, a standard deep-RL learner: sb3-contrib MLP on the full observation, shaped reward, same beam budget, if `INCLUDE_PPO` |
| `random`, `greedy`, `dose_aware`, `planner` | Untrained controllers using random legal commands, immediate progress, expected progress per cost, or a risk-weighted shortest-path plan (`INCLUDE_PLANNER`) |

The coverage table counts decisions on layouts that never occurred during training. The Q learner falls back on its first legal command there. The HRM‑DT has **no fallback**: it generalizes from features, so its `unseen_fraction` measures extrapolation.

<details><summary>Example run with the defaults (one run; thread count and BLAS can shift details)</summary>

Bent trimer, 1,536 beam commands per fit, training seed 17, evaluation seed 845319, 16 paired trials, 10 distinct starts.

| Controller | Exact builds | Mean accuracy | Trials with damage | Mean exposure | Mean actions |
|---|---:|---:|---:|---:|---:|
| Shaped HRM‑DT | 8/16 | 70.8% | 6/16 | 8.94 | 6.94 |
| Sparse HRM‑DT | 8/16 | 70.8% | 7/16 | 7.88 | 5.88 |
| Learned exposure | 12/16 | 89.6% | 4/16 | 5.94 | 2.06 |
| Q learner (shaped) | 9/16 | 75.0% | 4/16 | 8.69 | 6.44 |
| Random | 1/16 | 35.4% | 10/16 | 17.81 | 9.44 |
| Greedy | 14/16 | 93.8% | 2/16 | 5.75 | 5.75 |
| Dose-aware | 12/16 | 89.6% | 4/16 | 5.88 | 2.88 |

Return conditioning works: in 7b, completion rose from 4/16 at the 25th‑percentile target to 8/16 at the 75th. However, the HRM‑DT still trails its best behaviour data (dose‑aware completes 88% of its training episodes). One likely cause: in a stochastic environment, a high return‑to‑go also selects *lucky* episodes, not only good commands (Paster et al., 2022, “You Can’t Count on Luck”). The other likely cause is that roughly 300 episodes are few for a 200k‑parameter sequence model. Next steps: more `offline_updates`, a smaller `dim`, `context=1`, return‑to‑go based on expected rather than realized outcomes, or more beam commands, keeping the comparison fair.

</details>

<details><summary>How to read the metrics</summary>

Accuracy is the share of target sites occupied. Distance is the minimum total graph hops to match the target. Efficiency divides initial distance by actions or exposure on completed builds only. Times measure computation. A dash means unavailable.

Completion rates use all trials. Damage and means ± one standard deviation use valid trials. The reward comparison gives 95% Wilson intervals among valid trials, with unknown outcomes listed separately. Check silicon count, geometry, constraints, starting displacement, budgets and rates before comparing different targets.

</details>
""")
compare = src(15)
compare = compare.replace(
    'training = dict(backend=BACKEND, relaxed_swaps=relaxed, seed=seed, learning=LEARNING, weights=WEIGHT, manual_start=manual,\n'
    '                    initial=design.initial, objectives={"policy": "shaped", "sparse": "sparse", "exposure": "shaped"})',
    'training = dict(backend=BACKEND, relaxed_swaps=relaxed, seed=seed, learning=LEARNING, dt=DT, weights=WEIGHT,\n'
    '                    manual_start=manual, initial=design.initial,\n'
    '                    objectives={k: v for k, v in OBJECTIVES.items() if k in agents},\n'
    '                    target_return={k: a.config["target_return"] for k, a in agents.items() if isinstance(a, HRMDTAgent)})')
compare = compare.replace('agent_description="Joint commands and learned exposure"',
                          'agent_description="HRM Decision Transformer (hierarchical reasoning backbone, online DT)"')
compare = compare.replace(
    "        elif type(agent) is ExposureAgent:",
    "        elif type(agent) in (ExposureAgent, HRMDTAgent, PPOAgent):")
compare = compare.replace('names = {"policy": "Shaped", "sparse": "Sparse"}',
                          'names = {"policy": "Shaped HRM-DT", "sparse": "Sparse HRM-DT"}')
assert "dt=DT" in compare and "HRMDTAgent)" in compare and "Shaped HRM-DT" in compare
code(compare, hidden=True)

md(r"""
### 7b · Steer the agent with the return‑to‑go

A Decision Transformer is a *conditional* policy. The same weights act differently when asked for a different return. The sweep below re‑evaluates the shaped HRM‑DT on the **same panel** with initial targets taken from quantiles of its training returns, plus one above anything it has seen. If conditioning works, higher targets should buy completion. Too high a target is out of distribution and often hurts.

Treat this as **tuning**. If you change `return_quantile` because of it, confirm on a fresh `EVAL_SEED`.
""")
code(r"""
RUN_RTG_SWEEP = True
if RUN_RTG_SWEEP:
    train_returns = np.array([e["ret"] for e in agents["policy"].log["episodes"]])
    levels = {f"q{int(100*q)}": float(np.quantile(train_returns, q)) for q in (0.25, 0.5, 0.75, 0.9, 1.0)}
    levels["1.5×max"] = 1.5 * float(train_returns.max())
    sweep = {k: Controller(agents["policy"].with_target(v), policy) for k, v in levels.items()}
    first, *rest = sweep
    swept = evaluate(plan, sweep[first], comparators={k: sweep[k] for k in rest}, seed=EVAL_SEED)
    label = {"policy": first, **{k: k for k in rest}}  # evaluate() names its first controller "policy"
    table = pd.DataFrame([dict(target=label[k], R0=levels[label[k]], completion=s["completion_rate"],
                               damage=s["damage_rate"], accuracy=s["accuracy_pct"]["mean"],
                               exposure=s["exposure"]["mean"], actions=s["actions"]["mean"])
                          for k, s in swept["summaries"].items()])
    display(table.set_index("target").round(3))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), layout="constrained")
    axes[0].plot(table.R0, 100 * table.completion, "o-", color="#147680", lw=2, ms=8)
    axes[0].set(title="Exact builds (%)", xlabel="Initial return-to-go R̂₀")
    axes[1].plot(table.R0, table.exposure, "o-", color="#147680", lw=2, ms=8)
    axes[1].set(title="Mean exposure (units)", xlabel="Initial return-to-go R̂₀")
    plt.show()
""")

# ---------------------------------------------------------------- 8 · replay
original(16)
original(17)

# ---------------------------------------------------------------- 9 · submission
md(r"""
## 9 · Download your submission

**EDIT · Write‑up.** Fill in `NOTES` below. The next cell adds the numbers the [submission guide](README.md#expected-submission) asks for: training steps, seeds, evaluation episodes, distinct starts, and completion, accuracy, damage, exposure and actions for every controller. It saves the result as `SUBMISSION.md` inside the archive.

After verification, click **Download fabrication.zip**. Extract it to watch `report.html` offline. Run `python fabrication_policy.py` in that folder, with the same environment plus PyTorch, to rebuild the HRM‑DT from `hrm_dt.py`, reload the checkpoints and verify the learned trajectories. Only run code you trust.
""")
code(r"""
# EDIT · Your short explanation. Report a failure or limitation honestly.
NOTES = dict(
    target="Bent trimer on a 3 × 2 sheet (preset). Replace with your own design.",
    difficulty="Random starts at the preset displacement; see the table for budgets.",
    reward="Shaped: hop distance, occupancy, Si–Si target bonds, completion, minus exposure, actions and damage.",
    policy=("HRM Decision Transformer: (R̂, s, a) tokens, two-level hierarchical reasoner (L every step, "
            "H every 2nd, 2 cycles, one-step gradient), action mask; offline behaviour data then online DT rounds."),
    findings="…",
    failure="…",
)
""", edit=True)
code(r"""
def results_table(report):
    rows = []
    for name, runs in report["runs"].items():
        valid = [r["metrics"] for r in runs if r["metrics"]["valid"]]
        s = report["summaries"][name]
        rows.append({"Controller": name, "Exact builds": f"{sum(m['exact_completion'] for m in valid)}/{len(runs)}",
                     "Mean accuracy": f"{s['accuracy_pct']['mean']:.1f}%",
                     "Trials with damage": f"{sum(m['damage_events'] > 0 for m in valid)}/{len(valid)}",
                     "Mean exposure": f"{s['exposure']['mean']:.2f}", "Mean actions": f"{s['actions']['mean']:.2f}"})
    return pd.DataFrame(rows).set_index("Controller")

def markdown_table(frame):
    header = [frame.index.name, *frame.columns]
    rows = [[str(i), *map(str, row)] for i, row in zip(frame.index, frame.values)]
    return "\n".join("| " + " | ".join(r) + " |" for r in [header, ["---"] * len(header), *rows])

def writeup(seed, report):
    starts = report["summaries"]["policy"]["distinct_starts"]
    lines = [f"# {design.name} · HRM Decision Transformer", "",
             *(f"**{k.capitalize()}.** {v}" + "\n" for k, v in NOTES.items()),
             "## Protocol", "",
             f"- Backend: hybrid JAX MD · lattice {design.nx} × {design.ny} · target sites {list(design.target)}",
             f"- Settings: {asdict(settings)}",
             f"- Training: {LEARNING['steps']} beam commands per fit · training seed {seed} (all seeds {list(TRAIN_SEEDS)})",
             f"- HRM-DT: {json.dumps(DT)}",
             f"- Evaluation: {EPISODES} paired episodes · evaluation seed {EVAL_SEED} · {starts} distinct starts",
             "", "## Results", "", markdown_table(results_table(report)), ""]
    return "\n".join(lines)

display(results_table(results))
""", hidden=True)
submit = src(19)
submit = submit.replace(
    '# For other models, update the loaders. The shipped learners both have JSON save and load methods.\n'
    'LOADERS = {"policy": (Agent, "agent.json"), "sparse": (Agent, "sparse-agent.json"),\n'
    '           "exposure": (ExposureAgent, "exposure-agent.json")}',
    '# Loaders: class, checkpoint file and the objective the return-to-go is measured with.\n'
    'LOADERS = {"policy": (HRMDTAgent, "hrm-dt-shaped.pt", "shaped"),\n'
    '           "sparse": (HRMDTAgent, "hrm-dt-sparse.pt", "sparse"),\n'
    '           "exposure": (ExposureAgent, "exposure-agent.json", None),\n'
    '           "q_learner": (Agent, "q-agent.json", None),\n'
    '           "ppo": (PPOAgent, "ppo-agent.zip", None)}\n'
    'import shutil')
submit = submit.replace(
    '                  versions={p: version(p) for p in ("atomfab-gym", "numpy", "gymnasium", "scipy", "ase", "jax", "jax-md")})',
    '                  versions={p: version(p) for p in ("atomfab-gym", "numpy", "gymnasium", "scipy", "ase", "jax", "jax-md", "torch")})')
submit = submit.replace(
    '    for name, agent in models.items():\n        agent.save(directory / LOADERS[name][1])\n',
    '    for name, agent in models.items():\n        agent.save(directory / LOADERS[name][1])\n'
    '    shutil.copy(Path(hrm_dt.__file__), directory / "hrm_dt.py")\n'
    '    (directory / "requirements.txt").write_text("\\n".join(\n'
    '        f"{p}=={version(p)}" for p in ("atomfab-gym", "jax", "jax-md", "torch", "numpy", "scipy")) + "\\n")\n'
    '    (directory / "SUBMISSION.md").write_text(writeup(report["training"]["seed"], report), encoding="utf8")\n'
    '    if "ppo" in models:\n'
    '        shutil.copy(Path(ppo_baseline.__file__), directory / "ppo_baseline.py")\n'
    '        with (directory / "requirements.txt").open("a") as requirements:\n'
    '            requirements.write("".join(f"{p}=={version(p)}\\n" for p in ("stable-baselines3", "sb3-contrib")))\n')
submit = submit.replace(
    "from atomfab_gym.agents.reference import ExposureAgent\nfrom atomfab_gym.evaluation.policy import EvaluationPlan, evaluate\n",
    "from atomfab_gym.agents.reference import ExposureAgent\nfrom atomfab_gym.evaluation.policy import EvaluationPlan, evaluate\n"
    "import torch\nfrom hrm_dt import HRMDTAgent, Controller, HRM_DT_DEFAULTS\n")
submit = submit.replace(
    'WEIGHT, LEARNING = config["weights"], config["learning"]\n',
    'WEIGHT, LEARNING, DT = config["weights"], config["learning"], config["dt"]\n')
submit = submit.replace(
    '''    source += "\\nloaded = {\\n" + "".join(
        f"    {name!r}: {cls.__name__}.load(HERE / {file!r}),\\n" for name, (cls, file) in LOADERS.items())''',
    '''    source += "\\nloaded = {\\n" + "".join(
        f"    {name!r}: {cls.__name__}.load(HERE / {file!r}" + (f", objective={goal})" if goal else ")") + ",\\n"
        for name, (cls, file, goal) in LOADERS.items() if name in models)''')
submit = submit.replace(
    'learned, sparse_agent, exposure_agent = loaded["policy"], loaded["sparse"], loaded["exposure"]\n',
    'learned = loaded["policy"]\n')
for needle in ("hrm-dt-shaped.pt", '"torch")}', "shutil.copy", "from hrm_dt import", 'config["dt"]',
               "objective={goal}", 'learned = loaded["policy"]\n'):
    assert needle in submit, needle
submit = submit.replace(
    '    source += "\\n\\n".join(inspect.getsource(fn)',
    '    if "ppo" in models:\n        source += "from ppo_baseline import PPOAgent\\n"\n'
    '    source += "\\n\\n".join(inspect.getsource(fn)')
assert 'source += "from ppo_baseline import PPOAgent' in submit and 'ppo_baseline.py")' in submit
code(submit, hidden=True)

# ---------------------------------------------------------------- 10 · optional lab (verbatim)
for i in range(20, len(orig["cells"])):
    original(i)

for index, cell in enumerate(cells):
    cell["id"] = f"hrmdt-{index:02d}"
nb = dict(cells=cells, metadata=orig["metadata"], nbformat=orig["nbformat"], nbformat_minor=max(5, orig["nbformat_minor"]))
(HERE / "hrm_dt_starter.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("cells", len(cells))
