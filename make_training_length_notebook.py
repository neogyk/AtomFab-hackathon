"""Build training_length_study.ipynb. Run from this folder: python make_training_length_notebook.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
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


md(r"""
# AtomFab · How long should the deep Q-learners train?

This notebook reproduces a training-length study for the learners in `hrm_q_starter.ipynb`, `liquid_q_starter.ipynb` and the official starter. The tabular Q learner and **masked PPO**, a standard deep-RL baseline, get the same budgets. Four untrained controllers, including the risk-weighted **graph planner**, run on the same episodes.

**Protocol.** Each learner trains once per budget of beam commands. Every fit and the untrained baselines then face the **same 32 paired episodes**.

| Item | Value |
|---|---|
| Target | Preset bent trimer on a 3 × 2 sheet: target sites (2, 3, 12), protected 6, sensitive 4 and 11 |
| Episode settings | Displacement 2, 18 actions, 32 exposure units, fabrication rates, hybrid JAX MD |
| Reward | The starter's `shaped` reward with its default weights |
| Learners | HRM‑Q and liquid‑Q (CfC) with their notebook defaults; tabular Q with ε = 0.25, α = 0.2, γ = 0.95; masked PPO with the starter's `ppo_settings()` (sb3-contrib MLP, needs the `ppo` extra) |
| Untrained baselines | Graph planner, greedy, dose‑aware and random |
| Budgets | 1,536 (the starter default), 4,096 and 8,192 beam commands |
| Seeds | Training seed 17; tuning seed 2024. This is **not** the starter's evaluation seed 845319, so it stays fresh for a final test. |

**Runtime.** Each learner runs in its own process, with two PyTorch threads each. On an 8-core laptop, the HRM‑Q fits dominate: about 7, 17 and 33 minutes for the three budgets, roughly linear in the budget. The full study takes about an hour. Set `RERUN = False` to load and plot the recorded results instead.

**Reproducibility.** Training and evaluation seeds are fixed, and the JAX MD checks are deterministic. PyTorch on a CPU with a fixed thread count reproduces the recorded numbers on the same machine and versions. A different CPU, BLAS or PyTorch version can change late digits of the network weights and therefore individual decisions. A rerun stores its own file next to the recorded one, and the last cell compares them.
""")
code(r"""
# EDIT · Study design
STEPS = (1536, 4096, 8192)              # Beam commands per fit
LEARNERS = ("baselines", "tabular", "hrm", "liquid", "ppo")  # One process each
TRAIN_SEED = 17
TUNING_SEED = 2024                       # Keep the starter's evaluation seed for the final test
EPISODES = 32
TORCH_THREADS = 2                        # Per process; more oversubscribes the CPU next to JAX
PARALLEL = True                          # Run the learners concurrently
RERUN = False                            # False: load the recorded results in results/
""", edit=True)
code(r"""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

HERE = Path.cwd()
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
RECORDED = RESULTS / "training_length_seed2024.jsonl"
for module in ("hrm_q.py", "liquid_q.py", "ppo_baseline.py", "training_length_worker.py"):
    if not (HERE / module).exists():
        raise FileNotFoundError(f"{module} is missing. Run this notebook from the hackathon folder "
                                "after running hrm_q_starter.ipynb and liquid_q_starter.ipynb once.")
if RERUN and "ppo" in LEARNERS:
    from importlib.util import find_spec
    if find_spec("sb3_contrib") is None:
        raise ImportError('Install the PPO extra with python -m pip install -e ".[ppo]" or remove "ppo" from LEARNERS.')

CONFIG = dict(
    design=dict(name="Bent trimer", nx=3, ny=2, target=[2, 3, 12], protected=[6], sensitive=[4, 11]),
    settings=dict(displacement=2, actions=18, exposure=32),
    weights=dict(distance=1., occupancy=.5, completion=6., geometry=.2, exposure=.08, action=.02, damage=4.),
    steps=list(STEPS), train_seed=TRAIN_SEED, tuning_seed=TUNING_SEED, episodes=EPISODES,
    torch_threads=TORCH_THREADS, baselines=["planner", "greedy", "dose_aware", "random"],
    tabular=dict(epsilon=0.25, alpha=0.2, gamma=0.95), hrm={}, liquid={}, ppo={},
)
print("Recorded results:", RECORDED.name if RECORDED.exists() else "none")
""", hidden=True)
md(r"""
## Run the study

With `RERUN = True`, the cell below starts one worker process per learner and prints a line whenever a fit finishes. Results append to a new timestamped file in `results/`. You can interrupt the kernel: finished fits stay on disk.
""")
code(r"""
if RERUN:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    output = RESULTS / f"training_length_{stamp}.jsonl"
    config_path = RESULTS / f"training_length_{stamp}.config.json"
    config_path.write_text(json.dumps(CONFIG, indent=2))
    worker = HERE / "training_length_worker.py"
    started = time.time()
    procs = {}
    for learner in LEARNERS:
        procs[learner] = subprocess.Popen([sys.executable, str(worker), str(config_path), learner, str(output)],
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if not PARALLEL:
            for line in procs[learner].stdout:
                if "done" in line or "Error" in line:
                    print(f"{(time.time()-started)/60:5.1f} min · {line.strip()}")
            if procs[learner].wait():
                raise RuntimeError(f"{learner} worker failed")
    if PARALLEL:
        import threading
        def follow(name, proc):
            for line in proc.stdout:
                if "done" in line or "Error" in line or "Traceback" in line:
                    print(f"{(time.time()-started)/60:5.1f} min · {line.strip()}", flush=True)
        threads = [threading.Thread(target=follow, args=item) for item in procs.items()]
        for t in threads: t.start()
        for t in threads: t.join()
        failed = [name for name, p in procs.items() if p.wait()]
        if failed:
            raise RuntimeError(f"Workers failed: {failed}")
    SOURCE = output
else:
    SOURCE = RECORDED
print("Using", SOURCE.name)
""")
md(r"""
## Results

Completion shows exact builds out of the panel with a 95% Wilson interval. Damage counts trials with any damage event. Exposure and actions are means over valid trials. Grey lines are the untrained planner, greedy and dose‑aware controllers on the same panel. Random appears in the table only.
""")
code(r"""
def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half

def load(path):
    frame = pd.DataFrame([json.loads(line) for line in path.read_text().splitlines() if line.strip()])
    frame["completion_pct"] = 100 * frame.builds / frame.episodes
    lo, hi = wilson(frame.builds.to_numpy(float), frame.episodes.to_numpy(float))
    frame["ci95_pct"] = [f"{100*a:.0f}–{100*b:.0f}" for a, b in zip(lo, hi)]
    frame["lo"], frame["hi"] = 100 * lo, 100 * hi
    return frame

data = load(SOURCE)
columns = ["learner", "steps", "builds", "episodes", "completion_pct", "ci95_pct", "damaged",
           "accuracy", "exposure", "actions", "train_s"]
display(data[columns].sort_values(["learner", "steps"]).set_index(["learner", "steps"]).round(2))

LABELS = {"tabular": "Tabular Q", "ppo": "Masked PPO", "hrm": "HRM‑Q", "liquid": "Liquid‑Q (CfC)"}
COLORS = {"tabular": "#6b6b6b", "ppo": "#7d5ba6", "hrm": "#147680", "liquid": "#d69240"}
# Random is listed in the table only; its exposure would compress the panels.
BASE = {"planner": ("Planner", "-."), "greedy": ("Greedy", ":"), "dose_aware": ("Dose-aware", "--")}
learned = data[data.learner.isin(LABELS)]
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), layout="constrained")
for ax, metric, title in zip(axes, ("completion_pct", "exposure", "actions"),
                             ("Exact builds (%) · 95% interval", "Mean exposure (units)", "Mean beam actions")):
    for name, label in LABELS.items():
        part = learned[learned.learner == name].sort_values("steps")
        if part.empty:
            continue
        if metric == "completion_pct":
            ax.errorbar(part.steps, part[metric], yerr=[part[metric] - part.lo, part.hi - part[metric]],
                        color=COLORS[name], lw=2, ms=8, marker="o", capsize=3, label=label)
        else:
            ax.plot(part.steps, part[metric], "o-", color=COLORS[name], lw=2, ms=8, label=label)
    for name, (label, style) in BASE.items():
        row = data[data.learner == name]
        if len(row):
            ax.axhline(float(row[metric].iloc[0]), color="0.45", ls=style, lw=1, label=label)
    ax.set(title=title, xlabel="Training beam commands", xscale="log")
    ax.set_xticks(sorted(learned.steps.unique()), [f"{s:,}" for s in sorted(learned.steps.unique())])
    ax.minorticks_off()
axes[0].legend(frameon=False, fontsize=8, loc="lower right")
fig.suptitle(f"Bent trimer · training seed {int(data.train_seed.iloc[0])} · tuning seed "
             f"{int(data.tuning_seed.iloc[0])} · {int(data.episodes.iloc[0])} paired episodes")
plt.show()
print("Versions", data.versions.iloc[0])
""", hidden=True)
md(r"""
## Compare a rerun with the recorded results

When a rerun exists, this table lines up its numbers with the recorded ones. On the same machine and versions they should match. Elsewhere, expect small differences in individual decisions (see the reproducibility note at the top).
""")
code(r"""
if SOURCE != RECORDED and RECORDED.exists():
    keys = ["learner", "steps"]
    both = load(RECORDED)[keys + ["builds", "damaged", "exposure", "actions"]].merge(
        data[keys + ["builds", "damaged", "exposure", "actions"]], on=keys, suffixes=(" recorded", " rerun"))
    display(both.set_index(keys).round(3))
else:
    print("No rerun to compare. Set RERUN = True to reproduce the study.")
""", hidden=True)
md(r"""
## Recorded findings (training seed 17, tuning seed 2024, 32 episodes)

FINDINGS_PLACEHOLDER
""")

for index, cell in enumerate(cells):
    cell["id"] = f"trainlen-{index:02d}"
nb = dict(cells=cells, metadata={"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python",
                                                "name": "python3"}}, nbformat=4, nbformat_minor=5)
findings = (HERE / "results" / "training_length_findings.md")
text = json.dumps(nb, indent=1, ensure_ascii=False)
if findings.exists():
    text = text.replace("FINDINGS_PLACEHOLDER", json.dumps(findings.read_text().strip())[1:-1])
(HERE / "training_length_study.ipynb").write_text(text + "\n")
print("training_length_study.ipynb", len(cells), "cells")
