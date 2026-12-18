"""Build live_agent_viewer.ipynb. Run from this folder: python make_live_viewer_notebook.py"""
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
# AtomFab · Watch a trained agent live

Load the checkpoints from any `fabrication.zip` and watch a controller fabricate in the **hybrid JAX MD Gym**, one beam command at a time. Each step runs the real environment: synthetic exchange sampling, then four 0.25 fs Tersoff MD steps that check the proposed structure.

The viewer works with archives from `hrm_dt_starter.ipynb`, `hrm_q_starter.ipynb`, `liquid_q_starter.ipynb` and the official `starter.ipynb`. It rebuilds every learner through the archive's own `fabrication_policy.py`, the same code that verifies the submission. Stateful agents (the HRM Decision Transformer and the liquid network) keep their memory across the steps of an episode, exactly as in evaluation.

**What you see**

* **Lattice.** Grey C and blue Si on the periodic cell, Si–Si bonds in blue, green rings on target sites, purple squares on protected and orange diamonds on sensitive sites. Site IDs are printed next to each site.
* **Last command.** The red arrow and ring show the requested Si → C exchange. The dashed blue ring shows where the Si actually landed. After a miss or damage there is no landing.
* **Forces.** Red arrows show the in-plane JAX MD force on each site's occupant after relaxation. The slider sets the length of the longest arrow in Å, and the legend gives that force in eV/Å. Set the slider to 0 to hide them.
* **Scores.** The highest-scoring legal commands before the last step. Q values for HRM‑Q, liquid‑Q and the tabular learner; action probabilities for the HRM‑DT. The chosen command is red. Scores come from a copy of the agent, so displaying them never changes its memory.
* **Log.** Every command, event, Si sites, hops to the target, remaining budgets and MD relaxation time.

Only load archives you trust: `fabrication_policy.py` and the model modules run in this kernel.
""")
code(r"""
# EDIT · Which archive to watch. A fabrication.zip or its extracted folder.
# Recorded examples in checkpoints/: hrm_q_fabrication.zip, liquid_q_fabrication.zip, hrm_dt_fabrication.zip
ARCHIVE = "checkpoints/hrm_q_fabrication.zip"
INCLUDE_BASELINES = True   # Add the planner, greedy, dose-aware and random baselines on the same episode
INTERVAL_MS = 700          # Delay between steps while playing
FORCE_SCALE = 0.8          # Length of the longest force arrow in Å; 0 hides them
""", edit=True)
code("%%writefile live_viewer.py\n" + (HERE / "live_viewer.py").read_text(), hidden=True)
code(r"""
import importlib, json
from pathlib import Path
import pandas as pd
import torch
from IPython.display import display
import live_viewer
importlib.reload(live_viewer)
from live_viewer import LiveViewer, load_archive, baselines

torch.set_num_threads(2)  # Small networks run fastest on few threads next to JAX
plan, controllers, folder = load_archive(ARCHIVE)
if INCLUDE_BASELINES:
    controllers.update(baselines())
design, settings = plan.structure, plan.settings
training = json.loads((folder / "training.json").read_text())
report = json.loads((folder / "report.json").read_text())
print(f"{design.name} · {design.nx} × {design.ny} cells · target {list(design.target)} · "
      f"protected {list(design.protected)} · sensitive {list(design.sensitive)}")
print(f"{settings} · backend {plan.backend} · manual start {plan.manual}")
print("Training seed", training["seed"], "· objectives", training.get("objectives"))
print("Controllers:", ", ".join(controllers))

# The evaluation episodes recorded in the archive; pick any of them in the viewer.
episode_seeds = [run["episode_seed"] for run in report["runs"]["policy"]]
outcomes = pd.DataFrame([{**{"episode": i + 1}, **{
    name: ("✓" if runs[i]["metrics"]["exact_completion"] else "✗") + f" {runs[i]['metrics']['actions']}a"
    for name, runs in report["runs"].items()}} for i in range(len(episode_seeds))]).set_index("episode")
print("Recorded evaluation outcomes (✓ exact build, number of actions):")
display(outcomes)
""")
md(r"""
## Live viewer

Choose a **controller** and an **episode**: a recorded evaluation episode, or a custom seed. Then press **Play** or **Step**. **Reset** restarts the same episode. All controllers face the same start and the same stochastic stream on a given seed. Switch controllers on a failed episode to see where their decisions diverge. The **ms / step** slider sets the playback speed. A JAX MD step takes tens of milliseconds, so very short delays are limited by the simulator.

The first step after loading compiles JAX kernels and can take a few seconds.
""")
code(r"""
viewer = LiveViewer(plan, controllers, seed=episode_seeds[0], episode_seeds=episode_seeds,
                    interval_ms=INTERVAL_MS, force_scale=FORCE_SCALE)
display(viewer.widget)
""")
md(r"""
## Save an episode as a GIF

Static previews and exported notebooks cannot run widgets. This cell plays the controller and episode currently selected in the viewer to the end and saves an animated GIF next to the notebook, ready for a report or slides.
""")
code(r"""
SAVE_GIF = False
if SAVE_GIF:
    name = f"{viewer.picker.value}-seed{viewer.seed.value[:8]}.gif"
    path, frames = viewer.record_gif(name, fps=2)
    print("Saved", path, "with", frames, "frames")
""")

for index, cell in enumerate(cells):
    cell["id"] = f"live-{index:02d}"
nb = dict(cells=cells, metadata={"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python",
                                                "name": "python3"}}, nbformat=4, nbformat_minor=5)
(HERE / "live_agent_viewer.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("live_agent_viewer.ipynb", len(cells), "cells")
