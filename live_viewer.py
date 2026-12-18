"""Load the controllers of a fabrication.zip and watch them act live in the hybrid Gym.

load_archive() rebuilds every learner through the archive's own fabrication_policy.py,
so HRM-DT, HRM-Q, liquid-Q and the original starter archives all load the same way.
LiveViewer steps a FabricationEnv one beam command at a time and redraws the lattice,
the requested and realized sites, JAX MD forces, the agent's scores and the budgets.
"""
import copy
import runpy
import sys
import zipfile
from functools import partial
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, display
from matplotlib.collections import LineCollection

from atomfab_gym import FabricationEnv, decode_action, legal_actions, silicon_sites
from atomfab_gym.agents.reference import BASELINES, baseline
from atomfab_gym.evaluation.policy import EvaluationPlan
from atomfab_gym.visualization.report_html import lattice_projection

AGENT_MODULES = ("hrm_dt", "hrm_q", "liquid_q")


def load_archive(path):
    """Return (plan, controllers, folder) for a fabrication.zip or an extracted folder.

    The archive's fabrication_policy.py and model modules run in this kernel. Only load
    archives you trust. The checkpoints themselves load with weights_only=True.
    """
    path = Path(path).expanduser().resolve()
    if path.is_file() and path.suffix == ".zip":
        folder = Path(mkdtemp(prefix="atomfab-live-"))
        with zipfile.ZipFile(path) as archive:
            archive.extractall(folder)
    elif path.is_dir():
        folder = path
    else:
        raise FileNotFoundError(f"Expected fabrication.zip or its extracted folder, got {path}")
    script = folder / "fabrication_policy.py"
    if not script.exists():
        raise FileNotFoundError(f"{script} is missing")
    # Use the archive's model code, not a cached copy from another notebook.
    for name in AGENT_MODULES:
        sys.modules.pop(name, None)
    sys.path.insert(0, str(folder))
    try:
        namespace = runpy.run_path(str(script), run_name="fabrication_policy")
    finally:
        sys.path.remove(str(folder))
    plan = EvaluationPlan.load(folder / "evaluation-plan.json")
    primary, others = namespace["evaluation_policies"](namespace["loaded"])
    controllers = {"policy": primary, **others}
    return plan, controllers, folder


def baselines(seed=0):
    return {name: baseline(name, seed=seed) for name in ("planner", "greedy", "dose_aware", "random")}


def inner_agent(controller):
    """The model behind a Controller, a functools.partial or a bare agent."""
    if hasattr(controller, "agent"):
        return controller.agent
    if isinstance(controller, partial):
        return controller.keywords.get("agent")
    return controller


def scores(controller, obs):
    """Scores of every command, computed on a copy so the live agent's memory is untouched.

    Returns (values, kind) or (None, None) when the controller exposes no scores.
    """
    agent = inner_agent(controller)
    if agent is None:
        return None, None
    if hasattr(agent, "q_values"):
        return copy.deepcopy(agent).q_values(obs), "Q value"
    if hasattr(agent, "logits"):
        logits = copy.deepcopy(agent).logits(obs)
        legal = obs["action_mask"].astype(bool)
        p = np.zeros_like(logits)
        z = logits[legal] - logits[legal].max()
        p[legal] = np.exp(z) / np.exp(z).sum()
        return p, "Probability"
    if hasattr(agent, "q") and hasattr(agent, "state"):
        values = agent.q.get(agent.state(obs))
        return (None, None) if values is None else (np.asarray(values, float), "Q value (table)")
    return None, None


class LiveViewer:
    """Step a controller through one episode with Play, Step and Reset controls."""

    def __init__(self, plan, controllers, *, seed=0, episode_seeds=(), interval_ms=700, top=8, force_scale=0.8):
        self.plan, self.controllers, self.top = plan, controllers, top
        self.env = FabricationEnv(plan.structure, plan.settings, si_slots=plan.si_slots,
                                  manual=plan.manual, backend=plan.backend)
        self.xy, self.edges = lattice_projection(self.env.lattice)
        self.picker = widgets.Dropdown(options=list(controllers), description="Controller")
        # Evaluation seeds exceed JavaScript's integer range, so the seed is edited as text.
        self.seed = widgets.Text(value=str(seed), description="Seed")
        self.episode = widgets.Dropdown(options=[("custom seed", None)] + [
            (f"evaluation episode {i + 1}", str(s)) for i, s in enumerate(episode_seeds)], description="Episode")
        self.reset_button = widgets.Button(description="Reset", icon="refresh")
        self.step_button = widgets.Button(description="Step", icon="step-forward")
        self.play = widgets.Play(value=0, min=0, max=10**6, step=1, interval=interval_ms, description="Play")
        self.speed = widgets.IntSlider(value=interval_ms, min=150, max=3000, step=50,
                                       description="ms / step", continuous_update=False)
        self.forces = widgets.FloatSlider(value=force_scale, min=0., max=1.5, step=.1,
                                          description="Force arrow Å", continuous_update=False)
        self.figure, self.log = widgets.Output(), widgets.Output()
        widgets.jslink((self.speed, "value"), (self.play, "interval"))
        self.reset_button.on_click(lambda _: self.reset())
        self.step_button.on_click(lambda _: self.advance())
        self.play.observe(self._tick, names="value")
        self.picker.observe(lambda _: self.reset(), names="value")
        self.episode.observe(self._choose_episode, names="value")
        self.forces.observe(lambda _: self.draw(), names="value")
        self.widget = widgets.VBox([
            widgets.HBox([self.picker, self.episode, self.seed, self.reset_button]),
            widgets.HBox([self.play, self.step_button, self.speed, self.forces]),
            self.figure, self.log])
        self._ticking = False
        self.reset()

    # -- episode control
    def _choose_episode(self, change):
        if change["new"] is not None:
            self.seed.value = change["new"]
            self.reset()

    def reset(self):
        self.play.playing = False
        name = self.picker.value
        if name in BASELINES:
            # evaluate() seeds baseline i with the episode index; match it for recorded episodes.
            index = next((i for i, (_, s) in enumerate(self.episode.options[1:]) if s == self.seed.value.strip()), 0)
            self.controller = baseline(name, seed=index)
        else:
            self.controller = self.controllers[name]
        if hasattr(self.controller, "reset"):
            self.controller.reset()
        self.obs, info = self.env.reset(seed=int(self.seed.value.strip() or 0))
        self.history = [dict(step=0, event="start", sites=silicon_sites(self.obs),
                             distance=info["initial_distance"], budget=self.obs["budget"].tolist())]
        self.last, self.done = None, False
        self.draw()

    def _tick(self, change):
        if self._ticking or change["new"] == 0:
            return
        self._ticking = True
        try:
            self.advance()
        finally:
            self._ticking = False

    def advance(self):
        if self.done:
            self.play.playing = False
            return
        values, kind = scores(self.controller, self.obs)
        tic = perf_counter()
        action = int(self.controller(self.obs))
        decide_ms = 1e3 * (perf_counter() - tic)
        before = self.obs
        slot, direction, units = decode_action(action)
        origin = silicon_sites(before)[slot]
        requested = int(before["neighbors"][origin, direction])
        tic = perf_counter()
        self.obs, _, terminated, truncated, info = self.env.step(action)
        sim_ms = 1e3 * (perf_counter() - tic)
        self.done = terminated or truncated
        self.last = dict(action=action, origin=origin, requested=requested, landing=info["actual_site"],
                         units=units, event=info["event"], values=values, kind=kind, before=before,
                         relaxation_fs=info.get("relaxation_fs", 0.), decide_ms=decide_ms, sim_ms=sim_ms)
        self.history.append(dict(step=len(self.history), event=info["event"], sites=silicon_sites(self.obs),
                                 distance=info["distance"], budget=self.obs["budget"].tolist(),
                                 command=f"Si{slot} {origin}→{requested} · {units}u",
                                 relaxation_fs=info.get("relaxation_fs", 0.)))
        if self.done:
            self.play.playing = False
            self.history[-1]["event"] += " · " + ("COMPLETE" if info["success"] else
                                                  "damage" if terminated else "budget exhausted")
        self.draw()

    # -- drawing
    def render(self):
        """Return a matplotlib figure of the current state and the last decision."""
        obs, last, xy = self.obs, self.last, self.xy
        fig, (ax, bars) = plt.subplots(1, 2, figsize=(13, 6), layout="constrained",
                                       gridspec_kw=dict(width_ratios=(1.6, 1)))
        si, target = obs["si_at_site"].astype(bool), obs["target_si"][0].astype(bool)
        ax.add_collection(LineCollection(xy[self.edges], colors="0.85", zorder=0))
        both = self.edges[si[self.edges].all(axis=1)]
        ax.add_collection(LineCollection(xy[both], colors="#247ab4", linewidths=3, zorder=1))
        ax.scatter(*xy[~si].T, s=70, color="0.55", zorder=2, label="C")
        ax.scatter(*xy[si].T, s=150, color="#247ab4", zorder=3, label="Si")
        ax.scatter(*xy[target].T, s=330, facecolor="none", edgecolor="#169462", lw=2, zorder=4, label="Target")
        protected = np.flatnonzero(obs["protected"])
        sensitive = list(self.plan.structure.sensitive)
        if len(protected):
            ax.scatter(*xy[protected].T, marker="s", s=200, facecolor="none", edgecolor="#775090", lw=1.5,
                       zorder=4, label="Protected")
        if sensitive:
            ax.scatter(*xy[sensitive].T, marker="D", s=200, facecolor="none", edgecolor="#bb660c", lw=1.5,
                       zorder=4, label="Sensitive")
        if self.forces.value > 0 and "forces" in obs:
            # The longest arrow is `force slider` Å long; the legend gives the largest force.
            f = np.asarray(obs["forces"])[obs["atom_at_site"]][:, :2]
            peak = np.linalg.norm(f, axis=1).max()
            if peak > 1e-9:
                arrows = f / peak * self.forces.value
                ax.quiver(*xy.T, *arrows.T, angles="xy", scale_units="xy", scale=1, color="#b8323c",
                          width=.005, zorder=5, alpha=.85, label=f"Force (longest = {peak:.2f} eV/Å)")
        if last is not None:
            a, b = xy[last["origin"]], xy[last["requested"]]
            ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", color="#b8323c", lw=2), zorder=6)
            ax.scatter(*b, s=520, facecolor="none", edgecolor="#b8323c", lw=2.5, zorder=6, label="Requested")
            if last["landing"] is not None:
                ax.scatter(*xy[last["landing"]], s=720, facecolor="none", edgecolor="#247ab4", lw=2, ls="--",
                           zorder=6, label="Landing")
        for site, pos in enumerate(xy):
            ax.annotate(str(site), pos, xytext=(5, 5), textcoords="offset points", fontsize=7, color="0.35")
        ax.set(aspect="equal", xlabel="x (Å)", ylabel="y (Å)")
        ax.margins(.12)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8)
        state = self.history[-1]
        status = "done" if self.done else "running"
        event = "" if last is None else f" · {last['event']}"
        ax.set_title(f"{self.picker.value} · seed {self.seed.value} · step {state['step']}{event}\n"
                     f"hops to target {state['distance']} · actions left {state['budget'][0]} · "
                     f"exposure left {state['budget'][1]} · {status}", fontsize=10)

        if last is not None and last["values"] is not None:
            legal = legal_actions(last["before"])
            order = legal[np.argsort(last["values"][legal])[::-1][:self.top]]
            names = []
            for c in order:
                s, d, u = decode_action(int(c))
                o = silicon_sites(last["before"])[s]
                names.append(f"Si{s} {o}→{int(last['before']['neighbors'][o, d])} · {u}u")
            # Scores are often close, so show them as dots on a free axis rather than bars from zero.
            values, rows = last["values"][order], np.arange(len(order))[::-1]
            colors = ["#b8323c" if c == last["action"] else "#5b88a6" for c in order]
            bars.scatter(values, rows, s=90, color=colors, zorder=3)
            for value, row in zip(values, rows):
                bars.annotate(f"{value:.3g}", (value, row), xytext=(8, 0), textcoords="offset points",
                              va="center", fontsize=8, color="0.3")
            bars.set_yticks(rows, names, fontsize=8)
            span = max(values.max() - values.min(), 1e-6)
            bars.set_xlim(values.min() - .1 * span, values.max() + .3 * span)
            bars.set_ylim(-.7, len(order) - .3)
            bars.set(title=f"Top commands · {last['kind']} (red = chosen)", xlabel=last["kind"])
            bars.grid(axis="x", color="0.92")
            bars.spines[["top", "right"]].set_visible(False)
        else:
            bars.axis("off")
            text = ("Press Step or Play." if last is None else
                    "This controller exposes no scores (baseline or exposure learner).")
            bars.text(.5, .5, text, ha="center", va="center", color="0.4")
        return fig

    def draw(self):
        fig, last = self.render(), self.last
        with self.figure:
            self.figure.clear_output(wait=True)
            display(fig)
        plt.close(fig)
        rows = "".join(
            f"<tr><td>{h['step']}</td><td>{h.get('command', '—')}</td><td>{h['event']}</td>"
            f"<td>{list(h['sites'])}</td><td>{h['distance']}</td><td>{h['budget'][0]}</td>"
            f"<td>{h['budget'][1]}</td><td>{h.get('relaxation_fs', '—')}</td></tr>"
            for h in self.history[::-1])
        timing = "" if last is None else (f"<p style='color:#666'>Last step: decision {last['decide_ms']:.0f} ms · "
                                          f"simulator {last['sim_ms']:.0f} ms (JAX MD relaxation "
                                          f"{last['relaxation_fs']} fs)</p>")
        with self.log:
            self.log.clear_output(wait=True)
            display(HTML(timing + "<table><thead><tr><th>Step</th><th>Command</th><th>Event</th><th>Si sites</th>"
                         "<th>Hops</th><th>Actions left</th><th>Exposure left</th><th>MD fs</th></tr></thead>"
                         f"<tbody>{rows}</tbody></table>"))

    def record_gif(self, path, *, fps=2):
        """Run the selected controller from the current seed to the end and save an animated GIF."""
        from PIL import Image
        self.reset()
        frames = []
        while True:
            fig = self.render()
            fig.canvas.draw()
            frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
            plt.close(fig)
            if self.done:
                break
            self.advance()
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
        return path, len(frames)

    def close(self):
        self.play.playing = False
        self.env.close()
