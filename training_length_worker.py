"""Train one learner at several budgets and evaluate each fit on a fixed tuning panel.

Usage: python training_length_worker.py CONFIG.json LEARNER OUTPUT.jsonl
LEARNER is tabular, hrm, liquid, ppo, or baselines (the untrained controllers, evaluated once).
Appends one JSON line per controller and budget. Written by training_length_study.ipynb.
"""
import json, sys, time
from importlib.metadata import version
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from atomfab_gym import StructureDesign, RunSettings, FabricationEnv
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate
from atomfab_gym.agents.tabular_agent import Agent
from atomfab_gym.agents.reference import baseline
import hrm_q, liquid_q

config = json.loads(Path(sys.argv[1]).read_text())
learner, output = sys.argv[2], Path(sys.argv[3])
torch.set_num_threads(config["torch_threads"])
WEIGHT = config["weights"]


def filled_edges(state):
    filled = state["si_at_site"].astype(bool) & state["target_si"][0].astype(bool)
    return int(filled[state["neighbors"][filled]].sum()) // 2


def shaped(t):
    i, w = t.info, WEIGHT
    return dict(distance=-w["distance"] * i["distance_delta"],
                occupancy=w["occupancy"] * i["occupancy_delta"],
                geometry=w["geometry"] * (filled_edges(t.current) - filled_edges(t.previous)),
                completion=w["completion"] * i["success"],
                exposure=-w["exposure"] * i["step_exposure"],
                action=-w["action"], damage=-w["damage"] * (i["event"] == "damage"))


design = StructureDesign(**config["design"])
settings = RunSettings(**config["settings"])
plan = EvaluationPlan(design, settings, episodes=config["episodes"], backend="hybrid")
versions = {p: version(p) for p in ("atomfab-gym", "jax", "jax-md", "torch", "numpy")}


def record(report, steps, train_s):
    with output.open("a") as out:
        for name, runs in report["runs"].items():
            s = report["summaries"][name]
            out.write(json.dumps(dict(
                learner=learner if name == "policy" else name, steps=steps if name == "policy" else 0,
                train_seed=config["train_seed"], tuning_seed=config["tuning_seed"], episodes=len(runs),
                train_s=round(train_s, 1) if name == "policy" and train_s is not None else None,
                builds=sum(r["metrics"]["exact_completion"] for r in runs),
                damaged=sum(r["metrics"]["damage_events"] > 0 for r in runs if r["metrics"]["valid"]),
                accuracy=s["accuracy_pct"]["mean"], exposure=s["exposure"]["mean"], actions=s["actions"]["mean"],
                distinct_starts=s["distinct_starts"], versions=versions)) + "\n")


if learner == "baselines":
    # The deterministic first baseline is the primary; evaluate() seeds the others per episode.
    first, *rest = config["baselines"]
    learner = first
    record(evaluate(plan, baseline(first, seed=0), seed=config["tuning_seed"], baselines=tuple(rest)), 0, None)
    print("baselines done", flush=True)
    sys.exit()

for steps in config["steps"]:
    with FabricationEnv(design, settings, reward_fn=shaped, backend="hybrid") as env:
        tic = time.time()
        if learner == "hrm":
            agent = hrm_q.HRMQAgent.train(env, steps=steps, seed=config["train_seed"], **config["hrm"])
        elif learner == "liquid":
            agent = liquid_q.LiquidQAgent.train(env, steps=steps, seed=config["train_seed"], **config["liquid"])
        elif learner == "tabular":
            agent = Agent.train(env, steps=steps, seed=config["train_seed"], **config["tabular"])
        elif learner == "ppo":
            from ppo_baseline import PPOAgent
            agent = PPOAgent.train(env, steps=steps, seed=config["train_seed"], **config["ppo"])
        else:
            raise ValueError(f"Unknown learner {learner}")
        train_s = time.time() - tic
    report = evaluate(plan, hrm_q.Controller(agent, lambda o, a: a(o)), seed=config["tuning_seed"])
    record(report, steps, train_s)
    print(learner, steps, "done", flush=True)
