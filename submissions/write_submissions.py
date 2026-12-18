"""Write SUBMISSION.md for each final run from its archived report and put it into fabrication.zip."""
import json
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = {"policy": "Shaped {m} (submitted policy)", "sparse": "Sparse {m}", "exposure": "Learned exposure",
         "q_learner": "Tabular Q learner", "ppo": "Masked PPO", "planner": "Graph planner", "greedy": "Greedy",
         "dose_aware": "Dose-aware", "random": "Random"}
ORDER = ("policy", "sparse", "exposure", "q_learner", "ppo", "planner", "dose_aware", "greedy", "random")

MODELS = {
    "hrm_dt": dict(
        title="HRM Decision Transformer", short="HRM-DT",
        features="The state features include the synthetic outcome rates of every site.", notebook="hrm_dt_starter.ipynb", module="hrm_dt.py",
        steps_note="1,536 beam commands per fit, the starter default. The HRM-DT budget was not tuned.",
        policy=(
            "A Decision Transformer whose transformer is a Hierarchical Reasoning Model (HRM). Each beam command is one "
            "timestep with return-to-go, state and action tokens. The state holds per-site features (Si, target, protected, "
            "hops to target, Si slot, synthetic rates, JAX MD force and speed on the occupant) and the remaining budgets. "
            "The HRM has a fast low-level and a slow high-level causal module (low level every iteration, high level every "
            "2nd, 2 cycles = 4 iterations, one-step gradient). The action is read from the state token, and illegal commands "
            "are masked. Training follows the online Decision Transformer recipe: half the budget collects behaviour episodes "
            "(greedy, dose-aware, noisy greedy, random), and the other half runs the model itself in return-conditioned rounds. "
            "At evaluation the return-to-go is decremented with the reward rebuilt from observations."),
        finding=(
            "The HRM-DT is the weakest of the three submitted learners. It completes fewer builds than greedy, dose-aware and "
            "the planner, and uses about 2.7 times the planner's actions. Two causes are likely. Conditioning on realized "
            "return in a stochastic environment also selects lucky episodes. And a single action index per joint command "
            "forces the model to relearn the site geometry for every layout. The same per-command scoring used by HRM-Q and "
            "liquid-Q fixed this for those learners."),
    ),
    "hrm_q": dict(
        title="HRM Q-learner", short="HRM-Q",
        features="Each command's features include its damage probability.", notebook="hrm_q_starter.ipynb", module="hrm_q.py",
        steps_note="4,096 beam commands per fit. This budget was chosen in a training-length study on the separate tuning seed 2024 (see training_length_study.ipynb). Every comparator in this archive got the same budget.",
        policy=(
            "Double DQN whose backbone is a Hierarchical Reasoning Model (HRM) over one token per lattice site plus a global "
            "budget token, with full attention (low level every iteration, high level every 2nd, 2 cycles = 4 iterations, "
            "one-step gradient). Each legal command is scored from the HRM states of its origin and destination sites, the "
            "global token and command features: dose, hop reduction if the swap succeeds, destination and origin on target, "
            "the four synthetic outcome rates at that site and dose, and remaining exposure. Training uses uniform replay, a "
            "soft-updated target network and ε-greedy exploration from 1.0 to 0.05 over 60% of the budget."),
        finding=(
            "The HRM-Q learner completes about as many builds as dose-aware and more than greedy, and uses fewer actions "
            "than the planner (2.45 vs 2.66). It uses 0.6 more exposure units than the planner and has more damaged trials. "
            "It does not beat the graph planner on completion or dose."),
    ),
    "liquid_q": dict(
        title="Liquid neural network Q-learner", short="Liquid-Q",
        features="Each command's features include its damage probability.", notebook="liquid_q_starter.ipynb", module="liquid_q.py",
        steps_note="1,536 beam commands per fit. This budget was chosen in a training-length study on the separate tuning seed 2024 (see training_length_study.ipynb), where longer training made this learner less efficient. Every comparator in this archive got the same budget.",
        policy=(
            "Recurrent Double DQN with a closed-form continuous-time (CfC) liquid cell, a pure-PyTorch implementation of "
            "Hasani et al. (2022). The liquid state carries memory across the commands of an episode. Simulated time "
            "between decisions is the exposure the previous command used. This is a modelling choice: exposure units have "
            "no physical time conversion. Each legal command is scored from the liquid state, the encoded observation and "
            "the same command features as HRM-Q. Training uses whole episodes (DRQN without burn-in), a soft-updated target "
            "network and ε-greedy exploration from 1.0 to 0.05 over 60% of the budget."),
        finding=(
            "The liquid-Q learner completes about as many builds as dose-aware and more than greedy, with the fewest actions "
            "of any controller except the learned-exposure comparator. It trains in about a third of HRM-Q's budget. It uses "
            "0.7 more exposure units than the planner and has more damaged trials. It does not beat the graph planner on "
            "completion or dose."),
    ),
}

SENSITIVE = (4, 11)


def table(report, short):
    rows = ["| Controller | Exact builds | Mean accuracy | Trials with damage | Mean exposure | Mean actions |",
            "|---|---:|---:|---:|---:|---:|"]
    for name in ORDER:
        runs = report["runs"].get(name)
        if runs is None:
            continue
        valid = [r["metrics"] for r in runs if r["metrics"]["valid"]]
        s = report["summaries"][name]
        label = NAMES[name].format(m=short)
        bold = "**" if name == "policy" else ""
        rows.append(f"| {bold}{label}{bold} | {sum(m['exact_completion'] for m in valid)}/{len(runs)} | "
                    f"{s['accuracy_pct']['mean']:.1f}% | {sum(m['damage_events'] > 0 for m in valid)}/{len(valid)} | "
                    f"{s['exposure']['mean']:.2f} ± {s['exposure']['std']:.2f} | {s['actions']['mean']:.2f} ± {s['actions']['std']:.2f} |")
    return "\n".join(rows)


def failure(report, short, features):
    policy, planner = report["runs"]["policy"], report["runs"]["planner"]
    damage = [(f["requested_site"], f["requested_exposure"]) for r in policy for f in r["frames"][1:] if f["event"] == "damage"]
    on_sensitive = sum(site in SENSITIVE for site, _ in damage)
    planner_on_sensitive = sum(f.get("requested_site") in SENSITIVE for r in planner for f in r["frames"][1:])
    failed = [i for i, r in enumerate(policy) if not r["metrics"]["exact_completion"]]
    rescued = [i for i in failed if planner[i]["metrics"]["exact_completion"]]
    i = next((i for i in failed if any(f["event"] == "damage" and f["requested_site"] in SENSITIVE
                                       for f in policy[i]["frames"][1:])), failed[0])
    steps = ", ".join(f"{f['event']} at site {f['requested_site']} with {f['requested_exposure']} u"
                      for f in policy[i]["frames"][1:])
    plan = ", ".join(f"{f['event']} at site {f['requested_site']} with {f['requested_exposure']} u"
                     for f in planner[i]["frames"][1:])
    return (f"{short} failed {len(failed)} of {len(policy)} episodes. The planner completed {len(rescued)} of those. "
            f"{on_sensitive} of the policy's {len(damage)} damage events were commands aimed at the sensitive sites "
            f"{SENSITIVE}. On sensitive site 11, a 3‑unit dose has a 42% damage probability, against 3.5% on an ordinary "
            f"site, and even 1 unit carries 23%. The planner aimed {planner_on_sensitive} commands at sensitive sites.\n\n"
            f"Example, evaluation episode {i + 1} (start {policy[i]['initial']}, target {list(report['declaration']['structure']['target'])}). "
            f"{short}: {steps}. It ended with {policy[i]['metrics']['termination'].replace('_', ' ')}. The planner on the same start "
            f"and random stream: {plan}. It completed the build. The learner takes the short route through the sensitive "
            f"site and gambles on the exchange; the planner pays a longer, risk-weighted detour.\n\n"
            f"**Why, and what would fix it.** {features} Even so, with damage weight 4 against completion 6 and one "
            "training seed, the learner has not learned to avoid this gamble reliably. Starts that force it may be rare "
            "during training (not measured). Remedies: raise the damage weight; add a hard rule or a Lagrangian penalty "
            "on expected damage; or oversample starts next to sensitive sites.")


def main():
    for key, model in MODELS.items():
        folder = HERE / key
        with zipfile.ZipFile(folder / "fabrication.zip") as z:
            report = json.loads(z.read("report.json"))
            training = json.loads(z.read("training.json"))
            names = z.namelist()
        d = report["declaration"]
        design, settings = d["structure"], d["settings"]
        s = report["summaries"]["policy"]
        text = f"""# {design['name']} · {model['title']}

Submission for the AtomFab hackathon, produced with `{model['notebook']}`. All training, evaluation and replay use the hybrid JAX MD backend.

## Target and starting difficulty

* **Structure.** The bent trimer: three Si on target sites {design['target']} of a {design['nx']} × {design['ny']} graphene cell ({4 * design['nx'] * design['ny']} sites). Site {design['protected'][0]} is protected and must stay carbon. Sites {list(design['sensitive'])} are sensitive and follow the high-damage rate table. The target forms one connected Si group with two Si–Si bonds.
* **Starting difficulty.** Random starts at displacement {settings['displacement']} (two graph hops from the target). Budget {settings['actions']} beam actions and {settings['exposure']} exposure units, `{settings['scenario']}` rates. The evaluation drew **{s['distinct_starts']} distinct starts** across {s['episodes']} episodes.

## Reward

The starter's shaped reward with its default weights: −1 × Δ(hop distance), +0.5 × Δ(occupied targets), +0.2 × Δ(Si–Si target bonds), +6 on completion, −0.08 per exposure unit, −0.02 per action and −4 per damage event. A second fit of the same learner uses the sparse completion reward (+1 on completion) for comparison.

## Policy

{model['policy']}

Source: `{model['module']}` (network and training), `fabrication_policy.py` (reward, decision rule and loading code). Dependencies are pinned in `requirements.txt`.

## Protocol

| Item | Value |
|---|---|
| Training | {model['steps_note']} |
| Training seed | {training['seed']} (one seed; all seeds: {training['training_seeds']}) |
| Evaluation | {s['episodes']} paired episodes, **fresh evaluation seed {report['evaluation_seed']}**. It was fixed before the final run and never used during development (seed 845319) or tuning (seed 2024). |
| Distinct starts | {s['distinct_starts']} |
| Comparators | Sparse-reward fit, learned-exposure agent, tabular Q learner and masked PPO, all trained with the same beam budget, plus the untrained graph planner, dose-aware, greedy and random controllers. Every controller faces the same starts and random streams. |
| Evaluation plan fingerprint | `{report['declaration_sha256'][:16]}…` |

## Results

Exposure and actions are mean ± standard deviation over valid trials. All {s['episodes']} trials were valid for every controller.

{table(report, model['short'])}

**Findings.** {model['finding']} The untrained graph planner is the strongest controller on this target. Masked PPO with the starter's settings fails at this budget.

## Failure and limitations

{failure(report, model['short'], model['features'])}

**Limitations.** One target, one training seed and synthetic exchange rates. Exposure units have no conversion to beam dwell time. The 4‑step, 1 fs JAX MD relaxation checks site assignments and bonds, but graph reachability does not establish experimental stability. Differences of a few builds in 64 episodes are within the 95% intervals, so rank controllers with several training seeds before drawing conclusions.

## Verify

Extract the archive, open `report.html` for the offline replay, then run `python fabrication_policy.py` in the extracted folder with the same environment (atomfab-gym with the `physics` and `ppo` extras, plus PyTorch). It rebuilds every learner from its checkpoint and checks that it reproduces all {len(report['runs']) - 4} × {s['episodes']} recorded learned trajectories.

Archive contents: {', '.join(sorted(names))}.
"""
        (folder / "SUBMISSION.md").write_text(text, encoding="utf8")
        # Replace SUBMISSION.md inside the archive; every other file is copied byte for byte.
        tmp = folder / "fabrication.tmp.zip"
        with zipfile.ZipFile(folder / "fabrication.zip") as src, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as dst:
            for item in src.infolist():
                data = text.encode("utf8") if item.filename == "SUBMISSION.md" else src.read(item.filename)
                dst.writestr(item, data)
        shutil.move(tmp, folder / "fabrication.zip")
        print(key, "· SUBMISSION.md written and packed")


if __name__ == "__main__":
    main()
