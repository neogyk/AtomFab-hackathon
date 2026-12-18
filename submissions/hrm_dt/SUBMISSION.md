# Bent trimer · HRM Decision Transformer

Submission for the AtomFab hackathon, produced with `hrm_dt_starter.ipynb`. All training, evaluation and replay use the hybrid JAX MD backend.

## Target and starting difficulty

* **Structure.** The bent trimer: three Si on target sites [2, 3, 12] of a 3 × 2 graphene cell (24 sites). Site 6 is protected and must stay carbon. Sites [4, 11] are sensitive and follow the high-damage rate table. The target forms one connected Si group with two Si–Si bonds.
* **Starting difficulty.** Random starts at displacement 2 (two graph hops from the target). Budget 18 beam actions and 32 exposure units, `fabrication` rates. The evaluation drew **21 distinct starts** across 64 episodes.

## Reward

The starter's shaped reward with its default weights: −1 × Δ(hop distance), +0.5 × Δ(occupied targets), +0.2 × Δ(Si–Si target bonds), +6 on completion, −0.08 per exposure unit, −0.02 per action and −4 per damage event. A second fit of the same learner uses the sparse completion reward (+1 on completion) for comparison.

## Policy

A Decision Transformer whose transformer is a Hierarchical Reasoning Model (HRM). Each beam command is one timestep with return-to-go, state and action tokens. The state holds per-site features (Si, target, protected, hops to target, Si slot, synthetic rates, JAX MD force and speed on the occupant) and the remaining budgets. The HRM has a fast low-level and a slow high-level causal module (low level every iteration, high level every 2nd, 2 cycles = 4 iterations, one-step gradient). The action is read from the state token, and illegal commands are masked. Training follows the online Decision Transformer recipe: half the budget collects behaviour episodes (greedy, dose-aware, noisy greedy, random), and the other half runs the model itself in return-conditioned rounds. At evaluation the return-to-go is decremented with the reward rebuilt from observations.

Source: `hrm_dt.py` (network and training), `fabrication_policy.py` (reward, decision rule and loading code). Dependencies are pinned in `requirements.txt`.

## Protocol

| Item | Value |
|---|---|
| Training | 1,536 beam commands per fit, the starter default. The HRM-DT budget was not tuned. |
| Training seed | 17 (one seed; all seeds: [17]) |
| Evaluation | 64 paired episodes, **fresh evaluation seed 593127**. It was fixed before the final run and never used during development (seed 845319) or tuning (seed 2024). |
| Distinct starts | 21 |
| Comparators | Sparse-reward fit, learned-exposure agent, tabular Q learner and masked PPO, all trained with the same beam budget, plus the untrained graph planner, dose-aware, greedy and random controllers. Every controller faces the same starts and random streams. |
| Evaluation plan fingerprint | `b1bc7757ad5a77f2…` |

## Results

Exposure and actions are mean ± standard deviation over valid trials. All 64 trials were valid for every controller.

| Controller | Exact builds | Mean accuracy | Trials with damage | Mean exposure | Mean actions |
|---|---:|---:|---:|---:|---:|
| **Shaped HRM-DT (submitted policy)** | 39/64 | 79.2% | 17/64 | 9.73 ± 8.43 | 7.12 ± 5.99 |
| Sparse HRM-DT | 40/64 | 82.8% | 15/64 | 9.31 ± 7.73 | 7.42 ± 6.24 |
| Learned exposure | 60/64 | 97.9% | 4/64 | 6.17 ± 1.78 | 2.14 ± 0.56 |
| Tabular Q learner | 38/64 | 76.6% | 12/64 | 11.70 ± 9.37 | 7.30 ± 6.16 |
| Masked PPO | 4/64 | 25.5% | 16/64 | 25.86 ± 9.47 | 13.48 ± 4.91 |
| Graph planner | 62/64 | 99.0% | 2/64 | 5.86 ± 2.14 | 2.66 ± 1.12 |
| Dose-aware | 59/64 | 97.4% | 5/64 | 5.52 ± 2.72 | 2.69 ± 1.33 |
| Greedy | 53/64 | 93.8% | 7/64 | 6.80 ± 5.30 | 6.80 ± 5.30 |
| Random | 3/64 | 36.5% | 47/64 | 18.44 ± 10.52 | 9.56 ± 5.76 |

**Findings.** The HRM-DT is the weakest of the three submitted learners. It completes fewer builds than greedy, dose-aware and the planner, and uses about 2.7 times the planner's actions. Two causes are likely. Conditioning on realized return in a stochastic environment also selects lucky episodes. And a single action index per joint command forces the model to relearn the site geometry for every layout. The same per-command scoring used by HRM-Q and liquid-Q fixed this for those learners. The untrained graph planner is the strongest controller on this target. Masked PPO with the starter's settings fails at this budget.

## Failure and limitations

HRM-DT failed 25 of 64 episodes. The planner completed 23 of those. 15 of the policy's 17 damage events were commands aimed at the sensitive sites (4, 11). On sensitive site 11, a 3‑unit dose has a 42% damage probability, against 3.5% on an ordinary site, and even 1 unit carries 23%. The planner aimed 0 commands at sensitive sites.

Example, evaluation episode 8 (start [3, 12, 18], target [2, 3, 12]). HRM-DT: miss at site 1 with 1 u, exchange at site 13 with 3 u, exchange at site 2 with 2 u, exchange at site 3 with 1 u, unintended at site 19 with 1 u, exchange at site 18 with 1 u, exchange at site 19 with 2 u, unintended at site 4 with 1 u, miss at site 19 with 1 u, exchange at site 19 with 2 u, exchange at site 12 with 1 u, exchange at site 2 with 1 u, unintended at site 4 with 1 u, damage at site 11 with 1 u. It ended with synthetic damage. The planner on the same start and random stream: miss at site 1 with 2 u, unintended at site 1 with 2 u, exchange at site 10 with 2 u, exchange at site 9 with 2 u, exchange at site 2 with 2 u. It completed the build. The learner takes the short route through the sensitive site and gambles on the exchange; the planner pays a longer, risk-weighted detour.

**Why, and what would fix it.** The state features include the synthetic outcome rates of every site. Even so, with damage weight 4 against completion 6 and one training seed, the learner has not learned to avoid this gamble reliably. Starts that force it may be rare during training (not measured). Remedies: raise the damage weight; add a hard rule or a Lagrangian penalty on expected damage; or oversample starts next to sensitive sites.

**Limitations.** One target, one training seed and synthetic exchange rates. Exposure units have no conversion to beam dwell time. The 4‑step, 1 fs JAX MD relaxation checks site assignments and bonds, but graph reachability does not establish experimental stability. Differences of a few builds in 64 episodes are within the 95% intervals, so rank controllers with several training seeds before drawing conclusions.

## Verify

Extract the archive, open `report.html` for the offline replay, then run `python fabrication_policy.py` in the extracted folder with the same environment (atomfab-gym with the `physics` and `ppo` extras, plus PyTorch). It rebuilds every learner from its checkpoint and checks that it reproduces all 5 × 64 recorded learned trajectories.

Archive contents: SUBMISSION.md, evaluation-plan.json, exposure-agent.json, fabrication_policy.py, hrm-dt-shaped.pt, hrm-dt-sparse.pt, hrm_dt.py, ppo-agent.zip, ppo_baseline.py, q-agent.json, report.html, report.json, requirements.txt, target.json, training.json.
