# Bent trimer · HRM Q-learner

Submission for the AtomFab hackathon, produced with `hrm_q_starter.ipynb`. All training, evaluation and replay use the hybrid JAX MD backend.

## Target and starting difficulty

* **Structure.** The bent trimer: three Si on target sites [2, 3, 12] of a 3 × 2 graphene cell (24 sites). Site 6 is protected and must stay carbon. Sites [4, 11] are sensitive and follow the high-damage rate table. The target forms one connected Si group with two Si–Si bonds.
* **Starting difficulty.** Random starts at displacement 2 (two graph hops from the target). Budget 18 beam actions and 32 exposure units, `fabrication` rates. The evaluation drew **21 distinct starts** across 64 episodes.

## Reward

The starter's shaped reward with its default weights: −1 × Δ(hop distance), +0.5 × Δ(occupied targets), +0.2 × Δ(Si–Si target bonds), +6 on completion, −0.08 per exposure unit, −0.02 per action and −4 per damage event. A second fit of the same learner uses the sparse completion reward (+1 on completion) for comparison.

## Policy

Double DQN whose backbone is a Hierarchical Reasoning Model (HRM) over one token per lattice site plus a global budget token, with full attention (low level every iteration, high level every 2nd, 2 cycles = 4 iterations, one-step gradient). Each legal command is scored from the HRM states of its origin and destination sites, the global token and command features: dose, hop reduction if the swap succeeds, destination and origin on target, the four synthetic outcome rates at that site and dose, and remaining exposure. Training uses uniform replay, a soft-updated target network and ε-greedy exploration from 1.0 to 0.05 over 60% of the budget.

Source: `hrm_q.py` (network and training), `fabrication_policy.py` (reward, decision rule and loading code). Dependencies are pinned in `requirements.txt`.

## Protocol

| Item | Value |
|---|---|
| Training | 4,096 beam commands per fit. This budget was chosen in a training-length study on the separate tuning seed 2024 (see training_length_study.ipynb). Every comparator in this archive got the same budget. |
| Training seed | 17 (one seed; all seeds: [17]) |
| Evaluation | 64 paired episodes, **fresh evaluation seed 593127**. It was fixed before the final run and never used during development (seed 845319) or tuning (seed 2024). |
| Distinct starts | 21 |
| Comparators | Sparse-reward fit, learned-exposure agent, tabular Q learner and masked PPO, all trained with the same beam budget, plus the untrained graph planner, dose-aware, greedy and random controllers. Every controller faces the same starts and random streams. |
| Evaluation plan fingerprint | `b1bc7757ad5a77f2…` |

## Results

Exposure and actions are mean ± standard deviation over valid trials. All 64 trials were valid for every controller.

| Controller | Exact builds | Mean accuracy | Trials with damage | Mean exposure | Mean actions |
|---|---:|---:|---:|---:|---:|
| **Shaped HRM-Q (submitted policy)** | 58/64 | 96.9% | 6/64 | 6.47 ± 2.39 | 2.45 ± 1.55 |
| Sparse HRM-Q | 59/64 | 97.4% | 4/64 | 7.69 ± 5.16 | 3.17 ± 2.47 |
| Learned exposure | 59/64 | 97.4% | 5/64 | 6.33 ± 1.95 | 2.14 ± 0.66 |
| Tabular Q learner | 56/64 | 94.3% | 6/64 | 7.41 ± 5.49 | 4.02 ± 4.08 |
| Masked PPO | 4/64 | 55.2% | 39/64 | 10.14 ± 7.34 | 9.56 ± 6.59 |
| Graph planner | 62/64 | 99.0% | 2/64 | 5.86 ± 2.14 | 2.66 ± 1.12 |
| Dose-aware | 59/64 | 97.4% | 5/64 | 5.52 ± 2.72 | 2.69 ± 1.33 |
| Greedy | 53/64 | 93.8% | 7/64 | 6.80 ± 5.30 | 6.80 ± 5.30 |
| Random | 3/64 | 36.5% | 47/64 | 18.44 ± 10.52 | 9.56 ± 5.76 |

**Findings.** The HRM-Q learner completes about as many builds as dose-aware and more than greedy, and uses fewer actions than the planner (2.45 vs 2.66). It uses 0.6 more exposure units than the planner and has more damaged trials. It does not beat the graph planner on completion or dose. The untrained graph planner is the strongest controller on this target. Masked PPO with the starter's settings fails at this budget.

## Failure and limitations

HRM-Q failed 6 of 64 episodes. The planner completed 4 of those. 4 of the policy's 6 damage events were commands aimed at the sensitive sites (4, 11). On sensitive site 11, a 3‑unit dose has a 42% damage probability, against 3.5% on an ordinary site, and even 1 unit carries 23%. The planner aimed 0 commands at sensitive sites.

Example, evaluation episode 17 (start [2, 3, 10], target [2, 3, 12]). HRM-Q: damage at site 11 with 3 u. It ended with synthetic damage. The planner on the same start and random stream: exchange at site 9 with 2 u, exchange at site 12 with 2 u, exchange at site 3 with 2 u, exchange at site 2 with 2 u. It completed the build. The learner takes the short route through the sensitive site and gambles on the exchange; the planner pays a longer, risk-weighted detour.

**Why, and what would fix it.** Each command's features include its damage probability. Even so, with damage weight 4 against completion 6 and one training seed, the learner has not learned to avoid this gamble reliably. Starts that force it may be rare during training (not measured). Remedies: raise the damage weight; add a hard rule or a Lagrangian penalty on expected damage; or oversample starts next to sensitive sites.

**Limitations.** One target, one training seed and synthetic exchange rates. Exposure units have no conversion to beam dwell time. The 4‑step, 1 fs JAX MD relaxation checks site assignments and bonds, but graph reachability does not establish experimental stability. Differences of a few builds in 64 episodes are within the 95% intervals, so rank controllers with several training seeds before drawing conclusions.

## Verify

Extract the archive, open `report.html` for the offline replay, then run `python fabrication_policy.py` in the extracted folder with the same environment (atomfab-gym with the `physics` and `ppo` extras, plus PyTorch). It rebuilds every learner from its checkpoint and checks that it reproduces all 5 × 64 recorded learned trajectories.

Archive contents: SUBMISSION.md, evaluation-plan.json, exposure-agent.json, fabrication_policy.py, hrm-q-shaped.pt, hrm-q-sparse.pt, hrm_q.py, ppo-agent.zip, ppo_baseline.py, q-agent.json, report.html, report.json, requirements.txt, target.json, training.json.
