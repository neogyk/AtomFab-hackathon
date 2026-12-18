Recorded on 2026‑12‑17 with worker processes in parallel on an 8‑core laptop, two PyTorch threads each. Training times include contention with other jobs on the machine. The untrained baselines were evaluated in a separate run. Greedy and dose‑aware reproduced the earlier numbers exactly.

| Controller | Beam commands | Exact builds | Trials with damage | Mean exposure | Mean actions | Training time |
|---|---:|---:|---:|---:|---:|---:|
| **Graph planner** | — | **32/32** | **0** | 6.53 | 2.97 | — |
| Dose‑aware | — | 31/32 | 1 | 6.22 | 3.03 | — |
| Greedy | — | 27/32 | 2 | 7.72 | 7.72 | — |
| Random | — | 0/32 | 22 | 21.75 | 10.72 | — |
| Tabular Q | 1,536 | 21/32 | 4 | 11.47 | 7.84 | 51 s |
| Tabular Q | 4,096 | 30/32 | 1 | 7.72 | 4.03 | 102 s |
| Tabular Q | 8,192 | 30/32 | 1 | 7.84 | 3.97 | 209 s |
| Masked PPO | 1,536 | 13/32 | 8 | 16.84 | 8.41 | 46 s |
| Masked PPO | 4,096 | 0/32 | 22 | 12.09 | 11.19 | 69 s |
| Masked PPO | 8,192 | 10/32 | 17 | 17.25 | 7.03 | 293 s |
| HRM‑Q | 1,536 | 31/32 | 1 | 8.03 | 3.22 | 400 s |
| HRM‑Q | 4,096 | **32/32** | **0** | 7.44 | 2.72 | 993 s |
| HRM‑Q | 8,192 | 31/32 | 1 | 7.38 | 3.28 | 1,967 s |
| Liquid‑Q (CfC) | 1,536 | **32/32** | **0** | 7.38 | **2.62** | 274 s |
| Liquid‑Q (CfC) | 4,096 | 31/32 | 0 | 8.22 | 4.00 | 723 s |
| Liquid‑Q (CfC) | 8,192 | 30/32 | 0 | 9.41 | 4.84 | 1,437 s |

**Findings**

1. **The graph planner is the bar to beat.** It completes 32/32 with no damage and 6.5 exposure units, and needs no training. The best learners, HRM‑Q at 4,096 commands and liquid‑Q at 1,536, match its completion and use slightly fewer actions (2.6–2.7 vs 3.0). They spend about 0.9 more exposure units. On this small target the learners have not beaten the planner on dose.
2. **Masked PPO with the starter's settings fails at these budgets.** It reaches at most 13/32. At 4,096 commands it collapsed to a policy that damaged 22 of 32 trials. It sees a single joint-action index with no per-command features. The HRM‑Q and liquid‑Q learners score each command from its own features, which is the main reason they learn from the same budget. PPO hyperparameters were not tuned.
3. **The tabular Q learner benefits most from longer training.** It goes from 21/32 to 30/32 builds between 1,536 and 4,096 commands, then plateaus. The most likely reason is that it has seen more layouts and falls back on its first legal command less often (not measured here).
4. **Both deep Q learners are already near the ceiling at 1,536 commands.** HRM‑Q reaches 32/32 with no damage at 4,096 commands. More training does not improve completion further.
5. **The liquid learner gets less efficient with longer training.** Completion stays at 30–32/32 and damage at zero, but mean actions rise from 2.6 to 4.8 and exposure from 7.4 to 9.4. A plausible cause is the constant learning rate and soft target updates, which let Q values drift after exploration ends at 60% of the budget. Learning-rate decay, early stopping on a validation panel, or a shorter exploration phase are the next things to test.

**Limitations.** One training seed per budget and one target (the bent trimer). The tuning panel has 32 episodes, so 31/32 and 32/32 are not statistically different. Confirm any choice on the starter's untouched evaluation seed 845319 or another fresh seed. A larger target, with more silicon and longer routes, is where learned policies could separate from the planner.
