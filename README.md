# AtomFab hackathon: HRM and liquid-network agents

Learned controllers that build a silicon structure in graphene with an electron beam, trained and evaluated in the [AtomFab Gym](https://github.com/glorenz1/atomfab-gym) on the hybrid JAX MD backend. Each notebook follows the official `starter.ipynb`. Every learner trains through `env.reset` / `env.step` inside `train_agent`. The notebooks compare against the starter baselines, replay the episodes offline and write a verified `fabrication.zip` with checkpoints, loading code and pinned dependencies.

## Approaches

| Notebook | Policy |
|---|---|
| `hrm_dt_starter.ipynb` | **HRM Decision Transformer.** A Decision Transformer whose transformer is replaced by a Hierarchical Reasoning Model (low/high modules, 2 cycles = 4 iterations, one-step gradient), adapted from [graph_mixer/hrm.py](https://github.com/neogyk/ParticleVIT-Mixer/blob/main/graph_mixer/hrm.py). It is conditioned on return-to-go and trained offline on exploration data, then online. |
| `hrm_q_starter.ipynb` | **HRM Q-learner.** Double DQN with an HRM backbone over one token per lattice site plus a budget token. Each legal command is scored from its origin and destination site states and its command features (dose, hop gain, outcome rates). |
| `liquid_q_starter.ipynb` | **Liquid Q-learner.** A recurrent DQN (DRQN) with closed-form continuous-time (CfC) liquid neurons; LTC cells are optional. The time step is the exposure of the previous command. |
| `training_length_study.ipynb` | Reproducible study of training budgets (1,536 / 4,096 / 8,192 beam commands) for tabular Q, masked PPO, HRM‑Q and liquid‑Q on a tuning seed. It loads the recorded results in `results/` by default; set `RERUN = True` to retrain. |
| `live_agent_viewer.ipynb` | Loads any `fabrication.zip` and plays the agent in the Gym in real time: lattice, beam commands, MD forces and per-command scores, side by side with a baseline. |

Comparators in every notebook: the untrained graph planner (risk-weighted shortest paths), dose-aware, greedy and random baselines, plus a sparse-reward fit, a learned-exposure agent, the starter's tabular Q learner and masked PPO (sb3-contrib), each trained with the same beam budget.

## Final results

**Target.** The preset bent trimer: Si on sites 2, 3 and 12 of a 3 × 2 graphene cell. Site 6 is protected; sites 4 and 11 are sensitive, with high damage rates.

**Settings.** Random starts two hops from the target, 18 actions and 32 exposure units, `fabrication` rates, shaped reward with the starter's weights.

**Protocol.** Training seed 17. Budgets came from the training-length study on tuning seed 2024. Evaluation used **64 paired episodes on fresh seed 593127**, fixed before the final runs and never used in development or tuning. The episodes cover 21 distinct starts.

| Controller | Exact builds | Accuracy | Trials with damage | Exposure | Actions |
|---|---:|---:|---:|---:|---:|
| **Liquid‑Q** (1,536 commands) | **59/64** | 97.4% | 5/64 | 6.58 | **2.39** |
| **HRM‑Q** (4,096 commands) | **58/64** | 96.9% | 6/64 | 6.47 | 2.45 |
| **HRM‑DT** (1,536 commands) | 39/64 | 79.2% | 17/64 | 9.73 | 7.12 |
| Graph planner (untrained) | 62/64 | 99.0% | 2/64 | 5.86 | 2.66 |
| Dose‑aware | 59/64 | 97.4% | 5/64 | 5.52 | 2.69 |
| Greedy | 53/64 | 93.8% | 7/64 | 6.80 | 6.80 |
| Masked PPO (1,536 / 4,096 commands) | 4/64 | — | 16/64 / 39/64 | — | — |
| Random | 3/64 | 36.5% | 47/64 | 18.44 | 9.56 |

**Findings**
- **Liquid‑Q and HRM‑Q are tied.** Both match dose‑aware on completion and use fewer actions than the planner. Liquid‑Q reaches that with less than half the training budget.
- **The untrained graph planner is still the best controller** on this small target.
- **HRM‑DT falls below greedy.** Return-conditioned imitation of mostly exploratory data does not find the short routes.
- **Masked PPO with the starter settings fails at these budgets.** It scores a joint action index without per-command features.
- **More training is not always better.** The liquid learner gets less efficient beyond 1,536 commands, and HRM‑Q gains little beyond 4,096 (see `results/training_length_findings.md`).

**Main failure.** Most of the learners' damage comes from firing on sensitive sites: 15 of 17 damage events for HRM‑DT, 4 of 6 for HRM‑Q and 2 of 5 for liquid‑Q. On site 11, a 3‑unit dose has a 42% damage probability, against 3.5% on an ordinary site. The planner detours around sensitive sites, while the learners sometimes take the short route through them. A higher damage weight, an expected-damage penalty or more training starts near sensitive sites are the next things to try.

Full write-ups, including the protocol, all comparators and a worked failure episode, are in `submissions/<model>/SUBMISSION.md`. The executed final notebooks are `submissions/*_final_executed.ipynb`.

## Repository layout

```
*_starter.ipynb, training_length_study.ipynb, live_agent_viewer.ipynb   notebooks
hrm_dt.py, hrm_q.py, liquid_q.py, ppo_baseline.py                      agent modules (also written by the notebooks)
live_viewer.py, training_length_worker.py                              viewer and study worker
make_*.py                                                              generators that rebuild the notebooks from starter.ipynb
starter.ipynb                                                          official AtomFab starter (MIT, © Gregory Lorenz)
results/                                                               recorded training-length study
checkpoints/                                                           fabrication.zip from the development runs (used by the viewer)
submissions/<model>/fabrication.zip, SUBMISSION.md                     final submissions on the fresh seed
```

## Running

```bash
git clone https://github.com/glorenz1/atomfab-gym && cd atomfab-gym
python -m pip install -e ".[ppo]" torch ipywidgets matplotlib pandas
# copy or clone this repository's files into atomfab-gym/hackathon/, then
jupyter lab hackathon/hrm_q_starter.ipynb
```

PyTorch is limited to two threads in the notebooks, because more threads oversubscribe the CPU next to JAX. The versions used were Python 3.11, torch 2.16 (CPU), jax 0.8.3, jax-md 0.2.29 and sb3-contrib 2.9.2.

**Verify a submission.** Extract the archive, open `report.html`, then run `python fabrication_policy.py` in the extracted folder:

```bash
mkdir verify && cd verify && unzip ../submissions/liquid_q/fabrication.zip
python fabrication_policy.py   # prints "Verified 320 learned trajectories"
```
