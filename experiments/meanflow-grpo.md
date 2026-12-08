# Group-relative policy optimization on one-step VLANeXt + MeanFlow

## Question and design

Can comparing attempts from the same simulator state improve task success over the existing task-relative PPO trainer? The control already uses a critic-free terminal advantage. GRPO changes the group used to establish the baseline and the way the reward difference is scaled.

Each training round covers all ten Long tasks. For each task, there is one nominal scene and one perturbed scene, with four independent policy seeds per scene and initial state. Each training arm gets two rounds of 80 episodes. The first 80 trajectories are shared exactly. In the second round the two policies visit their own states using the same scene list, resets and rollout seeds. Across the two rounds every task has both a camera and a lighting training variant. Nominal training scenes use the LIBERO-Plus installation. Standard evaluation uses the original LIBERO installation.

Each GRPO group contains four trajectories with the same task, variant, and start index. The trainer checks that all four initial observation fingerprints and instructions agree and that the rollout seeds are distinct. It standardizes binary terminal outcomes using the group mean and population standard deviation. A unanimous group receives zero reward advantage. Each executed decision inherits its trajectory advantage. The control uses the existing task-wide leave-one-episode-out baseline and batch RMS scaling. Both arms average the clipped objective over executed chunk decisions, use the same demonstration loss, and constrain KL to the rollout policy. This is an outcome-supervised adaptation of GRPO to robot action chunks. [DeepSeekMath](https://arxiv.org/abs/2402.03300)

The supervised starting checkpoint, one-step sampler, trainable float32 readout correction, exploration scale, seeded demonstration draws and optimizer settings are shared. At deployment the additional exploration noise is off. The two final checkpoints and the supervised baseline run on the same 20 standard episodes and 40 LIBERO-Plus episodes. The Plus cases use one held-out camera variant and one held-out lighting variant per task, with two starts per variant. Both evaluation starts are absent from training. Fixed inference slots, paired random seeds, initial-state fingerprints and terminal goal checks are used throughout evaluation. All 60 conditions and both training batches are saved in the protocol before fitting. The case list is a sample from two of the Plus perturbation families.

## Training results

| Arm and round | Rollout successes | Chunk decisions | Accepted updates | Final KL per chunk |
|---|---:|---:|---:|---:|
| PPO, round 1 | 69/80 | 2,893 | 8 | 0.04144 |
| GRPO, round 1 | 69/80 | 2,893 | 8 | 0.03008 |
| PPO, round 2 | 68/80 | 2,963 | 8 | 0.03416 |
| GRPO, round 2 | 70/80 | 2,957 | 8 | 0.02072 |

Across 40 GRPO groups, 29 were uniformly successful, two uniformly failed, and nine had differing rewards. Mixed groups occurred on three of 20 nominal starts, one of ten camera starts, and five of ten lighting starts. Every GRPO group passed the reset fingerprint and seed checks. The maximum behavior likelihood replay error was zero in round one and 0.0000153 in round two for both arms. The two-success difference in second-round collection was measured before the final optimizer updates and with exploration enabled.

## Standard LIBERO-Long results

On all 500 official initial states, supervised MeanFlow solved 471 episodes, PPO solved 473, and GRPO solved 474. Released VLANeXt solved 470 with five action-head calls per chunk. Both RL policies use one call. Against supervised MeanFlow, the paired differences were +0.4 percentage points for PPO and +0.6 for GRPO. The respective 95% task-bootstrap intervals were [−1.6, +2.2] and [−2.0, +3.2] points. [Paired counts and training overlap](../reference/libero-long-rl.json)

## Reproduction

From the repository root, run the following commands with the installed model and simulator environments.

```bash
bash scripts/run_meanflow_rl.sh paired
bash scripts/run_meanflow_python.sh standard -m scripts.meanflow_grpo_released_baseline
bash scripts/run_meanflow_python.sh plus -m pytest -q tests
```

To evaluate either frozen round-two checkpoint on the full standard suite, run the following from the repository root.

```bash
bash scripts/run_meanflow_python.sh standard -m scripts.eval_meanflow_rl_full standard ppo
bash scripts/run_meanflow_python.sh standard -m scripts.eval_meanflow_rl_full standard grpo
```

The launcher uses a sibling Python environment named `.venv-vlanext`, the sibling simulator checkouts `libero-simulator` and `libero-plus`, and their asset configurations. Point `checkpoints/meanflow-long-2000.pt` at the supervised checkpoint. Training reuses the pilot's balanced demonstration cache when available. On a fresh run it builds the cache from the ten-task LIBERO dataset.
