# What improves the one-step VLANeXt action expert?

This investigation asks three questions. How much does the learned one-step objective buy over using the released flow expert once? Can more frequent visual feedback improve execution? Can we remove expert computation cheaply enough to matter at the observation-to-action boundary?

The reference policy freezes the Qwen3-VL backbone and fine-tunes the expert of VLANeXt-B-Long on LIBERO-Long. It generates eight seven-dimensional actions per request. In the repository's earlier full benchmark it solved 471/500, compared with the released five-step parent's 470/500. On 2,519 LIBERO-Plus Long perturbations it solved 1,981 cases and the parent solved 2,026. The architectural comparison starts from this exact checkpoint. [Full Long results](../reference/libero-long.json) · [Robustness results](../reference/libero-plus-long.json) · [H20 timing](../reference/h20-latency.json)

The source search on 2026-12-03 covered one-step flow and distillation for VLAs, receding-horizon robot control, action-expert compression, failure detection, online improvement, and LIBERO perturbation evaluation. The tables contain 24 selected papers or projects, with the PyTorch API linked alongside FlashAttention. Selection favors a direct method competitor, an identifiable mechanism in this repo, or a benchmark that changes how we interpret a result.

## Closest prior art

The broad idea of applying MeanFlow to robot actions, including a multimodal VLA expert, has published precedents. A defensible contribution here would be a measured advantage under matched architecture, data, checkpoint and deployment conditions. A faster action head matters only to the extent that it makes the complete policy faster. Published success rates below come from different settings and should not be subtracted from our LIBERO-Long result.

| Paper or project | What it contributes | Connection, implementation decision and discriminating test |
|---|---|---|
| [VLANeXt](https://dravenalg.github.io/projects/VLANeXt/) | Systematic study of VLA design choices, including the size and coupling of the policy module and robustness under perturbation. | Source of our released specialist. Re-run the **same parent** at five and one solver steps on the screen. This tests the effect of solver depth before any expert update. |
| [Mean Flows](https://arxiv.org/abs/2505.13447) | Trains an interval-average velocity through a relation with the instantaneous velocity and a directional derivative. | Implemented in the baseline. Use the JVP objective as the equal-update training control for endpoint distillation. |
| [Mean-Flow based One-Step VLA](https://arxiv.org/abs/2603.01469) | Places a mean-flow action generator in a vision-language-action pipeline and evaluates action-generation speed on real robots. | Closest precedent for the central idea. Our controlled quantity is the cost and accuracy of converting an existing Long specialist. Its reported speedup uses other models and hardware. |
| [Let It Be Simple](https://arxiv.org/abs/2606.05737) | Tests direct one-step decoding of pretrained flow VLAs and biases training times toward the noise endpoint. | Test the direct, zero-update decoder here. The endpoint-biased training variant is a separate experiment. [Authors’ code and training configs](https://github.com/bondtesty/let-it-be-simple) |
| [SnapFlow](https://arxiv.org/abs/2604.05656) | Self-distills the endpoint of two Euler steps and mixes this supervision with ordinary flow matching. | Implement the stopped two-half-step teacher on our interval-conditioned expert. Compare with JVP training from the same parent and with the same update budget. |
| [Improved Mean Flows](https://arxiv.org/abs/2512.02012) | Reformulates the regression around instantaneous velocity and develops explicit guidance conditioning. | Prior repo experiment implemented the boundary-velocity tangent. On the 400 starts outside checkpoint selection it scored 377 vs 378 for MF. Preserve that negative result. [Previous study](../reference/libero-long-imf-warm.json) |
| [One-Step Flow Policy](https://arxiv.org/abs/2603.12480) | Combines self-consistency, a self-guided term and a temporal warm start for action generation. | A previous chunk could initialize generation, but this changes the noise distribution. Match the training and inference initialization before attributing a gain to warm starts. No OFP training in this study. |
| [ManiFlow](https://github.com/allenai/maniflow) | Couples consistency-flow training with a diffusion transformer supporting 2-D and 3-D observations. | A plausible few-step alternative. Camera modality and loss would both change in a full port. Hold the two RGB cameras fixed in any future loss comparison. |
| [DriftingVLA](https://arxiv.org/abs/2608.29749) | Learns a direct generator with a distribution objective operating on each action dimension's time series. | A distinct one-call training baseline. Requires positive and generated sample groups. Evaluate continuous pose errors and gripper decisions separately before comparing closed-loop success. |
| [MP1](https://arxiv.org/abs/2507.10543) | Pairs point-cloud observations with a one-step MeanFlow manipulation policy and adds guidance while retaining one evaluation. | Earlier evidence for one-step robot control. Our RGB checkpoint has no point-cloud input or pretrained guidance interface. A fair guidance test would train both arms with matching conditioning dropout. |
| [OMP](https://proceedings.mlr.press/v306/fang26h.html) | Adds directional velocity supervision and a differential approximation of the JVP to address low-velocity learning and training cost. | A concrete alternative for the raw-loss spikes recorded in our earlier work. Compare derivative error against the exact JVP at matched noisy inputs and peak training memory before committing to a full policy run. |
| [SOAR](https://arxiv.org/abs/2611.30363) | Predicts the frequency structure of the future trajectory, generates clean actions and calibrates them against the predicted structure within one generative pass. | A candidate architecture for precise late-chunk motions. Simply enabling our existing DCT loss would miss its clean-action parameterization and learned structural head. Compare the new head with a parameter-matched clean-action head and evaluate pose and gripper errors separately. |
| [OGPO](https://arxiv.org/abs/2601.20701) | Combines one-step interval velocity, representation spreading and on-policy RL. | Demonstrates prior work on the proposed MeanFlow-plus-RL direction. Isolate supervised representation spreading before paying for online experience. No RL training here. |

## Execution, efficient inference and recovery

| Paper or project | What it contributes | Connection, implementation decision and discriminating test |
|---|---|---|
| [Diffusion Policy](https://arxiv.org/abs/2303.04137) | Predicts a sequence of actions and replans after executing a prefix. | Use the repo's existing execution-horizon setting to consume four of eight predicted actions. Compare with executing all eight. This is also the matched control for overlapping predictions. |
| [ACT](https://tonyzhaozh.github.io/aloha/) | Predicts action chunks and temporally ensembles predictions for the same control tick. | Implement aligned ensembling on six normalized pose channels. The newest chunk controls the binary gripper. Our control interval is four ticks and our commands are relative pose deltas. [Reference implementation](https://github.com/tonyzhaozh/act/blob/main/imitate_episodes.py) |
| [Bidirectional Decoding](https://arxiv.org/abs/2408.17355) | Selects among samples using consistency with past plans and contrast between strong and weak policies. | Candidate selection could preserve distinct trajectories that pose averaging blends. Full BID requires a suitable weak policy and additional samples. A later test should match the candidate count and policy-call budget. |
| [Real-Time Chunking](https://www.pi.website/research/real_time_chunking) | Conditions an asynchronously generated chunk on the actions already committed during inference delay. | The current simulator pauses for inference. Measure at fixed injected observation-to-actuation delays before claiming improved real-time control. Synchronous ACT trials here measure a different effect. |
| [ShortGPT](https://aclanthology.org/2025.findings-acl.1035/) | Ranks blocks by the cosine similarity of their input and output residual streams. | Adapt block influence to the action expert. Calibrate on start 0 across ten tasks and bypass four low-influence blocks. Check the effect on actions, raw-observation latency and closed-loop success. |
| [EfficientVLA](https://arxiv.org/abs/2506.10100) | Combines language-layer pruning, task-aware token selection and diffusion feature caching. | Our pruning trial transfers the redundancy idea to the **expert**. Each surviving block still receives its original VLM layer. Our one-step sampler has no adjacent denoising steps to cache. |
| [FlashAttention](https://arxiv.org/abs/2205.14135) and [PyTorch MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html) | Fused attention avoids materializing the full attention matrix. PyTorch can use optimized SDPA when callers do not request attention weights. | The absolute-position action blocks discard those weights. Test opting out in those blocks alone. Backend selection is left to PyTorch. Measure end-to-end latency and action drift under BF16. |
| [SAFE](https://vla-safe.github.io/) | Learns an episode failure score from features inside a VLA. | A signal could trigger recovery. The archived failure cases were deliberately selected. A faithful test needs representative feature trajectories, held-out tasks, false alarms and time gained before failure. Detection alone does not establish recovery. |
| [πRL](https://arxiv.org/abs/2510.25889) | Adapts online policy-gradient training to flow VLAs through stochastic action generation and tractable training signals. | Our evaluator records terminal outcomes. It does not yet collect the policy transitions and likelihoods this trainer needs. The meaningful control would use the same starting checkpoint and target suites. |
| [π*₀.₆ / RECAP](https://www.pi.website/blog/pistar06) | Learns from demonstrations, robot experience and corrections, and measures task throughput as well as success. | Borrow the distinction between policy latency and completed physical jobs per hour. This simulator study measures the former and closed-loop success. A recovery trial needs a definition of intervention and a deployment clock. |
| [LIBERO-Plus](https://sylvestf.github.io/LIBERO-plus/) | Isolates seven perturbation families, including layout, camera viewpoint and instruction changes. | Existing baseline evidence is available by perturbation family. Use it as the next robustness test for an improvement that survives standard Long. New trials below use standard Long. |

## How much does one-step decoding need training?

The released VLANeXt-B-Long checkpoint solved **20/20** at one Euler step and **19/20** at five. The single-step setting recovered task 1 at start 32 and lost no paired episodes. The 2,000-update MeanFlow policy solved **18/20** and missed tasks 0 and 2 at start 32. All three policies executed eight actions per request. This result is consistent with the authors’ finding that direct one-step decoding can work on an existing flow VLA. The sample is small and close to ceiling. The earlier 500-start benchmark includes the five-step parent and trained MeanFlow. A full-suite score for the one-step parent is still unknown. [Let It Be Simple](https://arxiv.org/abs/2606.05737)

On 40 additional paired episodes, the direct one-step parent solved **37/40** and trained MeanFlow solved **38/40**. The parent alone solved the stove-and-moka-pot task at start 4. MeanFlow alone solved the soup-and-sauce basket task at start 41 and the microwave task at start 4. The discovery advantage for direct decoding did not repeat. Direct decoding deserves a place in future comparisons because it was competitive here and requires zero training updates. [Episode-level results, paired differences and timing](../reference/libero-long-literature-screen.json)

### Matched training pilot

The SnapFlow-inspired shortcut solved 20/20, compared with 19/20 for MeanFlow trained from the same released checkpoint for 128 updates. On the only discordant episode, the shortcut successfully put the yellow-and-white mug in the microwave and closed it (task 9, start 32). The unmodified one-step parent also solved all 20. The logged training stage took 36 seconds for the shortcut and 56 seconds for MeanFlow on the H20. These single-run timings exclude model loading, checkpoint writing and evaluation. Both trained policies use one expert call per action chunk. The pilot gives us an implementation and a matched control, while evidence for improved closed-loop reliability remains limited to one paired win. [SnapFlow](https://arxiv.org/abs/2604.05656)

## Which execution changes helped on the same starts?

These runs used the trained one-step MeanFlow checkpoint on LIBERO-Long starts 7 and 32 for all ten tasks. A paired win means the candidate solved a task/start its control failed. Requests count chunks requested by individual environments across the 20 episodes. The rollout batches multiple environments into a single model call.

| Execution setting | Solved | Paired wins / losses | Per-environment chunk requests, summed |
|---|---:|---:|---:|
| Execute all eight actions (control) | 18/20 | — | 718 |
| Replan after four | 19/20 | 2 / 1 vs. control | 1,339 |
| Replan after four and ensemble overlapping pose commands | 19/20 | 1 / 1 vs. replanning alone | 1,330 |
| Enable optimized attention in the expert | 18/20 | 1 / 1 vs. control | 670 |
| Bypass four expert blocks | 19/20 | 2 / 1 vs. control | 650 |

Four-tick replanning recovered tasks 0 and 2 and lost task 3, all at start 32. It used 86% more chunk requests over the screen. Adding temporal ensembling recovered task 3 at start 32 and lost task 2 at start 7. Neither change earned a switch from eight-tick execution on this evidence.

The four-block bypass solved 36/40 on the additional starts, compared with 38/40 for the original expert. It gained two paired episodes and lost four, including three losses at start 41. The direction of the discovery result reversed. The full expert remains the default.

## Inference timing on the H20

| Frozen MeanFlow inference path | Raw observation to chunk, p50 / p95 | Pose RMS difference from matched baseline | Gripper sign changes |
|---|---:|---:|---:|
| Original 29-block expert | 113.78 / 239.83 ms | reference | reference |
| SDPA eligible, all blocks | 114.87 / 235.61 ms | 0.00124 | 0/800 |
| Bypass blocks 10, 14, 25 and 27 (zero-based) | 111.28 / 241.25 ms | 0.06426 | 0/800 |

The bypass removed four expert blocks and saved 2.50 ms at the median. Its p95 increased by 1.42 ms. For scale, varying the seed alone gave a within-observation pose RMS deviation from the seed mean of 0.03075; across the ten scene means the corresponding RMS was 0.08814. These are descriptive, differently defined quantities, all in normalized pose coordinates. The timing uses this run's interleaved control. The archived 99.1 ms baseline was measured in a different session. No H20 hardware counters were collected to identify which fused attention kernel was selected.

## Experimental design

- **Closed-loop screen.** All ten Long tasks, official starts 7 and 32, one environment per task in each ten-environment batch. Ten settling ticks, a 520-action limit, checkpoint-native normalization, two cameras, a 0.9 center crop and a fixed policy seed of 42 plus the start index. Every pair compares the same task and start. Different replanning schedules and early terminations can change which Gaussian draws reach each environment. Starts 7 and 32 were also part of the earlier iMF screening set.
- **Expert timing.** Rank blocks on settled observations at start 0. Time on different settled observations at start 19, batch one, all ten tasks, 20 warmups and 100 timed calls per arm. Rotate arm order and reuse the same noise seed for matched observations. Measure synchronized raw-observation-to-chunk latency. Action drift uses normalized pose coordinates and binary gripper signs. Initial-pose calibration may miss blocks important during contact.
- **Pruning confirmation.** After the 19/20 vs 18/20 pruning screen, fix the four selected block indices and compare only pruning and the original expert on starts 4, 16, 28 and 41. These 40 task/start pairs are separate from calibration, timing and the paired discovery screen. They come from the same ten Long tasks.
- **One-step confirmation.** After observing the 20/20 direct-decoding result, we added the released one-step parent to the same four reserved starts. This tests its paired difference against trained MeanFlow on 40 additional episodes. The five-step parent was evaluated on the discovery screen only in this study.
- **Training pilot.** Both 128-update arms initialize from the released five-step Long expert. Both use batch eight, eight warmup steps, learning rate 2e-6, a frozen backbone, seed 2026, diagonal probability 0.5 and the existing per-example robust weight. The shortcut adaptation retains the repo's interval embedding, robust weighting and image augmentation. Its off-diagonal examples always supervise the full interval using an instantaneous teacher at times 1 and 0.5. This is a local adaptation of the endpoint construction. It does not reproduce the paper's training budget. The established 2,000-update MF policy is a reference with a different budget.
- **Decision.** Treat a screen as exploratory. A one-episode swing is five percentage points. Report wins and losses on the same starts. An isolated action-distance or latency gain cannot establish a success-rate gain. Keep experimental switches opt-in; use additional independent starts for promising outcomes before adopting a policy.

## Implementation map

| Change | Code and behavior |
|---|---|
| Four-tick replanning and ACT-style pose ensemble | [Rollout loop](../src/evaluation/libero_bench/parallel_eval_utils.py) and [pose ensembling](../src/evaluation/libero_bench/chunk_ensemble.py). A separate object for each episode tracks only the remaining suffixes. It aligns predictions by future tick before averaging. The original default consumes each unmodified chunk. |
| Expert inference | [Action expert](../src/models/modules/policies.py), [evaluation loader](../src/evaluation/libero_bench/VLANeXt_utils.py) and [calibration/timing script](../scripts/screen_expert_blocks.py). The skip mask bypasses residual blocks at their original indices. The SDPA option suppresses unused attention weights only in the target absolute-position expert. |
| Endpoint self-distillation | [Training objective](../src/models/modules/mean_flow.py), [model entry point](../src/models/VLANeXt.py) and [matched pilot recipes](../scripts/prepare_shortcut_pilot.py). With frozen conditioning, the two boundary evaluations provide a stopped teacher. The student sees the local interval for FM examples or the full generation interval for shortcut examples. Both arms retain one-call inference. [SnapFlow algorithm](https://arxiv.org/html/2604.05656v1#A2) |
| Validation | [Mechanism tests](../tests/test_literature_screen.py) cover a stopped teacher gradient, pose alignment and gripper semantics, layer-to-feature pairing, and agreement between attention paths in FP32. [Screen runner](../scripts/screen_chunk_policy.py) preserves official episode identities. [Analysis](../scripts/summarize_research_screen.py) records all discordant task/start pairs. |

## Reproduce from the repository root

Use the repository's LIBERO simulation environment and place the two checkpoint links as described in the README. This workspace uses the Python interpreter at `../.venv-vlanext/bin/python`. The simulator checkout is at `third_party/LIBERO`. Run the following with that environment activated. Choose a fresh output directory to retain the original traces.

```bash
set -e
export PYTHONPATH="third_party/LIBERO"
export LIBERO_CONFIG_PATH=".libero-config" HF_HUB_OFFLINE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2
out=$(mktemp -d outputs/research-repeat-XXXXXX)
for arm in baseline recede ensemble; do
  python -m scripts.screen_chunk_policy "experiments/chunk-$arm.yaml" --output "$out/$arm.json"
done
python -m scripts.screen_expert_blocks --output "$out/architecture.json"
for arm in sdpa prune parent5 parent1; do
  python -m scripts.screen_chunk_policy "experiments/chunk-$arm.yaml" --output "$out/$arm.json"
done
python -m scripts.prepare_shortcut_pilot --directory "$out"
for arm in mf endpoint_shortcut; do
  python -m scripts.train --config "$out/$arm/train.yaml"
  python -m scripts.screen_chunk_policy "$out/$arm/eval.yaml" --output "$out/$arm.json"
done
for arm in baseline prune parent1; do
  python -m scripts.screen_chunk_policy "experiments/chunk-$arm.yaml" --starts 4 16 28 41 --output "$out/${arm}_holdout.json"
done
python -m scripts.summarize_research_screen "$out" --output "$out/results.json"
python -m unittest discover -s tests -v
```

The pruning recipe uses the indices selected by the reported calibration. The timing script independently recomputes the ranking. Compare its `skip_blocks` field before interpreting a rerun with a different checkpoint. The source revision before this investigation was `4b17ce1435780ad459e774b64529a38257935606`.
