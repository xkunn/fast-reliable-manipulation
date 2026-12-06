# Fast and Reliable Robot Manipulation

Train and evaluate robot manipulation policies in simulation. Compare task success, robustness, and inference latency.

The LIBERO baseline is the released VLANeXt-B-Long policy with a MeanFlow action head. It freezes the vision-language backbone and fine-tunes the action head for 2,000 updates to produce eight actions in one call.

## Results on LIBERO-Long

**One-step MeanFlow reduced median latency per eight-action chunk by 44.4% on an NVIDIA H20**, from 178.2 ms for released VLANeXt-B-Long to 99.1 ms. The two policies completed 470 and 471 of the same 500 LIBERO-Long trials, respectively. On LIBERO-Plus Long perturbations, MeanFlow scored 78.64% and VLANeXt scored 80.43%.

![MeanFlow lowered median and 95th-percentile latency. Task success was 94.2% versus 94.0% on standard Long and 78.6% versus 80.4% on Plus Long.](reference/libero-long-comparison.png)

| Policy | Head calls | LIBERO-Long | LIBERO-Plus Long | H20 latency, median / p95 |
| --- | ---: | ---: | ---: | ---: |
| Released VLANeXt-B-Long | 5 | 470/500 | 2,026/2,519 | 178.2 / 207.1 ms |
| MeanFlow | 1 | 471/500 | 1,981/2,519 | 99.1 / 108.7 ms |

On the same 2,519 LIBERO-Plus Long variants, one-step MeanFlow solved 1,981 (78.64%) and one-step Euler on the released VLANeXt-B-Long checkpoint solved 1,964 (77.97%). MeanFlow solved 17 more variants at one action-head call per chunk (+0.67 percentage points, 95% task-bootstrap interval -1.41 to +2.93).

These are the fork's audited results. Standard Long uses the same 50 initial states for each of ten tasks. Plus Long uses one start per official perturbation variant. The timing runs from raw observation to eight actions at batch size one, with simulator stepping and rendering outside the timer. Each policy had 20 warmup and 100 timed calls. [Paired standard results](reference/libero-long.json) · [Paired perturbation results](reference/libero-plus-long.json) · [Timing report](reference/h20-latency.json)

**Latest experiment.** Warm-starting iMF from the MeanFlow baseline gave 470/500 on LIBERO-Long. The 300-update checkpoint won selection over the 600-update checkpoint. On the 400 starts outside selection, it scored 377/400 against the parent's 378/400. MeanFlow remains the default. [Warm-start recipe](config/libero_long_imf_warm.yaml) · [Paired results and latency](reference/libero-long-imf-warm.json)

## Where work belongs

Use this repo for new experiments. The [VLANeXt fork](https://github.com/xkunn/VLANeXt) records the original MeanFlow implementation. The local tag `baseline-v1` identifies the starting code for this repo.

| Location | What belongs here |
| --- | --- |
| `src/` and `scripts/` | Reusable policy code and entry points for training, evaluation and timing |
| `config/` | Recipes for one model or evaluation, including the checkpoint and inference settings |
| `experiments/` | Comparisons that state a hypothesis and identify the control and candidate settings |
| `reference/` | Small, versioned benchmark reports with success counts and measurement conditions |
| `outputs/<run>/` | Local checkpoints, resolved configs, logs and rollout videos |
| `checkpoints/` and `datasets/` | Local inputs that can link to shared storage |

For a new comparison, save its recipe and code in Git and record the commit with the run. After evaluation, put the compact result in `reference/` and link it here. If a run needs a custom selection or scoring script, keep that script in `scripts/` so the comparison can be reproduced from a checkout.

## Fine-tune MeanFlow and iMF on LIBERO-Long

Run these commands from the repo root. The two-stage recipe uses one CUDA GPU and was run on an NVIDIA H20. Use Python 3.10 on Linux with a CUDA toolkit compatible with the PyTorch wheel and FlashAttention build.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install setuptools wheel packaging ninja
python -m pip install flash-attn==2.8.3 --no-build-isolation
```

Download the three public training inputs. The dataset link gives the TFDS split the directory name expected by both configs.

```bash
hf download DravenALG/VLANeXt VLANeXt_libero_10.pt --revision 360e74cad1b18fae96c9c3658e850f2b0f2600d3 --local-dir checkpoints/VLANeXt-B-Long
hf download Qwen/Qwen3-VL-2B-Instruct --revision 89644892e4d85e24eaac8bacfd4f463576704203 --local-dir checkpoints/Qwen3-VL-2B-Instruct
hf download openvla/modified_libero_rlds --repo-type dataset --revision 6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551 --include 'libero_10_no_noops/**' --local-dir datasets
test -d datasets/libero_10 || ln -s libero_10_no_noops datasets/libero_10
```

Train the two stages in order. Run the first command alone for the original MeanFlow baseline.

```bash
python -m scripts.train --config config/libero_long_mean_flow.yaml && \
python -m scripts.train --config config/libero_long_imf_warm.yaml
```

| Stage | Initialization | Updates | Global batch | Output |
| --- | --- | ---: | ---: | --- |
| MeanFlow | Released VLANeXt-B-Long | 2,000 | 256 | `outputs/libero-long-meanflow/checkpoint_final.pt` |
| Improved MeanFlow (iMF) | MeanFlow output from the preceding stage | 600 | 32 | `outputs/libero-long-imf-warm-600/checkpoint_{300,600}.pt` |

Both stages freeze the backbone and fine-tune the action head with training seed 2026. The reported iMF result used the 300-update snapshot. The 10,000-update recipe below initializes a fresh action head and is a separate experiment.

## Evaluate the baseline

Install the simulator for closed-loop evaluation and timing. On first import, follow LIBERO's prompt to create the local asset configuration.

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
git -C third_party/LIBERO checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
python -m pip install -e ./third_party/LIBERO
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python -c "from libero.libero import get_libero_path; print(get_libero_path('assets'))"
python -m scripts.libero_bench_eval --config config/libero_long_flow_matching_eval.yaml
python -m scripts.libero_bench_eval --config config/libero_long_mean_flow_eval.yaml
python -m scripts.benchmark_latency
```

To use an existing MeanFlow checkpoint, pass `--checkpoint PATH` to the evaluator or `--meanflow-checkpoint PATH` to the timing script. Each evaluation config has its own output directory. Model weights, datasets, simulator assets and generated runs are local inputs and outputs excluded from Git.

## Run a focused experiment

Set `model.mean_flow_objective` to `imf` to train with iMF Algorithm 1. The action head predicts an instantaneous velocity at the zero-length interval. Training uses that prediction as the JVP direction and keeps the sampled noise-minus-action velocity as supervision. Existing configs default to `mf`. Both objectives use the same one-call sampler. [Improved Mean Flows, Section 4.1](https://arxiv.org/html/2512.02012v1#S4.SS1)

The [pilot definition](experiments/mf-imf-pilot.yaml) names the question, the parameter, and its control and candidate values. Here the only change is the training objective. Both arms start with a freshly initialized head and use unit-scale time embeddings, 500 updates, global batch 32 and ten starts per LIBERO-Long task.

```bash
python -m scripts.experiment experiments/mf-imf-pilot.yaml --preview
python -m scripts.experiment experiments/mf-imf-pilot.yaml
```

The runner saves both resolved configs, checkpoints and logs under `outputs/mf-imf-pilot/`. Its `summary.json` reports candidate minus control success, wins unique to each policy, and per-task counts. The original `python -m scripts.ablate_mean_flow` command uses the same definition and output directory.

For a new comparison, copy that four-line YAML to a new filename, state one hypothesis and choose one training parameter from the base recipe. For example, compare `model.mean_flow_diagonal_fraction` values of 0.25 and 0.5 with the objective held fixed. Each filename gets its own output directory. Use a new filename when the training or evaluation code changes, so earlier checkpoints stay associated with the code that produced them. Treat the 100-start pilot as a screen and confirm promising changes on reserved starts before changing the baseline.

For the 10,000-update iMF experiment, train with eight GPUs and evaluate the final checkpoint on all 500 standard LIBERO-Long starts.

```bash
torchrun --standalone --nproc-per-node=8 -m scripts.train --config config/libero_long_imf.yaml
python -m scripts.libero_bench_eval --config config/libero_long_imf_eval.yaml
```

## Extend the baseline

- **RL fine-tuning.** Start a separate trainer from the supervised MeanFlow checkpoint. The action field and sampler are in [mean_flow.py](src/models/modules/mean_flow.py). The existing [rollout loop](src/evaluation/libero_bench/parallel_eval_utils.py) shows how actions are executed and how episode success is recorded. An RL collector will also need transitions and the training signals required by its chosen algorithm.
- **VLA variants.** [VLANeXt.py](src/models/VLANeXt.py) connects backbone features to the action head. Add a separately named training and evaluation config for each variant and record its checkpoint, action horizon, success counts and observation-to-chunk latency. A different backbone needs a compatible checkpoint and head dimensions. The optional Wan adapter imports the upstream `wan` package. To try that architecture, add `src/models/Wan2.2` from the pinned VLANeXt checkout to your `PYTHONPATH`.
- **One-step control.** To test how much the MeanFlow training contributes, copy the released flow-matching evaluation config, set `model.diffusion_steps` to 1, and choose a distinct `eval.output_dir`. This uses the original checkpoint with a single Euler step.

## Provenance and license

The baseline comes from [xkunn/VLANeXt at 870f195](https://github.com/xkunn/VLANeXt/tree/870f1957427d15f30eab138b0aa6e66fca497770), built on [VLANeXt by Wu et al.](https://dravenalg.github.io/projects/VLANeXt/). The imported VLANeXt code carries the non-commercial S-Lab License 1.0. See the [license](LICENSE). The frozen baseline is tagged `baseline-v1`.

The Emu tokenizer configuration and model retain the copyright notices of the Emu team, BAAI and the Hugging Face team. Those files are distributed under the [Apache License 2.0](LICENSES/Apache-2.0.txt).
