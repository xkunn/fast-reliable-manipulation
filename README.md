# VLA Policy Lab

A research repo for comparing robot action policies on LIBERO. The baseline is the released VLANeXt-B-Long policy with a MeanFlow action head. It freezes the vision-language backbone and fine-tunes the action head for 2,000 updates to produce eight actions in one call.

## Reference results

| Policy | Head calls | LIBERO-Long | LIBERO-Plus Long | H20 latency, median / p95 |
| --- | ---: | ---: | ---: | ---: |
| Released VLANeXt-B-Long | 5 | 470/500 | 2,026/2,519 | 178.2 / 207.1 ms |
| MeanFlow | 1 | 471/500 | 1,981/2,519 | 99.1 / 108.7 ms |

These are the fork's audited results. Standard Long uses the same 50 initial states for each of ten tasks. Plus Long uses one start per official perturbation variant. The timing runs from raw observation to eight actions at batch size one, with simulator stepping and rendering outside the timer. Each policy had 20 warmup and 100 timed calls. [Paired standard results](reference/libero-long.json) · [Paired perturbation results](reference/libero-plus-long.json) · [Timing report](reference/h20-latency.json)

## Run the baseline

Use Python 3.10 on Linux with a CUDA GPU. The measured environment used PyTorch 2.8, CUDA 12.8 and FlashAttention 2.8.3. From the repo root in a Python environment, install the baseline dependencies and LIBERO.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.8.3 --no-build-isolation
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
git -C third_party/LIBERO checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
python -m pip install -e ./third_party/LIBERO
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python -c "from libero.libero import get_libero_path; print(get_libero_path('assets'))"
```

On first import, follow LIBERO's prompt to create the local asset configuration. Download the released control checkpoint and processor/backbone. For training, place the modified TFDS dataset at `datasets/libero_10/1.0.0`. Existing downloads can also be linked into these paths.

```bash
hf download DravenALG/VLANeXt VLANeXt_libero_10.pt --revision 360e74cad1b18fae96c9c3658e850f2b0f2600d3 --local-dir checkpoints/VLANeXt-B-Long
hf download Qwen/Qwen3-VL-2B-Instruct --revision 89644892e4d85e24eaac8bacfd4f463576704203 --local-dir checkpoints/Qwen3-VL-2B-Instruct
hf download openvla/modified_libero_rlds --repo-type dataset --include 'libero_10_no_noops/**' --local-dir datasets
ln -s libero_10_no_noops datasets/libero_10
```

Train with the released single-GPU recipe, then evaluate each checkpoint and measure latency. The training config accumulates 32 microbatches of eight examples for a global batch of 256. It writes the trained checkpoint to `outputs/libero-long-meanflow/checkpoint_final.pt`.

```bash
python -m unittest discover -s tests -v
python -m scripts.train --config config/libero_long_mean_flow.yaml
python -m scripts.libero_bench_eval --config config/libero_long_flow_matching_eval.yaml
python -m scripts.libero_bench_eval --config config/libero_long_mean_flow_eval.yaml
python -m scripts.benchmark_latency
```

To use an existing MeanFlow checkpoint, pass `--checkpoint PATH` to the evaluator or `--meanflow-checkpoint PATH` to the timing script. Each evaluation config has its own output directory. Model weights, datasets, simulator assets and generated runs are local inputs and outputs excluded from Git.

## Extend the baseline

- **RL fine-tuning.** Start a separate trainer from the supervised MeanFlow checkpoint. The action field and sampler are in [mean_flow.py](src/models/modules/mean_flow.py). The existing [rollout loop](src/evaluation/libero_bench/parallel_eval_utils.py) shows how actions are executed and how episode success is recorded. An RL collector will also need transitions and the training signals required by its chosen algorithm.
- **VLA variants.** [VLANeXt.py](src/models/VLANeXt.py) connects backbone features to the action head. Add a separately named training and evaluation config for each variant and record its checkpoint, action horizon, success counts and observation-to-chunk latency. A different backbone needs a compatible checkpoint and head dimensions. The optional Wan adapter imports the upstream `wan` package. To try that architecture, add `src/models/Wan2.2` from the pinned VLANeXt checkout to your `PYTHONPATH`.
- **One-step control.** To test how much the MeanFlow training contributes, copy the released flow-matching evaluation config, set `model.diffusion_steps` to 1, and choose a distinct `eval.output_dir`. This uses the original checkpoint with a single Euler step.

## Provenance and license

The baseline comes from [xkunn/VLANeXt at 870f195](https://github.com/xkunn/VLANeXt/tree/870f1957427d15f30eab138b0aa6e66fca497770), built on [VLANeXt by Wu et al.](https://dravenalg.github.io/projects/VLANeXt/). The imported VLANeXt code carries the non-commercial S-Lab License 1.0. See the [license](LICENSE). The frozen baseline is tagged `baseline-v1`.
