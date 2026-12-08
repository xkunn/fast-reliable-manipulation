"""Time both evaluated LIBERO-Long policies on identical batch-one observations."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from src.datasets import libero_act  # Sets up CPU TensorFlow as in the evaluator.
from libero.libero import benchmark
from src.evaluation.libero_bench.libero_utils import get_libero_env, get_libero_dummy_action
from src.evaluation.libero_bench.parallel_eval_utils import build_episode_specs, _make_eval_observation
from src.evaluation.libero_bench.robot_utils import get_model, get_action, set_seed_everywhere


def capture_inputs(start=0):
    suite = benchmark.get_benchmark_dict()['libero_10']()
    samples = []
    for spec in build_episode_specs(suite, 10, 1, initial_state_indices=[start]):
        env, label = get_libero_env(spec.task, 'vlanext')
        try:
            env.reset()
            obs = env.set_init_state(spec.init_state)
            for _ in range(10):
                obs, _, _, _ = env.step(get_libero_dummy_action('vlanext'))
            samples.append((obs, label))
        finally:
            env.close()
    return samples


def request(raw, label, cfg, model, *, return_chunk=False):
    state = {k: [] for k in ('replay_images', 'image_history', 'image_history_wrist',
                              'state_history', 'action_history')}
    state['history_action_pad'] = np.zeros(7, dtype=np.float32)
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    obs = _make_eval_observation(raw, state, 256, True, 0.9, 'image', 'multi')
    prepared = time.perf_counter_ns()
    chunk = get_action(cfg, model, [obs], [label], model.processor)
    torch.cuda.synchronize()
    end = time.perf_counter_ns()
    assert chunk.shape == (1, 8, 7) and np.isfinite(chunk).all()
    times = {'raw_observation_to_chunk_ms': (end - start) / 1e6,
             'policy_call_ms': (end - prepared) / 1e6}
    return (times, chunk) if return_chunk else times


def summarize(rows):
    return {k: {'p50_ms': float(np.median([row[k] for row in rows])),
                'p95_ms': float(np.percentile([row[k] for row in rows], 95))}
            for k in rows[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meanflow-checkpoint", type=Path, help="Override the trained checkpoint path")
    parser.add_argument("--one-step-euler-checkpoint", type=Path, help="Time this flow-matching checkpoint with one Euler step")
    parser.add_argument("--output", type=Path, default=Path("outputs/latency.json"))
    args = parser.parse_args()
    set_seed_everywhere(42)
    samples = capture_inputs()
    configs = {'flow_matching': Path('config/libero_long_flow_matching_eval.yaml'),
               'meanflow': Path('config/libero_long_mean_flow_eval.yaml')}
    models = {}
    for name, path in configs.items():
        cfg = yaml.safe_load(path.read_text())
        cfg = SimpleNamespace(model=SimpleNamespace(**cfg['model']), eval=SimpleNamespace(**cfg['eval']))
        if name == "meanflow" and args.meanflow_checkpoint:
            cfg.eval.finetuned_checkpoint = str(args.meanflow_checkpoint)
        if name == "flow_matching" and args.one_step_euler_checkpoint:
            cfg.eval.finetuned_checkpoint = str(args.one_step_euler_checkpoint)
            cfg.model.diffusion_steps = 1
        models[name] = (cfg, get_model(cfg))
    names = list(models)
    rows = {name: [] for name in names}
    head_rows = {name: [] for name in names}
    # Alternate block order to balance temperature and CPU/GPU clock effects.
    for repeat in range(12):
        for name in names[::1 if repeat % 2 == 0 else -1]:
            for raw, label in samples:
                result = request(raw, label, *models[name])
                if repeat >= 2:
                    rows[name].append(result)
    # Separate pass: the timers and forward hooks do not affect the wall measurements.
    for name in reversed(names):
        cfg, model = models[name]
        count = cfg.model.diffusion_steps
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(count)]
        cursor = 0

        def before(*_):
            events[cursor][0].record()

        def after(*_):
            nonlocal cursor
            events[cursor][1].record()
            cursor += 1

        pre = model.action_head.register_forward_pre_hook(before)
        post = model.action_head.register_forward_hook(after)
        try:
            for repeat in range(11):
                for raw, label in samples:
                    cursor = 0
                    request(raw, label, cfg, model)
                    assert cursor == count
                    if repeat:
                        head_rows[name].append({'head_forwards_sum_ms': sum(a.elapsed_time(b) for a, b in events)})
        finally:
            pre.remove()
            post.remove()
    report = {'gpu': torch.cuda.get_device_name(), 'torch': str(torch.__version__),
              'batch_size': 1, 'chunk_length': 8, 'tasks': 10, 'initial_state_index': 0,
              'timed_calls_per_policy_per_metric': 100, 'warmup_wall_calls_per_policy': 20,
              'precision': 'evaluation BF16 autocast', 'simulator_stepping_and_rendering_timed': False,
              'policies': {n: {'eval_config': str(configs[n]),
                               'checkpoint': models[n][0].eval.finetuned_checkpoint,
                               'head_calls': models[n][0].model.diffusion_steps,
                               **summarize(rows[n]), **summarize(head_rows[n])} for n in names}}
    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
