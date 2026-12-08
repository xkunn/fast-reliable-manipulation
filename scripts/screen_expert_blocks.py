"""Calibrate action-expert block influence and measure two isolated inference changes."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from scripts.chunk_recipes import load_recipe
from scripts.benchmark_latency import capture_inputs, request, summarize
from src.evaluation.libero_bench.robot_utils import get_model, set_seed_everywhere


def calibrate(cfg, model):
    scores = [[] for _ in model.action_head.blocks]

    def record(index):
        def hook(module, inputs, output):
            similarity = F.cosine_similarity(inputs[0].float(), output.float(), dim=-1)
            scores[index].append(1 - similarity.mean().item())
        return hook

    handles = [block.register_forward_hook(record(i)) for i, block in enumerate(model.action_head.blocks)]
    try:
        for raw, label in capture_inputs(start=0):
            request(raw, label, cfg, model)
    finally:
        for handle in handles:
            handle.remove()
    if any(len(values) != 10 for values in scores):
        raise RuntimeError("Expected a single expert pass for each of ten calibration scenes")
    return np.mean(scores, axis=1).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="baseline", help="Named chunk preset or evaluation YAML file")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Result already exists: {args.output}")
    config = load_recipe(args.config)
    cfg = SimpleNamespace(model=SimpleNamespace(**config["model"]), eval=SimpleNamespace(**config["eval"]))
    set_seed_everywhere(42)
    model = get_model(cfg)
    head = model.action_head
    assert head.policy_pos_embed == "absolute" and not head.eval_skip_blocks
    assert all(not block.use_sdpa for block in head.blocks)
    scores = calibrate(cfg, model)
    skip = sorted(sorted(range(len(scores)), key=scores.__getitem__)[:4])
    names = ["baseline", "sdpa", "prune"]
    samples = capture_inputs(start=19)
    times = {name: [] for name in names}
    drift = {name: [] for name in names[1:]}
    baseline_draws = []
    for repeat in range(12):
        # Six permutations give each arm equal exposure to order and its neighbors.
        order = names[repeat % 3:] + names[:repeat % 3]
        if repeat % 2:
            order.reverse()
        chunks = {}
        for name in order:
            head.eval_skip_blocks = frozenset(skip if name == "prune" else [])
            for block in head.blocks:
                block.use_sdpa = name == "sdpa"
            chunks[name] = []
            for i, (raw, label) in enumerate(samples):
                torch.manual_seed(1000 + 10 * repeat + i)
                timing, chunk = request(raw, label, cfg, model, return_chunk=True)
                chunks[name].append(chunk)
                if repeat >= 2:
                    times[name].append(timing)
        if repeat >= 2:
            base = np.asarray(chunks["baseline"])
            baseline_draws.append(base)
            for name in names[1:]:
                candidate = np.asarray(chunks[name])
                delta = candidate[..., :6] - base[..., :6]
                drift[name].append(dict(pose_mse=float(np.mean(delta**2)),
                                        pose_max=float(np.max(np.abs(delta))),
                                        gripper_flips=int(np.sum((candidate[..., 6] > 0) != (base[..., 6] > 0)))))
    draws = np.asarray(baseline_draws)[..., :6]
    report = dict(config=config, device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  calibration_start=0, timing_start=19, seed=42, warmup_per_arm=20, timed_per_arm=100,
                  normalized_pose_rms_across_seeds=float(np.sqrt(draws.var(axis=0).mean())),
                  normalized_pose_rms_across_scene_means=float(np.sqrt(draws.mean(axis=0).var(axis=0).mean())),
                  block_influence=scores, skip_blocks=skip, times={k: summarize(v) for k,v in times.items()},
                  paired_action_drift={k: dict(normalized_pose_rms=float(np.sqrt(np.mean([r["pose_mse"] for r in v]))),
                                               normalized_pose_max=max(r["pose_max"] for r in v),
                                               gripper_flips=sum(r["gripper_flips"] for r in v), gripper_actions=800)
                                       for k,v in drift.items()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print(json.dumps(report["times"], indent=2))


if __name__ == "__main__":
    main()
