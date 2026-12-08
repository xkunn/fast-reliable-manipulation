"""Run a frozen round-two RL policy with the archived Long rollout protocol."""

import argparse
import fcntl
import hashlib
import json
import logging
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from libero.libero import benchmark, get_libero_path
from src.datasets.libero_act import get_libero_action_stats
from src.evaluation.libero_bench.parallel_eval_utils import (
    build_episode_specs,
    chunked,
    rollout_episode_batch,
)
from src.evaluation.libero_bench.robot_utils import get_model, set_seed_everywhere

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "outputs/reinflow-full"


class StrictLogger(logging.LoggerAdapter):
    def exception(self, msg, *args, **kwargs):
        super().exception(msg, *args, **kwargs)
        raise


def restore_progress(progress, specs, digest):
    """Restore the last complete batch and its policy sampling state together."""
    rows = json.loads(progress.read_text()) if progress.exists() else []
    if not rows:
        return rows
    if [(r["name"], r["state"]) for r in rows] != [
        (s.task.name, s.episode_idx) for s in specs[: len(rows)]
    ]:
        raise ValueError("Saved roster differs from official roster")
    state = torch.load(progress.parent / f"rng-{len(rows)}.pt", map_location="cpu", weights_only=False)
    if state["checkpoint_sha256"] != digest:
        raise ValueError("Checkpoint changed since previous batch")
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    return rows


def run(suite_name, arm, dest):
    sim = "libero-plus" if suite_name == "plus" else "libero-simulator"
    sim_dir = (PROJECT.parent / sim / "libero/libero").resolve()
    if (
        not Path(benchmark.__file__).resolve().is_relative_to(sim_dir)
        or Path(get_libero_path("assets")).resolve() != sim_dir / "assets"
    ):
        raise RuntimeError(f"Expected simulator and assets under {sim_dir}")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    settings = yaml.safe_load((PROJECT / "config/libero_long_mean_flow_eval.yaml").read_text())
    cfg = SimpleNamespace(
        model=SimpleNamespace(**settings["model"]), eval=SimpleNamespace(**settings["eval"])
    )
    checkpoint = PROJECT / "outputs/reinflow-grpo" / f"{arm}-round2.pt"
    cfg.eval.meanflow_rl_checkpoint = str(checkpoint)
    cfg.eval.finetuned_checkpoint = str(PROJECT / "checkpoints/meanflow-long-2000.pt")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    expected = 2519 if suite_name == "plus" else 500
    # Match the order of model and suite construction used by each published run.
    if suite_name == "plus":
        cfg.eval.num_trials_per_task = 1
        suite = benchmark.get_benchmark("libero_10")()
    set_seed_everywhere(cfg.eval.seed)
    model = get_model(cfg)
    processor = model.processor
    if suite_name == "standard":
        from src.evaluation.libero_bench.VLANeXt_utils import get_processor

        processor = get_processor(cfg)
        suite = benchmark.get_benchmark("libero_10")()
    categories = {}
    if suite_name == "plus":
        manifest = json.loads((sim_dir / "benchmark/task_classification.json").read_text())["libero_10"]
        categories = {row["name"]: row["category"] for row in manifest}
        if set(categories) != set(suite.get_task_names()) or len(manifest) != expected:
            raise ValueError("Invalid official variant manifest")
    specs = build_episode_specs(
        suite,
        suite.n_tasks,
        cfg.eval.num_trials_per_task,
        category_fn=lambda task: categories.get(task.name),
    )
    if len(specs) != expected:
        raise ValueError("Unexpected benchmark size")
    data = model.train_config["data"]
    limits = get_libero_action_stats(data["task_suite_name"], data.get("normalization_stats_version"))
    progress = dest / "episodes.json"
    rows = restore_progress(progress, specs, digest)
    logger = StrictLogger(logging.getLogger("full_rollout"), {})
    aug = settings["data"]["augmentation"]
    for batch in chunked(specs[len(rows) :], cfg.eval.num_parallel_envs):
        outcomes = rollout_episode_batch(
            cfg,
            model,
            processor,
            batch,
            *limits,
            cfg.eval.image_size,
            aug["center_crop"],
            aug["center_crop_ratio"],
            data["input_modality"],
            data["view_mode"],
            logger,
        )
        for spec, result in zip(batch, outcomes, strict=True):
            if (
                result.spec is not spec
                or not (0 <= result.rollout_steps <= 520)
                or not (result.success or result.rollout_steps == 520)
            ):
                raise RuntimeError("Incomplete or reordered episode")
            rows.append(
                dict(
                    index=spec.task_id,
                    name=spec.task.name,
                    category=spec.task_category,
                    state=spec.episode_idx,
                    steps=result.rollout_steps,
                    success=bool(result.success),
                )
            )
        state = dict(
            torch=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(),
            python=random.getstate(),
            numpy=np.random.get_state(),
            checkpoint_sha256=digest,
        )
        torch.save(state, dest / f"rng-{len(rows)}.pt")
        tmp = progress.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, indent=2) + "\n")
        tmp.replace(progress)
        print(
            f'{suite_name} {arm} {len(rows)}/{expected}, {sum(r["success"] for r in rows)} successes',
            flush=True,
        )
        del result, outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["standard", "plus"])
    parser.add_argument("arm", choices=["grpo", "ppo"])
    args = parser.parse_args()
    dest = OUT / args.suite / args.arm
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.suite, args.arm, dest)
