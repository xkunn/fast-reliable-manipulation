"""Paired LIBERO-Long execution screens on the frozen one-step expert."""
import argparse
import json
import logging
from pathlib import Path
from types import SimpleNamespace

from libero.libero import benchmark

from scripts.chunk_recipes import load_recipe
from src.datasets.libero_act import get_libero_action_stats
from src.evaluation.libero_bench import parallel_eval_utils as rollout
from src.evaluation.libero_bench.robot_utils import get_model, set_seed_everywhere


class ScreenLogger(logging.LoggerAdapter):
    def exception(self, msg, *args, **kwargs):
        super().exception(msg, *args, **kwargs)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Named chunk preset or path to an evaluation YAML file")
    parser.add_argument("--starts", nargs="+", type=int, help="Override the recipe's official start indices")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Result already exists: {args.output}")
    raw = load_recipe(args.config)
    starts = args.starts if args.starts is not None else raw["eval"].get("initial_state_indices", [7, 32])
    if len(set(starts)) != len(starts) or not starts:
        parser.error("Specify distinct official starts")
    raw["eval"].update(initial_state_indices=starts, num_trials_per_task=len(starts))
    cfg = SimpleNamespace(model=SimpleNamespace(**raw["model"]), eval=SimpleNamespace(**raw["eval"]))
    set_seed_everywhere(cfg.eval.seed)
    model = get_model(cfg)
    data = model.train_config["data"]
    assert data["task_suite_name"] == cfg.eval.task_suite_name == "libero_10"
    stats = get_libero_action_stats(data.get("normalization_suite_name") or data["task_suite_name"],
                                   data.get("normalization_stats_version", "original"))
    aug = raw["data"]["augmentation"]
    suite = benchmark.get_benchmark_dict()[cfg.eval.task_suite_name]()
    rows = []
    logger = ScreenLogger(logging.getLogger("screen"), {})
    if cfg.eval.num_parallel_envs != suite.n_tasks:
        raise ValueError("Screen requires one parallel environment per suite task")
    for start in starts:
        specs = rollout.build_episode_specs(suite, suite.n_tasks, 1, initial_state_indices=[start])
        seed = cfg.eval.seed + start
        set_seed_everywhere(seed)
        batch = rollout.rollout_episode_batch(
            cfg, model, model.processor, specs, *stats, cfg.eval.image_size,
            aug["center_crop"], aug["center_crop_ratio"], data["input_modality"],
            data["view_mode"], logger,
        )
        for trial in batch:
            if not trial.success and trial.rollout_steps != rollout.get_libero_max_steps(cfg.eval.task_suite_name):
                raise RuntimeError(f"Incomplete rollout for {trial.spec}")
            rows.append(dict(task=trial.spec.task_id, start=start, seed=seed,
                             success=bool(trial.success), steps=trial.rollout_steps))
        print(f"Start {start}: {sum(r.success for r in batch)}/{len(specs)}", flush=True)
        del batch, trial
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(dict(config=raw, starts=starts, rows=rows), out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
