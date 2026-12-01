"""Run a paired, single-GPU LIBERO-Long action-head experiment from the repo root."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import subprocess
import sys

import yaml


DEFAULT_EXPERIMENT = Path("experiments/mf-imf-pilot.yaml")
UPDATES = 500
BATCH_SIZE = 32
TASKS = 10
STARTS_PER_TASK = 10


def resolve(path):
    spec = yaml.safe_load(path.read_text())
    root = Path("outputs") / path.stem
    section, key = spec["parameter"].split(".")
    if section not in {"model", "train"}:
        raise ValueError("Choose an action-head model or training parameter")
    runs = {}
    for arm in ("control", "candidate"):
        name, value = spec[arm]["name"], spec[arm]["value"]
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", name) or name in runs:
            raise ValueError("Choose two distinct names using letters, digits, dots or hyphens")
        directory = root / name
        train = yaml.safe_load(Path("config/libero_long_imf.yaml").read_text())
        train["project"].update(name=name, output_dir=str(root), save_interval=UPDATES + 1)
        train["data"].update(max_steps=UPDATES, batch_size=BATCH_SIZE)
        train["train"].update(distributed=False, gradient_accumulation_steps=4, warmup_steps=50)
        if key not in train[section]:
            raise ValueError(f"Unknown experiment parameter {section}.{key}")
        if spec["parameter"] in {"train.seed", "train.distributed", "train.gradient_accumulation_steps",
                                "train.pretrained_checkpoint", "model.num_inference_timesteps"}:
            raise ValueError(f"{spec['parameter']} is fixed by the paired pilot")
        train[section][key] = value
        evaluation = yaml.safe_load(Path("config/libero_long_mean_flow_eval.yaml").read_text())
        evaluation["eval"].update(finetuned_checkpoint=str(directory / "checkpoint_final.pt"),
                                  output_dir=str(directory), num_trials_per_task=STARTS_PER_TASK)
        runs[name] = (train, evaluation)
    if spec["control"]["value"] == spec["candidate"]["value"]:
        raise ValueError("Control and candidate have identical parameter values")
    return spec, root, runs


def run(module, config_path, log_path):
    with log_path.open("w") as log:
        subprocess.run([sys.executable, "-m", module, "--config", str(config_path)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def outcomes(log_path):
    text = log_path.read_text()
    if "Caught exception" in text or "Traceback" in text:
        raise RuntimeError(f"Simulator error in {log_path}")
    trials = {}
    for task, trial, success, steps in re.findall(
        rf"Episode result: task=(\d+)/{TASKS} trial=(\d+) success=(True|False) rollout_steps=(\d+)", text
    ):
        key = int(task), int(trial)
        if key in trials or (success == "False" and int(steps) != 520):
            raise ValueError(f"Invalid rollout {key} in {log_path}")
        trials[key] = success == "True"
    expected = {(task, trial) for task in range(1, TASKS + 1) for trial in range(STARTS_PER_TASK)}
    if trials.keys() != expected or f"Eval finished: total_episodes={len(expected)} total_successes={sum(trials.values())} " not in text:
        raise ValueError(f"Incomplete evaluation in {log_path}")
    return trials


def compare(root, spec, runs):
    # Check both arms before any expensive work, including when resuming the original pilot.
    for name, configs in runs.items():
        directory = root / name
        directory.mkdir(exist_ok=True)
        for stage, config in zip(("train", "eval"), configs):
            path = directory / f"{stage}.yaml"
            if path.exists():
                if yaml.safe_load(path.read_text()) != config:
                    raise ValueError(f"Settings differ from {path}. Use a new experiment filename.")
            else:
                artifact = directory / ("checkpoint_final.pt" if stage == "train" else "eval-console.log")
                if artifact.exists():
                    raise ValueError(f"Missing settings for {artifact}. Use a new experiment filename.")
                path.write_text(yaml.safe_dump(config, sort_keys=False))

    results = {}
    for name in runs:
        directory = root / name
        marker = directory / ".training"
        checkpoint = directory / "checkpoint_final.pt"
        log = directory / "eval-console.log"
        retrain = marker.exists() or not checkpoint.is_file()
        if retrain:
            marker.touch()
            run("scripts.train", directory / "train.yaml", directory / "train-console.log")
            if not checkpoint.is_file():
                raise RuntimeError(f"Training finished without {checkpoint}")
            # Any prior evaluation belongs to the previous checkpoint.
            log.unlink(missing_ok=True)
            marker.unlink()
        if not log.exists() or "Eval finished:" not in log.read_text():
            run("scripts.libero_bench_eval", directory / "eval.yaml", log)
        results[name] = outcomes(log)

    control, candidate = runs
    a, b = results[control], results[candidate]
    train, evaluation = runs[control]
    report = {
        **spec, "suite": "LIBERO-Long", "training_updates": UPDATES, "global_batch": BATCH_SIZE,
        "training_seed": train["train"]["seed"], "evaluation_seed": evaluation["eval"]["seed"],
        "paired_starts": len(a), "successes": {k: sum(v.values()) for k, v in results.items()},
        "delta_percentage_points": 100 * (sum(b.values()) - sum(a.values())) / len(a),
        f"{control}_only": sum(a[k] and not b[k] for k in a),
        f"{candidate}_only": sum(b[k] and not a[k] for k in a),
        "per_task_successes": {task: {k: sum(v[task, i] for i in range(STARTS_PER_TASK))
                                      for k, v in results.items()} for task in range(1, TASKS + 1)},
    }
    output = json.dumps(report, indent=2) + "\n"
    temporary = root / "summary.json.tmp"
    temporary.write_text(output)
    temporary.replace(root / "summary.json")
    print(output, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", nargs="?", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--preview", action="store_true", help="Show the comparison without launching jobs or writing files")
    args = parser.parse_args()
    spec, root, runs = resolve(args.experiment)
    print(spec["question"])
    print(f"{spec['parameter']}: {spec['control']['value']} -> {spec['candidate']['value']}")
    print(f"{UPDATES} updates per arm, global batch {BATCH_SIZE}, {TASKS * STARTS_PER_TASK} paired starts")
    print(f"Results: {root}/summary.json", flush=True)
    if args.preview:
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"Another experiment is using {root}\n")
        compare(root, spec, runs)


if __name__ == "__main__":
    main()
