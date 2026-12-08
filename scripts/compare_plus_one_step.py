"""Pair the two one-call policies on the official LIBERO-Plus Long variants."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np


def read_rows(path, official):
    rows = json.loads(path.read_text())
    records = {}
    for row in rows:
        name = row["name"]
        if name in records or official.get(name) != row["category"] or row["state"] != 0:
            raise ValueError(f"Duplicate or mismatched variant in {path}: {name}")
        if type(row["success"]) is not bool or not 0 <= row["steps"] <= 520:
            raise ValueError(f"Invalid outcome in {path}: {name}")
        if not row["success"] and row["steps"] != 520:
            raise ValueError(f"Truncated rollout in {path}: {name}")
        records[name] = row
    if records.keys() != official.keys():
        raise ValueError(f"Incomplete episode set in {path}: {len(records)}/{len(official)}")
    return records


def summarize(counts):
    n = sum(counts.values())
    mf = counts["both"] + counts["meanflow_only"]
    euler = counts["both"] + counts["euler_only"]
    return dict(variants=n, meanflow_successes=mf, euler_successes=euler,
                meanflow_minus_euler_pp=round(100 * (mf - euler) / n, 3),
                paired={k: counts[k] for k in ("both", "meanflow_only", "euler_only", "neither")})


def compare(meanflow_path, euler_path, manifest_path, base_task_dir):
    manifest = json.loads(manifest_path.read_text())["libero_10"]
    official = {v["name"]: v["category"] for v in manifest}
    if len(official) != 2519 or len(manifest) != len(official):
        raise ValueError("Expected the complete 2,519-variant Long manifest")
    mf, euler = (read_rows(path, official) for path in (meanflow_path, euler_path))
    tasks = sorted(p.stem for p in base_task_dir.glob("*.bddl"))
    if len(tasks) != 10:
        raise ValueError("Expected the ten standard LIBERO-Long task definitions")
    categories, base = defaultdict(Counter), defaultdict(Counter)
    total = Counter()
    labels = {(True, True): "both", (True, False): "meanflow_only",
              (False, True): "euler_only", (False, False): "neither"}
    for name, category in official.items():
        if mf[name]["index"] != euler[name]["index"]:
            raise ValueError(f"Evaluation order differs for {name}")
        task, = [t for t in tasks if name.startswith(t + "_")]
        outcome = labels[mf[name]["success"], euler[name]["success"]]
        categories[category][outcome] += 1
        base[task][outcome] += 1
        total[outcome] += 1

    # Resample whole tasks to keep each task's correlated perturbations together.
    draws = np.random.default_rng(42).integers(len(tasks), size=(20000, len(tasks)))
    differences = np.array([base[t]["meanflow_only"] - base[t]["euler_only"] for t in tasks])
    sizes = np.array([sum(base[t].values()) for t in tasks])
    deltas = 100 * differences[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return dict(suite="LIBERO-Plus Long", state_index=0, policy_seed=42,
                parallel_envs=32, settle_ticks=10, action_chunk=8, expert_calls_per_chunk=1,
                overall=summarize(total), by_category={k: summarize(v) for k, v in sorted(categories.items())},
                by_base_task={t: summarize(base[t]) for t in tasks},
                task_cluster_bootstrap=dict(replicates=len(draws), seed=42, clusters=len(tasks),
                                            percentile_95_interval_pp=np.percentile(deltas, [2.5, 97.5]).round(3).tolist()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("meanflow", "euler", "manifest", "base_task_dir", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = compare(args.meanflow, args.euler, args.manifest, args.base_task_dir)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["overall"], indent=2))
