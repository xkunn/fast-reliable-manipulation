"""Audit the grouped training data and summarize the paired deployment evaluations."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scripts.meanflow_rl_report import compare

OUT = Path("outputs/reinflow-grpo")


def read(name):
    return json.loads((OUT / name).read_text())


def group_counts(rows, size):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["task"], row["variant"], row["start"])].append(row)
    counts = defaultdict(lambda: {"groups": 0, "mixed": 0, "all_success": 0, "all_fail": 0})
    for group in groups.values():
        if (
            len(group) != size
            or len({r["start_hash"] for r in group}) != 1
            or len({r["seed"] for r in group}) != size
        ):
            raise ValueError("Invalid repeat group in saved rollout records")
        n = sum(r["success"] for r in group)
        c = counts[group[0]["family"]]
        c["groups"] += 1
        c["mixed"] += int(0 < n < size)
        c["all_success"] += int(n == size)
        c["all_fail"] += int(n == 0)
    return dict(counts)


def main():
    spec = read("protocol.json")
    result = {"train": {}, "eval": {}}
    for arm in ("ppo", "grpo"):
        rounds = []
        for rd in (1, 2):
            source = "shared" if rd == 1 else arm
            rows = read(f"{source}-round{rd}-episodes.json")
            if [{k: r[k] for k in c} for r, c in zip(rows, spec["rounds"][rd - 1], strict=True)] != spec[
                "rounds"
            ][rd - 1]:
                raise ValueError("Training cases changed")
            stats = read(f"{arm}-round{rd}-training.json")
            groups = group_counts(rows, spec["group_size"])
            if arm == "grpo":
                assert sum(v["mixed"] for v in groups.values()) == stats["mixed_groups"]
            rounds.append(
                dict(
                    episodes=len(rows),
                    successes=sum(r["success"] for r in rows),
                    chunks=stats["chunks"],
                    updates=stats["updates"],
                    kl=stats["final_joint_kl"],
                    replay_error=stats["behavior_logp_max_error"],
                    group_counts=groups,
                )
            )
        result["train"][arm] = rounds
    for stage in ("standard", "challenge"):
        rows = {arm: read(f"{stage}-{arm}.json") for arm in ("base", "ppo", "grpo")}
        for group in rows.values():
            assert all(
                x["success"] == all(x["goals"].values()) and (x["success"] or x["steps"] == 520)
                for x in group
            )
            assert [{k: x[k] for k in c} for x, c in zip(group, spec[stage], strict=True)] == spec[stage]
        contrasts = {}
        for a, b in (("ppo", "base"), ("grpo", "base"), ("grpo", "ppo")):
            paired = compare(rows[a], rows[b], stage)
            by_task = defaultdict(list)
            for x, y in zip(rows[a], rows[b], strict=True):
                by_task[x["task"]].append(int(x["success"]) - int(y["success"]))
            diffs = np.array([np.mean(v) for v in by_task.values()])
            rng = np.random.default_rng(71223)
            draws = rng.choice(diffs, (10000, len(diffs)), replace=True).mean(1)
            paired["task_cluster_ci95_pp"] = (100 * np.quantile(draws, [0.025, 0.975])).tolist()
            contrasts[f"{a}_vs_{b}"] = paired
        result["eval"][stage] = dict(
            episodes=len(rows["base"]),
            successes={a: sum(x["success"] for x in rr) for a, rr in rows.items()},
            contrasts=contrasts,
            by_family={
                f: {a: sum(x["success"] for x in rr if x["family"] == f) for a, rr in rows.items()}
                for f in sorted({x["family"] for x in rows["base"]})
            },
        )
    tmp = OUT / "summary.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(OUT / "summary.json")


if __name__ == "__main__":
    main()
