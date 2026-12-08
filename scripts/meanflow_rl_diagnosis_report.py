"""Aggregate the paired LIBERO controls and held-out PPO surrogate diagnostics."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.meanflow_rl_report import compare

OUT = Path("outputs/reinflow-diagnosis")


def read(name):
    return json.loads((OUT / name).read_text())


def paired_depth(rows):
    # Keep successes for all four arms from one episode together within each bootstrap block.
    groups = defaultdict(lambda: defaultdict(list))
    for a, b, c, d in zip(rows["two-rl"], rows["two-base"], rows["one-rl"], rows["one-base"], strict=True):
        groups[a["family"]][a["variant"]].append(
            int(a["success"]) - b["success"] - c["success"] + d["success"]
        )
    rng = np.random.default_rng(1257)
    draws = np.zeros(10000)
    for by_variant in groups.values():
        sums = [sum(v) for v in by_variant.values()]
        draws += rng.choice(sums, (len(draws), len(sums)), replace=True).sum(1)
    n = len(rows["two-rl"])
    change = sum(sum(x) for variants in groups.values() for x in variants.values())
    return dict(
        delta_pp=100 * change / n,
        descriptive_cluster_ci95_pp=(100 * np.quantile(draws, [0.025, 0.975]) / n).tolist(),
    )


def main():
    protocol = read("protocol.json")
    arms = [*protocol["arms"], "one-fixed"]
    report = {}
    for stage in ("challenge", "standard"):
        rows = {a: read(f"{stage}-{a}.json") for a in arms}
        for group in rows.values():
            assert [{k: r[k] for k in c} for r, c in zip(group, protocol[stage], strict=True)] == protocol[
                stage
            ]
            assert all(
                bool(r["success"]) == all(r["goals"].values()) and (r["success"] or r["steps"] == 520)
                for r in group
            )
        vs_base = {a: compare(rows[a], rows["one-base"], stage) for a in arms}
        wins = {}
        for a, b in [("two-rl", "two-base"), ("one-mixed", "one-rl"), ("one-fixed", "one-rl")]:
            wins[f"{a}_vs_{b}"] = compare(rows[a], rows[b], stage)
        by_family = {
            a: {
                f: sum(r["success"] for r in rows[a] if r["family"] == f)
                for f in sorted({r["family"] for r in rows[a]})
            }
            for a in arms
        }
        flips = []
        for r, s in zip(rows["one-base"], rows["one-rl"], strict=True):
            if r["success"] != s["success"]:
                failed = s if r["success"] else r
                flips.append(
                    dict(
                        task=r["task"],
                        variant=r["variant"],
                        start=r["start"],
                        rl_success=s["success"],
                        unmet_at_timeout=[k for k, v in failed["goals"].items() if not v],
                    )
                )
        report[stage] = dict(
            vs_one_base=vs_base,
            contrasts=wins,
            depth_interaction=paired_depth(rows),
            family_successes=by_family,
            one_step_flips=flips,
        )
        base_lanes = read(f"{stage}-one-base-lanes.json")
        rl_lanes = read(f"{stage}-one-rl-lanes.json")
        report[stage]["batch_control"] = dict(
            base_fixed_vs_dynamic=compare(base_lanes, rows["one-base"], stage),
            rl_fixed_vs_dynamic=compare(rl_lanes, rows["one-rl"], stage),
            rl_vs_base_fixed=compare(rl_lanes, base_lanes, stage),
        )
        old = OUT.parent / "reinflow-audit"
        previous = read(f"{stage}-one-fixed-previous.json")
        report[stage]["previous_fixed_scale"] = {
            control: compare(previous, json.loads((old / f"{stage}-{arm}-deploy.json").read_text()), stage)
            for control, arm in [("vs_original", "original"), ("vs_learned_scale", "residual2")]
        }
    transfer = []
    for rd in read("transfer.json"):
        item = dict(round=rd["round"], movement=rd["movement"])
        for split in ("train", "test"):
            folds = [f[split] for f in rd["folds"]]
            item[split] = {
                key: np.average([f[key] for f in folds], weights=[f["chunks"] for f in folds]).item()
                for key in ("raw", "clipped")
            }
            item[split]["positive_clipped_folds"] = sum(f["clipped"] > 0 for f in folds)
        transfer.append(item)
    report["transfer"] = transfer
    report["action_batch_parity"] = read("batch-parity.json")
    report["fixed_scale_replay"] = read("one-fixed-r2-training.json")
    path = OUT / "summary.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


if __name__ == "__main__":
    main()
