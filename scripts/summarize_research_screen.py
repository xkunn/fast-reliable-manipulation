"""Summarize paired task/start results without pooling repeated evaluations."""
import argparse
import json
from math import ceil, comb
from pathlib import Path

import numpy as np
import yaml


COMPARISONS = {
    "recede": "baseline", "ensemble": "recede", "sdpa": "baseline",
    "prune": "baseline", "parent1": "parent5", "baseline": "parent1",
    "endpoint_shortcut": "mf", "prune_holdout": "baseline_holdout",
    "parent1_holdout": "baseline_holdout",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    arms, outcomes = {}, {}
    for name in sorted(set(COMPARISONS) | set(COMPARISONS.values())):
        result = json.loads((args.directory / f"{name}.json").read_text())
        rows = result["rows"]
        flags = {(r["task"], r["start"]): r["success"] for r in rows}
        expected = {(i, start) for i in range(10) for start in result["starts"]}
        if set(flags) != expected or len(rows) != len(expected):
            raise ValueError(f"Incomplete or duplicate task/start pairs in {name}")
        for row in rows:
            if type(row["success"]) is not bool or not 0 < row["steps"] <= 520 or (not row["success"] and row["steps"] != 520):
                raise ValueError(f"Incomplete rollout in {name}: {row}")
        stride = result["config"]["eval"]["num_steps_execute"]
        outcomes[name] = flags
        arms[name] = dict(successes=sum(flags.values()), episodes=len(rows),
                          mean_steps=float(np.mean([r["steps"] for r in rows])),
                          policy_requests=sum(ceil(r["steps"] / stride) for r in rows),
                          config=result["config"], rows=rows)
    if outcomes["prune"].keys() & outcomes["prune_holdout"].keys():
        raise ValueError("Confirmation overlaps with the discovery screen")
    pairs = {}
    for candidate, control in COMPARISONS.items():
        a, b = outcomes[candidate], outcomes[control]
        if a.keys() != b.keys():
            raise ValueError(f"Mismatched starts for {candidate} and {control}")
        win = sorted(k for k in a if a[k] and not b[k])
        loss = sorted(k for k in a if not a[k] and b[k])
        n = len(win) + len(loss)
        p = min(1., 2 * sum(comb(n, i) for i in range(min(len(win), len(loss)) + 1)) / 2**n)
        pairs[f"{candidate}_vs_{control}"] = dict(candidate_only=win, control_only=loss,
                                                delta_pp=100 * (len(win) - len(loss)) / len(a),
                                                exact_mcnemar_p=p)
    training_configs = {
        name: yaml.safe_load((args.directory / name / "train.yaml").read_text())
        for name in ("mf", "endpoint_shortcut")
    }
    report = dict(arms=arms, paired=pairs, training_configs=training_configs,
                  architecture=json.loads((args.directory / "architecture.json").read_text()))
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
