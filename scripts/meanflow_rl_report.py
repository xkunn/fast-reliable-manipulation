"""Report paired success differences for the prespecified RL pilot splits."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def compare(rows, reference, fold):
    groups = defaultdict(list)
    wins = losses = 0
    for x, y in zip(rows, reference, strict=True):
        for key in ("task", "variant", "start", "seed", "start_hash"):
            if x[key] != y[key]:
                raise ValueError(f"Unpaired {key}: {x[key]} vs {y[key]}")
        d = int(x["success"]) - int(y["success"])
        wins += d == 1
        losses += d == -1
        groups[(x["family"], x["variant"])].append(d)
    rng = np.random.default_rng(3101)
    draws = np.zeros(10000)
    for family in sorted({k[0] for k in groups}):
        values = [v for (f,_),v in groups.items() if f == family]
        block = np.array(values).sum(axis=1)
        draws += rng.choice(block, (len(draws),len(values)), replace=True).sum(axis=1)
    return dict(episodes=len(rows), successes=sum(r["success"] for r in rows),
                wins=wins, losses=losses, delta_pp=100*(wins-losses)/len(rows),
                paired_cluster_ci95_pp=(100*np.quantile(draws,[.025,.975])/len(rows)).tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    out = p.parse_args().out
    splits = read(out/"splits.json")
    arms = ["baseline","baseline-noise","ppo","awr","ppo-noise"]
    report = {}
    for fold in ("challenge","standard"):
        rows = {a:read(out/f"{fold}-{a}.json") for a in arms}
        for data in rows.values():
            assert [{k:r[k] for k in splits[fold][0]} for r in data] == splits[fold]
            assert all(r["success"] or r["steps"]==520 for r in data)
        report[fold] = {a:compare(rows[a],rows["baseline"],fold) for a in arms}
        report[fold]["ppo_vs_awr"] = compare(rows["ppo"],rows["awr"],fold)
        report[fold]["ppo_noise_vs_baseline_noise"] = compare(rows["ppo-noise"],rows["baseline-noise"],fold)
        if fold=="challenge":
            report["families"] = {f:{a:sum(r["success"] for r in rows[a] if r["family"]==f)
                                      for a in arms} for f in ("camera","lighting")}
    report["latency"] = {a:read(out/f"latency-{a}.json") for a in arms}
    report["training"] = {}
    for arm in ("ppo","awr"):
        rounds = []
        for rd in range(3):
            prefix = arm if rd else "shared"
            episodes = read(out/f"{prefix}-round{rd}-episodes.json")
            stats = read(out/f"{arm}-round{rd}-training.json")
            rounds.append(dict(successes=sum(x["success"] for x in episodes), episodes=len(episodes),
                               chunks=stats["chunks"], updates=stats["updates"]))
        report["training"][arm] = rounds
    tmp = out/"summary.tmp"
    tmp.write_text(json.dumps(report,indent=2)+"\n")
    tmp.replace(out/"summary.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
