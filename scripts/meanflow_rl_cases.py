"""Freeze the target families, variants, starts and random seeds before training."""
import json
from pathlib import Path

import numpy as np


def make_cases(root):
    base = root / "libero-simulator/libero/libero/bddl_files/libero_10"
    tasks = sorted(path.stem for path in base.glob("*.bddl"))
    assert len(tasks) == 10
    manifest = json.loads((root / "libero-plus/libero/libero/benchmark/task_classification.json").read_text())["libero_10"]
    splits = {name: [] for name in ("round0", "round1", "round2", "challenge", "standard")}
    rng = np.random.default_rng(71109)
    def add(fold, family, task, variant, start):
        splits[fold].append(dict(task=task, variant=str(variant), start=start, family=family,
                                 seed=int(rng.integers(2**30))))
    for task in tasks:
        for start in (19, 37):
            add("standard", "standard", task, task, start)
        if "both_moka" not in task and "microwave" not in task:
            continue
        light = "microwave" in task
        family = "lighting" if light else "camera"
        category = "Light Conditions" if light else "Camera Viewpoints"
        pool = [x["name"] for x in manifest if x["category"] == category and x["name"].startswith(task + "_")]
        if not light:
            pool = [v for v in pool if 330 <= int(v.split("_view_")[1].split("_")[0]) <= 344]
        variants = rng.permutation(sorted(pool))
        assert len(variants) >= 16
        for rd, starts in enumerate(((2, 4), (6, 8), (12, 14))):
            for variant in variants[4*rd:4*rd+4] if rd < 2 else variants[:4]:
                for start in starts:
                    add(f"round{rd}", family, task, variant, start)
        for variant in variants[8:16]:
            for start in (19, 37):
                add("challenge", family, task, variant, start)
    assert [len(v) for v in splits.values()] == [16, 16, 16, 32, 20]
    assert not {r["variant"] for r in splits["challenge"]} & {r["variant"] for k in list(splits)[:3] for r in splits[k]}
    return splits
