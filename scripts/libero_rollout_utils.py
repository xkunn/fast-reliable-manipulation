"""Common policy configuration, proprioception encoding, and worker replies for LIBERO rollouts."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from src.evaluation.libero_bench.libero_utils import quat2axisangle


def receive(pipe):
    tag, value = pipe.recv()
    if tag != "ok":
        raise RuntimeError(value)
    return value


def config(policy):
    mf = policy == "meanflow"
    path = (
        "config/libero_long_mean_flow_eval.yaml" if mf else "config/libero_long_flow_matching_eval.yaml"
    )
    data = yaml.safe_load(Path(path).read_text())
    data["eval"]["finetuned_checkpoint"] = (
        "checkpoints/meanflow-long-2000.pt"
        if mf
        else "outputs/libero-long-flow-matching-control-2000/checkpoint_final.pt"
    )
    data["model"]["diffusion_steps"] = 5 if policy == "euler5" else 1
    return SimpleNamespace(model=SimpleNamespace(**data["model"]), eval=SimpleNamespace(**data["eval"]))


def encode(positions):
    pos, quat, fingers = positions
    return np.r_[pos, quat2axisangle(quat), np.clip(1 - np.mean(np.abs(fingers)) / 0.04, 0.0, 1.0)]
