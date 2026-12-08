"""Replay saved RL trajectories through unmodified LIBERO, including every rendered tick."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from scripts.meanflow_rl import load, snapshot, write
from scripts.libero_rollout_utils import encode
from src.datasets.libero_act import get_libero_action_stats
from src.evaluation.libero_bench.parallel_eval_utils import _denormalize_action


def main():
    source = Path("outputs/reinflow-pilot")
    out = Path("outputs/reinflow-audit")
    out.mkdir(exist_ok=True, parents=True)
    meta = json.loads((source / "shared-round0-episodes.json").read_text())
    episodes = load(source / "shared-round0-chunks.pt")
    checkpoint = torch.load(
        "checkpoints/meanflow-long-2000.pt", map_location="cpu", mmap=True, weights_only=True
    )
    cfg = checkpoint["config"]["data"]
    bounds = get_libero_action_stats(
        cfg.get("normalization_suite_name") or cfg["task_suite_name"], cfg.get("normalization_stats_version")
    )
    results = []
    checked = set()
    for episode, case in zip(episodes, meta, strict=True):
        key = (case["family"], case["success"])
        if key in checked:
            continue
        checked.add(key)
        task = case["task"]
        bddl = Path(get_libero_path("bddl_files")) / "libero_10" / (case["variant"] + ".bddl")
        initial = torch.load(
            Path(get_libero_path("init_states")) / "libero_10" / (task + ".pruned_init"), weights_only=False
        )[case["start"]]
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
        try:
            env.seed(0)
            env.reset()
            env.set_init_state(initial)
            for _ in range(10):
                obs, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                assert not done
            fingerprint = hashlib.sha256(
                obs["agentview_image"].tobytes()
                + obs["robot0_eye_in_hand_image"].tobytes()
                + obs["robot0_eef_pos"].tobytes()
            ).hexdigest()
            history = []
            steps = differences = 0
            for row in episode:
                native = snapshot(obs, history)
                reference = row["obs"]
                differences += int(any(not np.array_equal(native[k], reference[k]) for k in native))
                history = native["state_history"].copy()
                for a in row["action"].numpy()[: row["executed"]]:
                    obs, reward, done, _ = env.step(_denormalize_action(a, *bounds))
                    steps += 1
                    history.append(
                        encode([obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"]])
                    )
                    assert bool(reward) == bool(done)
                    if done:
                        break
                history = history[:-1][-7:]
            results.append(
                dict(
                    family=key[0],
                    success=bool(done),
                    ticks=steps,
                    decisions=len(episode),
                    initial_matches=fingerprint == case["start_hash"],
                    observation_mismatches=differences,
                    end_matches=(steps == case["steps"] and bool(done) == key[1]),
                )
            )
            print(results[-1], flush=True)
        finally:
            env.close()
    write(out / "simulator-parity.json", results)
    if any(x["observation_mismatches"] or not x["initial_matches"] or not x["end_matches"] for x in results):
        raise RuntimeError("Simulator replay diverged; inspect episode results")


if __name__ == "__main__":
    main()
