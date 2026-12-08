"""Compare group-relative and task-relative PPO on the one-step LIBERO Long specialist."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from libero.libero import get_libero_path

from scripts.meanflow_rl import (
    behavior_signature,
    cache_matches,
    collect,
    demos as collect_demonstrations,
    config,
    get_model,
    load,
    rollout_workers,
    save,
    set_seed_everywhere,
    write,
)
from scripts.meanflow_rl_policy import ChunkPolicy, optimizers, train_round
from scripts.meanflow_rl_report import compare

OUT = Path("outputs/reinflow-grpo")
DEMONSTRATIONS = Path("outputs/reinflow-pilot/demos-balanced.pt")
GROUP_SIZE = 4
ARMS = ("ppo", "grpo")


def protocol():
    root = Path.cwd().parent
    files = root / "libero-simulator/libero/libero/bddl_files/libero_10"
    tasks = sorted(path.stem for path in files.glob("*.bddl"))
    if len(tasks) != 10:
        raise ValueError("Expected the ten LIBERO Long tasks")
    manifest = json.loads(
        (root / "libero-plus/libero/libero/benchmark/task_classification.json").read_text()
    )["libero_10"]
    rng = np.random.default_rng(372081)
    rounds = [[], []]
    challenge, standard = [], []

    def attempts(task, variant, family, start, n):
        return [
            dict(task=task, variant=variant, family=family, start=start, seed=int(rng.integers(2**30)))
            for _ in range(n)
        ]

    for i, task in enumerate(tasks):
        for start in (11, 39):
            standard.extend(attempts(task, task, "standard", start, 1))
        for j, (family, category) in enumerate(
            (("camera", "Camera Viewpoints"), ("lighting", "Light Conditions"))
        ):
            pool = sorted(
                v["name"]
                for v in manifest
                if v["name"].startswith(task + "_") and v["category"] == category
            )
            train_variant, eval_variant = map(str, rng.choice(pool, size=2, replace=False))
            rd = (i + j) % 2
            start = (8, 26)[rd]
            rounds[rd].extend(attempts(task, task, "nominal", start, GROUP_SIZE))
            rounds[rd].extend(attempts(task, train_variant, family, start, GROUP_SIZE))
            for start in (11, 39):
                challenge.extend(attempts(task, eval_variant, family, start, 1))
    return dict(
        rounds=rounds,
        standard=standard,
        challenge=challenge,
        group_size=GROUP_SIZE,
        workers=12,
        seed=72137,
        fixed_lanes=True,
        evaluation_exploration=False,
        trainable="fp32 readout correction and exploration scale",
        advantage_control="task leave-one-out with batch RMS",
        advantage_grpo="population z-score within reset",
        reward="binary terminal success",
        actor_updates_per_round=8,
    )


def checkpoint(arm, round_index):
    return OUT / f"{arm}-round{round_index+1}.pt"


def demonstrations():
    if DEMONSTRATIONS.is_file():
        return load(DEMONSTRATIONS)
    path = OUT / "demos-balanced.pt"
    if not path.is_file():
        # The original pilot selected its demonstrations with NumPy seed 7123.
        rng = np.random.get_state()
        try:
            np.random.seed(7123)
            save(path, collect_demonstrations())
        finally:
            np.random.set_state(rng)
    return load(path)


def train(policy, spec, pipes, protocol_id):
    demos = demonstrations()
    policy.enable_residual()
    base = copy.deepcopy(policy.state())
    for round_index, cases in enumerate(spec["rounds"]):
        shared = None
        for arm in ARMS:
            path = checkpoint(arm, round_index)
            if path.exists():
                saved = load(path)
                if (saved["protocol"], saved["arm"], saved["round"]) != (protocol_id, arm, round_index):
                    raise ValueError(f"Unexpected checkpoint {path}")
                continue
            previous = load(checkpoint(arm, round_index - 1)) if round_index else None
            policy.restore(previous["policy"] if previous else base)
            optimizer_pair = optimizers(policy)
            actor_optimizer, _ = optimizer_pair
            if previous:
                actor_optimizer.load_state_dict(previous["actor_optimizer"])
            if round_index or shared is None:
                tag = arm if round_index else "shared"
                episodes = collect(
                    policy,
                    cases,
                    pipes,
                    True,
                    True,
                    OUT / f"{tag}-round{round_index+1}-episodes.json",
                    check=True,
                    fixed_lanes=True,
                )
                if not round_index:
                    shared = episodes
            else:
                episodes = shared
            set_seed_everywhere(spec["seed"] + round_index)
            stats = train_round(
                policy,
                episodes,
                demos,
                arm,
                round_index,
                optimizer_pair,
                group_size=GROUP_SIZE if arm == "grpo" else None,
            )
            write(OUT / f"{arm}-round{round_index+1}-training.json", stats)
            save(
                path,
                dict(
                    arm=arm,
                    round=round_index,
                    protocol=protocol_id,
                    recipe=stats["recipe"],
                    policy=policy.state(),
                    actor_optimizer=actor_optimizer.state_dict(),
                    base_checkpoint=policy.cfg.eval.finetuned_checkpoint,
                ),
            )
            print(
                arm,
                round_index + 1,
                stats["updates"],
                stats.get("mixed_groups"),
                stats["surrogate_gain"],
                flush=True,
            )
            del episodes


def evaluate(policy, spec, stage, pipes, protocol_id):
    base = copy.deepcopy(policy.state())
    results = {}
    for arm in ("base", *ARMS):
        if arm == "base":
            policy.restore(base)
        else:
            state = load(checkpoint(arm, 1))
            if (state["protocol"], state["arm"]) != (protocol_id, arm):
                raise ValueError("Evaluation checkpoint does not match protocol")
            policy.restore(state["policy"])
        path = OUT / f"{stage}-{arm}.json"
        identity = dict(arm=arm, protocol=protocol_id, signature=behavior_signature(policy))
        if not cache_matches(path, identity):
            collect(
                policy,
                spec[stage],
                pipes,
                False,
                False,
                path,
                check=True,
                fixed_lanes=True,
                terminal_goals=True,
            )
            write(path.with_suffix(".provenance.json"), identity)
        results[arm] = json.loads(path.read_text())
    summary = {
        f"{a}_vs_{b}": compare(results[a], results[b], stage)
        for a, b in (("ppo", "base"), ("grpo", "base"), ("grpo", "ppo"))
    }
    write(OUT / f"{stage}-summary.json", summary)
    if stage == "standard":
        from src.evaluation.libero_bench.VLANeXt_utils import get_vla_action

        row = demonstrations()[0]
        z = torch.zeros(1, 8, 7, device=policy.device)
        expected = policy.sample([row["obs"]], [row["label"]], z)[0].cpu()
        cfg = copy.deepcopy(policy.cfg)
        cfg.eval.meanflow_rl_checkpoint = str(checkpoint("grpo", 1))
        model = get_model(cfg)
        native = get_vla_action(
            cfg, model, model.processor, [row["obs"]], [row["label"]], initial_action_noise=z
        )
        actual = torch.as_tensor(native)
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        write(
            OUT / "checkpoint-parity.json",
            dict(max_action_difference=(expected - actual).abs().max().item()),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "challenge", "standard"))
    stage = parser.parse_args().stage
    if ("libero-plus" in Path(get_libero_path("bddl_files")).parts) != (stage != "standard"):
        raise ValueError("Wrong simulator distribution")
    OUT.mkdir(exist_ok=True, parents=True)
    spec = protocol()
    path = OUT / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != spec:
            raise ValueError("Existing run has a different protocol")
    else:
        write(path, spec)
    protocol_id = hashlib.sha256(path.read_bytes()).hexdigest()
    with rollout_workers(spec["workers"]) as pipes:
        set_seed_everywhere(spec["seed"])
        cfg = config("meanflow")
        policy = ChunkPolicy(cfg, get_model(cfg))
        if stage == "train":
            train(policy, spec, pipes, protocol_id)
        else:
            evaluate(policy, spec, stage, pipes, protocol_id)
            if stage == "standard" and (OUT / "challenge-summary.json").exists():
                from scripts.meanflow_grpo_report import main as report

                report()


if __name__ == "__main__":
    main()
