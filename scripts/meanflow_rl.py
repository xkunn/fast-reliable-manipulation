"""Train task-relative PPO and same-start GRPO on the one-step LIBERO-Long policy."""

import copy
import fcntl
import hashlib
import json
import multiprocessing as mp
from contextlib import contextmanager
from pathlib import Path
import random
import re
import traceback
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from scripts.meanflow_rl_policy import (
    ChunkPolicy,
    actor_optimizer,
    behavior_signature,
    guarded_ppo_round,
)
from src.evaluation.libero_bench.libero_utils import quat2axisangle
from src.datasets.libero_act import LiberoAct, get_libero_action_stats
from src.evaluation.libero_bench.parallel_eval_utils import _denormalize_action, _make_eval_observation
from src.evaluation.libero_bench.robot_utils import get_model, set_seed_everywhere
from src.evaluation.libero_bench.VLANeXt_utils import get_vla_action


def receive(pipe):
    tag, value = pipe.recv()
    if tag != "ok":
        raise RuntimeError(value)
    return value


def encode(positions):
    pos, quat, fingers = positions
    return np.r_[pos, quat2axisangle(quat), np.clip(1 - np.mean(np.abs(fingers)) / 0.04, 0.0, 1.0)]


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def save(path, obj):
    temp = path.with_suffix(".part")
    torch.save(obj, temp)
    temp.replace(path)


def worker(pipe):
    env = None
    try:
        while True:
            msg = pipe.recv()
            if msg is None:
                break
            cmd, arg = msg
            if cmd == "reset":
                if env is not None:
                    env.close()
                bddl, state = arg
                np.random.seed(0)
                random.seed(0)
                env = OffScreenRenderEnv(bddl_file_name=bddl, camera_widths=256, camera_heights=256)
                env.seed(0)
                env.reset()
                obs = env.set_init_state(state)
                for _ in range(10):
                    obs, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                    assert not done
                reply = obs
            else:
                render = env.sim.render
                unused = np.zeros((256, 256, 3), dtype=np.uint8)
                intermediate = []
                try:
                    for j, action in enumerate(arg):
                        # Camera images are consumed only at a decision boundary.
                        env.sim.render = render if j == len(arg) - 1 else lambda *a, **kw: unused
                        obs, _, done, _ = env.step(action)
                        intermediate.append(
                            encode(
                                [
                                    obs["robot0_eef_pos"],
                                    obs["robot0_eef_quat"],
                                    obs["robot0_gripper_qpos"],
                                ]
                            )
                        )
                        if done:
                            break
                finally:
                    env.sim.render = render
                reply = obs, intermediate, bool(done)
            pipe.send(("ok", reply))
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        if env is not None:
            env.close()
        pipe.close()


@contextmanager
def rollout_workers(count):
    if count < 1:
        raise ValueError("At least one simulator worker is required")
    pipes, processes = [], []
    try:
        for _ in range(count):
            parent, child = mp.Pipe()
            proc = mp.get_context("fork").Process(target=worker, args=(child,), daemon=True)
            proc.start()
            child.close()
            pipes.append(parent)
            processes.append(proc)
        yield pipes
    finally:
        for pipe in pipes:
            try:
                pipe.send(None)
            except (EOFError, BrokenPipeError):
                pass
            pipe.close()
        for proc in processes:
            proc.join(3)
            if proc.is_alive():
                proc.terminate()
                proc.join(3)


def snapshot(raw, history):
    state = {
        key: [] for key in ("image_history", "image_history_wrist", "replay_images", "action_history")
    }
    state.update(state_history=list(history[-7:]), history_action_pad=np.zeros(7, np.float32))
    obs = _make_eval_observation(raw, state, 256, True, 0.9, "image", "multi")
    return {key: obs[key] for key in ("full_image", "full_image_wrist", "state_history")}


def collect_demonstrations():
    # A bounded, deterministic subset of the original LIBERO-Long demonstration stream.
    ds = LiberoAct(
        "datasets/libero_10/1.0.0",
        normalization_suite_name="libero_10",
        history_len=8,
        future_len=8,
        input_modality="image",
        view_mode="multi",
        buffer_size=32,
        full_sequence=False,
        sampling_rate=0.025,
        emit_history_actions=False,
        allow_end_padding=False,
    )
    rows = []
    counts = {}
    for s in ds:
        label = s["instruction"]
        if counts.get(label, 0) >= 12:
            continue
        counts[label] = counts.get(label, 0) + 1
        obs = dict(
            full_image=s["image"],
            full_image_wrist=s["image_wrist"],
            state_history=list(s["proprioception"].numpy()),
        )
        rows.append(dict(obs=obs, label=s["instruction"], action=s["future_actions"]))
        if len(rows) == 120:
            break
    assert len(counts) == 10 and set(counts.values()) == {12}
    return rows


def collect(policy, cases, pipes):
    check = True
    episodes = []
    signature = behavior_signature(policy)
    bddls = Path(get_libero_path("bddl_files")) / "libero_10"
    states = Path(get_libero_path("init_states")) / "libero_10"
    data = policy.model.train_config["data"]
    amin, amax = get_libero_action_stats(
        data.get("normalization_suite_name") or data["task_suite_name"],
        data.get("normalization_stats_version"),
    )
    for offset in range(0, len(cases), len(pipes)):
        group = cases[offset : offset + len(pipes)]
        labels = []
        for p, case in zip(pipes, group):
            task = case["task"]
            labels.append(
                re.search(r"\(:language\s+([^()]*)\)", (bddls / (task + ".bddl")).read_text())
                .group(1)
                .strip()
            )
            start = torch.load(states / (task + ".pruned_init"), weights_only=False)[case["start"]]
            p.send(("reset", (str(bddls / (case["variant"] + ".bddl")), start)))
        raw = [receive(p) for p in pipes[: len(group)]]
        hashes = [
            hashlib.sha256(
                o["agentview_image"].tobytes()
                + o["robot0_eye_in_hand_image"].tobytes()
                + o["robot0_eef_pos"].tobytes()
            ).hexdigest()
            for o in raw
        ]
        hist = [[] for _ in group]
        records = [[] for _ in group]
        steps = [0 for _ in group]
        success = [False for _ in group]
        live = list(range(len(group)))
        fillers = [snapshot(o, []) for o in raw]

        def generators(delta):
            return [torch.Generator(device="cuda").manual_seed(c["seed"] + delta) for c in group]

        z_rng, eps_rng = generators(0), generators(10000019)
        while live:
            obs = [snapshot(raw[i], hist[i]) for i in live]
            lab = [labels[i] for i in live]
            z = torch.stack([torch.randn(8, 7, device="cuda", generator=z_rng[i]) for i in live])
            eps = torch.stack([torch.randn(8, 7, device="cuda", generator=eps_rng[i]) for i in live])
            if len(live) != len(group):
                # Preserve batch shape, lane order and prompt padding as peers terminate.
                padded_obs = list(fillers)
                for i, observation in zip(live, obs):
                    padded_obs[i] = observation
                padded_z = z.new_zeros((len(group), *z.shape[1:]))
                padded_z[live] = z
                padded_eps = torch.zeros_like(padded_z)
                padded_eps[live] = eps
                a, f, ins, lp = policy.sample(padded_obs, labels, padded_z, padded_eps, capture=True)
                action, features = a[live], f[live]
                inputs, logp = [h[live] for h in ins], lp[live]
            else:
                action, features, inputs, logp = policy.sample(obs, lab, z, eps, capture=True)
            if check:
                native = get_vla_action(
                    policy.cfg, policy.model, policy.model.processor, obs, lab, initial_action_noise=z
                )
                replay = policy.replay_mean(z, inputs[0]).detach()
                error = (replay - torch.from_numpy(native).cuda()).abs().max().item()
                mean_with_noise_removed = action - policy.scale(features).detach() * eps
                if error > 1e-5 or (replay - mean_with_noise_removed).abs().max().item() > 1e-5:
                    raise RuntimeError(f"Native/collector/replay mean mismatch: {error}")
                check = False
            if not torch.isfinite(action).all():
                raise RuntimeError("Nonfinite rollout action")
            for ix, i in enumerate(live):
                plan = action[ix].cpu()
                pipes[i].send(
                    ("step", np.stack([_denormalize_action(a, amin, amax) for a in plan.numpy()]))
                )
                records[i].append(
                    dict(
                        obs=obs[ix],
                        label=lab[ix],
                        latent=z[ix].cpu(),
                        action=plan,
                        features=features[ix].cpu(),
                        readout_input=inputs[0][ix].cpu(),
                        logp=logp[ix].cpu(),
                    )
                )
                records[i][-1]["base_endpoint"] = inputs[1][ix].cpu()
                records[i][-1]["collector_batch_size"] = len(group)
                if len(records[i]) == 1:
                    records[i][0]["behavior_signature"] = signature
            pending = []
            for i in live:
                raw[i], positions, done = receive(pipes[i])
                records[i][-1]["executed"] = len(positions)
                # The next snapshot appends the last new robot state itself.
                hist[i] = (obs[live.index(i)]["state_history"] + positions[:-1])[-7:]
                steps[i] += len(positions)
                success[i] = done
                if not done and steps[i] < 520:
                    pending.append(i)
            live = pending
        for i, case in enumerate(group):
            assert success[i] or steps[i] == 520
            records[i][0]["rollout_context"] = (case["task"], case["variant"], case["start"])
            records[i][0]["start_hash"] = hashes[i]
            records[i][0]["rollout_seed"] = case["seed"]
            for r in records[i]:
                r["success"] = success[i]
            episodes.append(records[i])
        print(f"Collected {len(episodes)}/{len(cases)} episodes", flush=True)
    return episodes


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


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
            optimizer = actor_optimizer(policy)
            if previous:
                optimizer.load_state_dict(previous["actor_optimizer"])
            if round_index or shared is None:
                episodes = collect(policy, cases, pipes)
                if not round_index:
                    shared = episodes
            else:
                episodes = shared
            set_seed_everywhere(spec["seed"] + round_index)
            stats = guarded_ppo_round(
                policy,
                episodes,
                demos,
                round_index,
                optimizer,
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
                    actor_optimizer=optimizer.state_dict(),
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


def main():
    if "libero-plus" not in Path(get_libero_path("bddl_files")).resolve().parts:
        raise ValueError("Training requires the LIBERO-Plus simulator and its task assets")
    OUT.mkdir(exist_ok=True, parents=True)
    spec = protocol()
    path = OUT / "protocol.json"
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            if json.loads(path.read_text()) != spec:
                raise ValueError("Existing run has a different protocol")
        else:
            write(path, spec)
        protocol_id = hashlib.sha256(path.read_bytes()).hexdigest()
        with rollout_workers(spec["workers"]) as pipes:
            set_seed_everywhere(spec["seed"])
            settings = yaml.safe_load(Path("config/libero_long_mean_flow_eval.yaml").read_text())
            cfg = SimpleNamespace(
                model=SimpleNamespace(**settings["model"]), eval=SimpleNamespace(**settings["eval"])
            )
            cfg.eval.finetuned_checkpoint = "checkpoints/meanflow-long-2000.pt"
            train(ChunkPolicy(cfg, get_model(cfg)), spec, pipes, protocol_id)


if __name__ == "__main__":
    main()
