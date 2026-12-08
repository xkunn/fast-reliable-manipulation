"""Run a paired ReinFlow-PPO and AWR pilot. Execute from the repository root."""
import argparse
import copy
import hashlib
import json
import multiprocessing as mp
from contextlib import contextmanager
from pathlib import Path
import random
import re
import time
import traceback

import numpy as np
import torch
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from scripts.libero_rollout_utils import config, encode, receive
from scripts.meanflow_rl_cases import make_cases
from scripts.meanflow_rl_policy import ChunkPolicy, optimizers, train_round
from src.datasets.libero_act import LiberoAct, get_libero_action_stats
from src.evaluation.libero_bench.parallel_eval_utils import _denormalize_action, _make_eval_observation
from src.evaluation.libero_bench.robot_utils import get_model, set_seed_everywhere
from src.evaluation.libero_bench.VLANeXt_utils import get_vla_action


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def save(path, obj):
    temp = path.with_suffix(".part")
    torch.save(obj, temp)
    temp.replace(path)


def behavior_signature(policy):
    """Identify the sampling policy for cached rollouts, including its noise scale."""
    base = Path(policy.cfg.eval.finetuned_checkpoint).resolve()
    identity = hashlib.sha256(str((str(base), base.stat().st_size, base.stat().st_mtime_ns)).encode())
    modules = [policy.native_readout, policy.scale_head]
    delta = getattr(policy.model, "meanflow_rl_delta", None)
    if delta is not None and any(torch.count_nonzero(p).item() for p in delta.parameters()):
        modules.append(delta)
    for module in modules:
        for key, tensor in sorted(module.state_dict().items()):
            identity.update(key.encode())
            identity.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return identity.hexdigest()


def cache_matches(path, expected):
    stamp = path.with_suffix(".provenance.json")
    return path.exists() and stamp.exists() and json.loads(stamp.read_text()) == expected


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
            elif cmd == "goals":
                core = env.env
                reply = {" ".join(p): bool(core._eval_predicate(p)) for p in core.parsed_problem["goal_state"]}
            else:
                render = env.sim.render
                unused = np.zeros((256, 256, 3), dtype=np.uint8)
                intermediate = []
                try:
                    for j, action in enumerate(arg):
                        # Camera images are consumed only at a decision boundary.
                        env.sim.render = render if j == len(arg)-1 else lambda *a, **kw: unused
                        obs, _, done, _ = env.step(action)
                        intermediate.append(encode([obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"]]))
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
    state = {key: [] for key in ("image_history", "image_history_wrist", "replay_images", "action_history")}
    state.update(state_history=list(history[-7:]), history_action_pad=np.zeros(7, np.float32))
    obs = _make_eval_observation(raw, state, 256, True, .9, "image", "multi")
    return {key: obs[key] for key in ("full_image", "full_image_wrist", "state_history")}


def demos():
    # A bounded, deterministic subset of the original LIBERO-Long demonstration stream.
    ds = LiberoAct("datasets/libero_10/1.0.0", normalization_suite_name="libero_10", history_len=8,
                   future_len=8, input_modality="image", view_mode="multi", buffer_size=32, full_sequence=False,
                   sampling_rate=.025, emit_history_actions=False, allow_end_padding=False)
    rows = []
    counts = {}
    for s in ds:
        label = s["instruction"]
        if counts.get(label, 0) >= 12:
            continue
        counts[label] = counts.get(label, 0) + 1
        obs = dict(full_image=s["image"], full_image_wrist=s["image_wrist"],
                   state_history=list(s["proprioception"].numpy()))
        rows.append(dict(obs=obs, label=s["instruction"], action=s["future_actions"]))
        if len(rows) == 120:
            break
    assert len(counts) == 10 and set(counts.values()) == {12}
    return rows


def collect(policy, cases, pipes, explore, training, path, check=False, latency_inputs=None,
            terminal_goals=False, fixed_lanes=False):
    results, episodes = [], []
    signature = behavior_signature(policy) if training else None
    bddls = Path(get_libero_path("bddl_files")) / "libero_10"
    states = Path(get_libero_path("init_states")) / "libero_10"
    data = policy.model.train_config["data"]
    amin, amax = get_libero_action_stats(data.get("normalization_suite_name") or data["task_suite_name"],
                                        data.get("normalization_stats_version"))
    for offset in range(0, len(cases), len(pipes)):
        group = cases[offset:offset+len(pipes)]
        labels = []
        for p, case in zip(pipes, group):
            task = case["task"]
            labels.append(re.search(r"\(:language\s+([^()]*)\)", (bddls / (task+".bddl")).read_text()).group(1).strip())
            start = torch.load(states / (task+".pruned_init"), weights_only=False)[case["start"]]
            p.send(("reset", (str(bddls / (case["variant"]+".bddl")), start)))
        raw = [receive(p) for p in pipes[:len(group)]]
        hashes = [hashlib.sha256(o["agentview_image"].tobytes()+o["robot0_eye_in_hand_image"].tobytes()
                                 +o["robot0_eef_pos"].tobytes()).hexdigest() for o in raw]
        if latency_inputs is not None:
            latency_inputs.extend((o, label) for o, label in zip(raw, labels))
        hist = [[] for _ in group]
        records = [[] for _ in group]
        steps = [0 for _ in group]
        success = [False for _ in group]
        live = list(range(len(group)))
        fillers = [snapshot(o, []) for o in raw] if fixed_lanes else None
        def generators(delta):
            return [torch.Generator(device="cuda").manual_seed(c["seed"]+delta) for c in group]
        z_rng, eps_rng = generators(0), generators(10000019)
        while live:
            obs = [snapshot(raw[i], hist[i]) for i in live]
            lab = [labels[i] for i in live]
            z = torch.stack([torch.randn(8, 7, device="cuda", generator=z_rng[i]) for i in live])
            eps = torch.stack([torch.randn(8, 7, device="cuda", generator=eps_rng[i]) for i in live]) if explore else None
            if fixed_lanes and len(live) != len(group):
                # Preserve batch shape, lane order and prompt padding as peers terminate.
                padded_obs = list(fillers)
                for i, observation in zip(live, obs):
                    padded_obs[i] = observation
                padded_z = z.new_zeros((len(group), *z.shape[1:]))
                padded_z[live] = z
                padded_eps = None
                if eps is not None:
                    padded_eps = torch.zeros_like(padded_z)
                    padded_eps[live] = eps
                a, f, ins, lp = policy.sample(padded_obs, labels, padded_z, padded_eps, capture=training or check)
                action, features = a[live], f[live]
                inputs, logp = [h[live] for h in ins], None if lp is None else lp[live]
            else:
                action, features, inputs, logp = policy.sample(obs, lab, z, eps, capture=training or check)
            if check:
                native = get_vla_action(policy.cfg, policy.model, policy.model.processor, obs, lab, initial_action_noise=z)
                replay = policy.replay_mean(z, inputs[0]).detach()
                error = (replay - torch.from_numpy(native).cuda()).abs().max().item()
                mean_with_noise_removed = action if eps is None else action - policy.scale(features).detach() * eps
                if error > 1e-5 or (replay-mean_with_noise_removed).abs().max().item() > 1e-5:
                    raise RuntimeError(f"Native/collector/replay mean mismatch: {error}")
                check = False
            if not torch.isfinite(action).all():
                raise RuntimeError("Nonfinite rollout action")
            for ix, i in enumerate(live):
                plan = action[ix].cpu()
                pipes[i].send(("step", np.stack([_denormalize_action(a, amin, amax) for a in plan.numpy()])))
                if training:
                    records[i].append(dict(obs=obs[ix], label=lab[ix], latent=z[ix].cpu(),
                                           action=plan, features=features[ix].cpu(),
                                           readout_input=inputs[0][ix].cpu(), logp=logp[ix].cpu(),
                                           time_left=(520-steps[i])/520))
                    if len(inputs) > 1:
                        records[i][-1]["base_endpoint"] = inputs[1][ix].cpu()
                        records[i][-1]["collector_batch_size"] = len(group) if fixed_lanes else len(live)
                    if len(records[i]) == 1:
                        records[i][0]["behavior_signature"] = signature
            pending = []
            for i in live:
                raw[i], positions, done = receive(pipes[i])
                if training:
                    records[i][-1]["executed"] = len(positions)
                # The next snapshot appends the last new robot state itself.
                hist[i] = (obs[live.index(i)]["state_history"] + positions[:-1])[-7:]
                steps[i] += len(positions)
                success[i] = done
                if not done and steps[i] < 520:
                    pending.append(i)
            live = pending
        if terminal_goals:
            for p in pipes[:len(group)]:
                p.send(("goals", None))
        for i, case in enumerate(group):
            assert success[i] or steps[i] == 520
            if training:
                records[i][0]["rollout_context"] = (case["task"], case["variant"], case["start"])
                records[i][0]["start_hash"] = hashes[i]
                records[i][0]["rollout_seed"] = case["seed"]
            for r in records[i]:
                r["success"] = success[i]
            episodes.append(records[i])
            result = dict(case, steps=steps[i], success=success[i], start_hash=hashes[i])
            if terminal_goals:
                result["goals"] = receive(pipes[i])
                if not result["goals"] or all(result["goals"].values()) != success[i]:
                    raise ValueError("Terminal predicates disagree with simulator success")
            results.append(result)
        print(path.name, len(results), len(cases), sum(r["success"] for r in results), flush=True)
    write(path, results)
    return episodes


def timing(policy, samples, explore):
    from scripts.benchmark_latency import summarize
    times = []
    rng = torch.Generator(device="cuda").manual_seed(711)
    for i in range(48):
        raw, label = samples[(i*7) % len(samples)]
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        obs = snapshot(raw, [])
        z = torch.randn(1, 8, 7, device="cuda", generator=rng)
        if explore:
            noise = torch.randn(1, 8, 7, device="cuda", generator=rng)
            action = policy.sample([obs], [label], z, noise)[0].cpu().numpy()
        else:
            action = get_vla_action(policy.cfg, policy.model, policy.model.processor, [obs], [label], initial_action_noise=z)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter_ns()-start)/1e6
        assert action.shape == (1, 8, 7)
        if i >= 8:
            times.append({"raw_observation_to_chunk_ms": elapsed})
    return dict(summarize(times), measured=len(times), warmup=8, device=torch.cuda.get_device_name())


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "challenge", "standard"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--fixed-eval-batches", action="store_true",
                        help="Keep each evaluation episode in its original batch slot when peers finish")
    args = parser.parse_args()
    if args.fixed_eval_batches and args.stage == "train":
        parser.error("--fixed-eval-batches applies to challenge and standard evaluations")
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    splits = make_cases(Path.cwd().parent)
    if (out/"splits.json").exists():
        assert json.loads((out/"splits.json").read_text()) == splits
    else:
        write(out/"splits.json", splits)
    suite_path = Path(get_libero_path("bddl_files")).resolve()
    assert ("libero-plus" in suite_path.parts) == (args.stage != "standard")
    with rollout_workers(args.workers) as pipes:
        set_seed_everywhere(7123)
        cfg = config("meanflow")
        policy = ChunkPolicy(cfg, get_model(cfg))
        base = copy.deepcopy(policy.state())
        if args.stage == "train":
            recipe_path = out / "training-recipe.json"
            recipe = {"ppo": "residual-command-ppo-v1", "awr": "masked-meanflow-v1",
                      "base_checkpoint": str(Path(cfg.eval.finetuned_checkpoint).resolve())}
            if recipe_path.exists():
                if json.loads(recipe_path.read_text()) != recipe:
                    raise ValueError("Training recipe differs from the existing run; use a fresh output directory")
            elif any(out.glob("*-round*.pt")):
                raise ValueError("Existing round files predate this recipe; use a fresh training output directory")
            else:
                write(recipe_path, recipe)
            if not (out/"demos-balanced.pt").exists():
                save(out/"demos-balanced.pt", demos())
            demonstrations = load(out/"demos-balanced.pt")
            print("Demonstration chunks", len(demonstrations), flush=True)
            for arm in ("ppo","awr"):
                policy.restore(base)
                if arm == "ppo":
                    policy.enable_residual()
                opt = optimizers(policy)
                for rd in range(3):
                    cp = out/f"{arm}-round{rd}.pt"
                    if cp.exists():
                        state = load(cp)
                        if (state.get("recipe"), state["arm"], state["round"]) != (recipe[arm], arm, rd):
                            raise ValueError(f"Unexpected training checkpoint {cp}")
                        policy.restore(state["policy"])
                        for optimizer, saved in zip(opt, state["opt"]):
                            optimizer.load_state_dict(saved)
                        continue
                    set_seed_everywhere(7200 + rd)
                    # Both arms share identical first-round collector data and compute fresh rollouts thereafter.
                    prefix = "shared" if rd == 0 else arm
                    roll = out/f"{prefix}-round{rd}-chunks.pt"
                    identity = dict(policy=behavior_signature(policy), cases=splits[f"round{rd}"], explore=True,
                                    workers=args.workers)
                    if not cache_matches(roll, identity):
                        batch = collect(policy, splits[f"round{rd}"], pipes, True, True,
                                        out/f"{prefix}-round{rd}-episodes.json", check=True)
                        save(roll, batch)
                        write(roll.with_suffix(".provenance.json"), identity)
                    else:
                        batch = load(roll)
                    stats = train_round(policy, batch, demonstrations, arm, rd, opt)
                    write(out/f"{arm}-round{rd}-training.json", stats)
                    save(cp, {"policy":policy.state(), "opt":[o.state_dict() for o in opt],
                              "base_checkpoint":cfg.eval.finetuned_checkpoint, "arm":arm, "round":rd, "recipe":recipe[arm]})
                    print(arm, rd, "updated", stats["updates"], flush=True)
                    del batch
        else:
            for name, arm, explore in (("baseline",None,False), ("baseline-noise",None,True),
                                       ("ppo","ppo",False), ("awr","awr",False), ("ppo-noise","ppo",True)):
                dest = out/f"{args.stage}-{name}.json"
                lat = out/f"latency-{name}.json"
                policy.restore(base if arm is None else load(out/f"{arm}-round2.pt")["policy"])
                identity = dict(policy=behavior_signature(policy), cases=splits[args.stage], explore=explore,
                                workers=args.workers, fixed_eval_batches=args.fixed_eval_batches)
                if cache_matches(dest, identity) and (args.stage != "standard" or lat.exists()):
                    continue
                samples = []
                collect(policy, splits[args.stage], pipes, explore, False, dest, check=True,
                        latency_inputs=samples if args.stage=="standard" else None,
                        fixed_lanes=args.fixed_eval_batches)
                if samples:
                    write(lat, timing(policy, samples, explore))
                write(dest.with_suffix(".provenance.json"), identity)


if __name__ == "__main__":
    main()
