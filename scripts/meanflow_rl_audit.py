"""Validate PPO repair on fixed, paired challenge cases and fresh nominal starts."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from libero.libero import get_libero_path
from scripts.meanflow_rl import (
    collect,
    config,
    get_model,
    load,
    save,
    set_seed_everywhere,
    rollout_workers,
    write,
)
from scripts.meanflow_rl_policy import ChunkPolicy, optimizers, train_round
from src.models.modules.mean_flow import one_step_endpoint
from scripts.meanflow_rl_report import compare

OUT = Path("outputs/reinflow-audit")
PILOT = Path("outputs/reinflow-pilot")
ARMS = ("original", "legacy", "guarded1", "guarded2")


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def fixed_cases():
    reserved = json.loads(Path("outputs/reinflow-lr-sweep/protocol.json").read_text())["cases"]
    original = json.loads((PILOT / "splits.json").read_text())
    rng = np.random.default_rng(90217)
    standard = [
        dict(case, start=start, seed=int(rng.integers(2**30)))
        for case in original["standard"][::2]
        for start in (15, 41)
    ]
    return dict(challenge=reserved["confirmation"], standard=standard, online=reserved["expansion"])


def audit_buffer(policy, episodes):
    decisions = [r for ep in episodes for r in ep]

    def stack(key):
        return torch.stack([r[key] for r in decisions]).cuda()

    with torch.no_grad():
        features, actions, latent, h = map(stack, ("features", "action", "latent", "readout_input"))
        mean, sd = policy.replay_mean(latent, h), policy.scale(features)
        full = torch.distributions.Normal(mean, sd).log_prob(actions).sum((-1, -2))
        with torch.autocast("cuda", torch.bfloat16):
            wide_mu = one_step_endpoint(latent, policy.native_readout(h), policy.model.lmm.dtype)
        wide_logp = torch.distributions.Normal(wide_mu, sd).log_prob(actions).sum((-1, -2))
        value = policy.value(features, torch.tensor([r["time_left"] for r in decisions], device="cuda"))
        # The old GAE estimator used this value model before it had seen any rollout.
        offset = 0
        last = []
        first = []
        for ep in episodes:
            next_v = carry = 0.0
            for t in reversed(range(len(ep))):
                v = value[offset + t].item()
                reward = float(ep[-1]["success"]) if t == len(ep) - 1 else 0.0
                carry = reward + next_v - v + 0.95 * carry
                if t == len(ep) - 1:
                    last.append(carry)
                next_v = v
            first.append(carry)
            offset += len(ep)
        return dict(
            chunks=len(decisions),
            ticks=sum(r["executed"] for r in decisions),
            gripper_abs_over_point2=(actions[..., 6].abs() > 0.2).float().mean().item(),
            near_deterministic_grip=(mean[..., 6].abs() / sd[..., 6] > 5).float().mean().item(),
            wide_gemm_logp_max_error=(wide_logp - stack("logp")).abs().max().item(),
            wide_gemm_changed_chunks=(wide_mu != mean).flatten(1).any(1).sum().item(),
            raw_behavior_logp_max_error=(full - stack("logp")).abs().max().item(),
            unused_terminal_ticks=sum(8 - ep[-1]["executed"] for ep in episodes),
            initial_critic_brier=(
                value - torch.tensor([float(r["success"]) for r in decisions], device="cuda")
            )
            .square()
            .mean()
            .item(),
            early_gae_mean_abs=float(np.mean(np.abs(first))),
            terminal_gae_mean_abs=float(np.mean(np.abs(last))),
        )


def run(stage, pipes):
    cases = fixed_cases()
    protocol = dict(
        cases=cases,
        arms=list(ARMS),
        explore=True,
        seed=7200,
        max_round_kl=0.05,
        max_command_clip=0.25,
        checkpoint_selection=False,
    )
    if (OUT / "protocol.json").exists():
        assert json.loads((OUT / "protocol.json").read_text()) == protocol
    else:
        write(OUT / "protocol.json", protocol)
    assert ("libero-plus" in Path(get_libero_path("bddl_files")).parts) == (stage != "standard")
    set_seed_everywhere(7123)
    cfg = config("meanflow")
    policy = ChunkPolicy(cfg, get_model(cfg))
    base = copy.deepcopy(policy.state())
    if stage == "challenge":
        demos = load(PILOT / "demos-balanced.pt")
        episodes = load(PILOT / "shared-round0-chunks.pt")
        write(OUT / "buffer-audit.json", audit_buffer(policy, episodes))
        opts = optimizers(policy)
        for rd in (0, 1):
            name = f"guarded{rd+1}"
            path = OUT / f"{name}.pt"
            if path.exists():
                state = load(path)
                if state["recipe"] != "command-ppo-v1":
                    raise ValueError("Unexpected checkpoint recipe")
                policy.restore(state["policy"])
                for opt, saved in zip(opts, state["opt"], strict=True):
                    opt.load_state_dict(saved)
                continue
            if rd:
                episodes = collect(
                    policy, cases["online"], pipes, True, True, OUT / "online-episodes.json", check=True
                )
                save(OUT / "online-chunks.pt", episodes)
            set_seed_everywhere(7200 + rd)
            stats = train_round(policy, episodes, demos, "ppo", rd, opts)
            write(OUT / f"{name}-training.json", stats)
            save(
                path,
                dict(
                    policy=policy.state(),
                    opt=[o.state_dict() for o in opts],
                    round=rd,
                    recipe=stats["recipe"],
                    base_checkpoint=cfg.eval.finetuned_checkpoint,
                    arm="ppo",
                ),
            )
            print(name, stats, flush=True)
    rows = {}
    for arm in ARMS:
        ckpt = PILOT / "ppo-round0.pt" if arm == "legacy" else OUT / f"{arm}.pt"
        policy.restore(base if arm == "original" else load(ckpt)["policy"])
        path = OUT / f"{stage}-{arm}.json"
        stamp = path.with_suffix(".provenance.json")
        identity = dict(
            cases=cases[stage],
            explore=True,
            arm=arm,
            checkpoint=digest(ckpt) if arm != "original" else cfg.eval.finetuned_checkpoint,
        )
        if not (path.exists() and stamp.exists() and json.loads(stamp.read_text()) == identity):
            collect(policy, cases[stage], pipes, True, False, path, check=True)
            write(stamp, identity)
        rows[arm] = json.loads(path.read_text())
        assert [{k: r[k] for k in c} for r, c in zip(rows[arm], cases[stage], strict=True)] == cases[stage]
        assert all(r["success"] or r["steps"] == 520 for r in rows[arm])
    result = {a: compare(rows[a], rows["original"], stage) for a in ARMS}
    result["guarded1_vs_legacy"] = compare(rows["guarded1"], rows["legacy"], stage)
    result["guarded2_vs_guarded1"] = compare(rows["guarded2"], rows["guarded1"], stage)
    write(OUT / f"{stage}-summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("challenge", "standard"))
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True, parents=True)
    with rollout_workers(12 if stage == "challenge" else 10) as pipes:
        run(stage, pipes)
