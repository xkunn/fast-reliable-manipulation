"""Matched diagnostic experiments for the terminal readout of the LIBERO MeanFlow policy."""

import argparse
import copy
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
    rollout_workers,
    save,
    set_seed_everywhere,
    write,
)
from scripts.meanflow_rl_audit import OUT as AUDIT, PILOT, digest, fixed_cases
from scripts.meanflow_rl_policy import ChunkPolicy, log_probability, optimizers, train_round
from scripts.meanflow_rl_report import compare
from src.evaluation.libero_bench.VLANeXt_utils import get_vla_action
from src.models.modules.mean_flow import readout_correction

OUT = Path("outputs/reinflow-diagnosis")
TWO = "two-step-endpoint-residual-v1"


class TwoStepEndpoint(ChunkPolicy):
    """Change only the frozen sampler depth. Learn the same terminal correction and noise."""

    def replay_mean(self, latent, cached):
        width = self.native_readout.out_features
        base, hidden = cached[..., :width], cached[..., width:]
        delta = getattr(self.model, "meanflow_rl_delta", None)
        return base if delta is None else base - readout_correction(delta, hidden)

    @torch.no_grad()
    def sample(self, obs, labels, latent, jitter=None, capture=False):
        field, features = self.condition(obs, labels)
        t = torch.ones(len(obs), device=self.device)
        half = 0.5 * t
        x = latent.to(self.model.lmm.dtype).float()
        with torch.autocast("cuda", torch.bfloat16):
            v, _ = field(x, half, t, return_base_features=True)
            mid = x - 0.5 * v.float()
            v, h = field(mid, t * 0, half, return_base_features=True)
            base = (mid - 0.5 * v.float()).to(self.model.lmm.dtype).float()
        cached = torch.cat((base, h.float()), -1)
        mean = self.replay_mean(latent, cached)
        if getattr(self, "check_native", True):
            delta = getattr(self.model, "meanflow_rl_delta", None)
            self.model.meanflow_rl_delta = None
            self.model.num_inference_timesteps = 2
            try:
                native = get_vla_action(
                    self.cfg, self.model, self.model.processor, obs, labels, initial_action_noise=latent
                )
            finally:
                self.model.meanflow_rl_delta = delta
                self.model.num_inference_timesteps = 1
            torch.testing.assert_close(base, torch.as_tensor(native, device=self.device), atol=0, rtol=0)
            self.check_native = False
        inputs = [cached] if capture else []
        if jitter is None:
            return mean, features, inputs, None
        scale = self.scale(features)
        action = mean + scale * jitter
        return action, features, inputs, log_probability(action, mean, scale)


def read(path):
    return json.loads(path.read_text())


def protocol():
    old = fixed_cases()
    splits = read(PILOT / "splits.json")
    rng = np.random.default_rng(172901)

    def fresh(cases, stride, starts):
        return [
            dict(case, start=i, seed=int(rng.integers(2**30))) for case in cases[::stride] for i in starts
        ]

    # Replace the second start of four variants per family with nominal rollouts.
    replace_ids = [1, 5, 9, 13, 17, 21, 25, 29]
    mixed = list(old["online"])
    nominal_tasks = splits["standard"][::2]
    target = [c for c in nominal_tasks if any(k in c["task"] for k in ("both_moka", "microwave"))]
    others = [c for c in nominal_tasks if c not in target]
    nominal = fresh(target + [others[0], others[-1]], 1, [7, 23])
    for i, c in zip(replace_ids, nominal, strict=True):
        mixed[i] = c
    return dict(
        first=splits["round0"],
        second=old["online"],
        mixed=mixed,
        challenge=fresh(old["challenge"], 4, [3, 13, 29, 43]),
        standard=fresh(old["standard"], 2, [13, 43]),
        arms=["one-base", "one-rl", "two-base", "two-rl", "one-mixed"],
        exploration="training only",
        update_seed=[7200, 7201],
        two_step_recipe=TWO,
        one_source=digest(AUDIT / "residual2.pt"),
        shared_round_one=digest(AUDIT / "residual1.pt"),
    )


def training(policy, spec, arm, pipes):
    mixed = arm == "one-mixed"
    fixed = arm == "one-fixed"
    policy.enable_residual()
    if fixed:
        policy.scale_head.requires_grad_(False)
    initial_scale = copy.deepcopy(policy.scale_head.state_dict())
    recipe = {
        "one-mixed": "residual-command-ppo-v1",
        "one-fixed": "fixed-scale-endpoint-v1",
        "two-rl": TWO,
    }[arm]
    opts = optimizers(policy)
    demo = load(PILOT / "demos-balanced.pt")
    for rd in (0, 1):
        cp = AUDIT / "residual1.pt" if mixed and rd == 0 else OUT / f"{arm}-r{rd+1}.pt"
        if cp.exists():
            state = load(cp)
            assert state["recipe"] == recipe
            policy.restore(state["policy"])
            for opt, saved in zip(opts, state["opt"], strict=True):
                opt.load_state_dict(saved)
            continue
        cases = spec["mixed" if mixed else ("second" if rd else "first")]
        set_seed_everywhere(7200 + rd)
        if fixed and rd == 0:
            episodes = load(PILOT / "shared-round0-chunks.pt")
        else:
            episodes = collect(
                policy,
                cases,
                pipes,
                True,
                True,
                OUT / f"{arm}-r{rd+1}-rollouts.json",
                check=not isinstance(policy, TwoStepEndpoint),
            )
        set_seed_everywhere(7200 + rd)
        stats = train_round(policy, episodes, demo, "ppo", rd, opts)
        if fixed:
            for key, value in policy.scale_head.state_dict().items():
                torch.testing.assert_close(value, initial_scale[key], rtol=0, atol=0)
        write(OUT / f"{arm}-r{rd+1}-training.json", stats)
        save(
            cp,
            dict(
                recipe=recipe,
                policy=policy.state(),
                opt=[o.state_dict() for o in opts],
                round=rd,
            ),
        )
        print(arm, rd, stats["updates"], stats["surrogate_gain"], flush=True)


def run(stage, pipes, fixed_scale, fixed_lanes, previous):
    spec = protocol()
    if (OUT / "protocol.json").exists():
        assert read(OUT / "protocol.json") == spec
    else:
        write(OUT / "protocol.json", spec)
    if previous:
        if not fixed_scale or stage == "train":
            raise ValueError("Historical comparison evaluates the fixed-scale checkpoint")
        spec[stage] = fixed_cases()[stage]
        write(OUT / f"{stage}-previous-protocol.json", dict(arm="one-fixed", cases=spec[stage]))
    elif fixed_scale:
        write(OUT / "fixed-scale-protocol.json", dict(arm="one-fixed", parent=spec, frozen="scale_head"))
    if fixed_lanes:
        if stage == "train":
            raise ValueError("Fixed-lane control uses existing checkpoints")
        write(OUT / "fixed-lanes-protocol.json", dict(arms=["one-base", "one-rl"], parent=spec))
    assert ("libero-plus" in Path(get_libero_path("bddl_files")).parts) == (stage != "standard")
    set_seed_everywhere(7123)
    cfg = config("meanflow")
    model = get_model(cfg)
    one = ChunkPolicy(cfg, model)
    two = TwoStepEndpoint(cfg, model)
    base = copy.deepcopy(one.state())
    if stage == "train":
        for policy, arm in ([(one, "one-fixed")] if fixed_scale else [(two, "two-rl"), (one, "one-mixed")]):
            policy.restore(base)
            training(policy, spec, arm, pipes)
        return
    rows = {}
    arms = ["one-fixed"] if fixed_scale else spec["arms"]
    for arm in (["one-base", "one-rl"] if fixed_lanes else arms):
        policy = two if arm.startswith("two") else one
        cp = {
            "one-rl": AUDIT / "residual2.pt",
            "two-rl": OUT / "two-rl-r2.pt",
            "one-mixed": OUT / "one-mixed-r2.pt",
            "one-fixed": OUT / "one-fixed-r2.pt",
        }.get(arm)
        policy.restore(load(cp)["policy"] if cp else base)
        suffix = "-previous" if previous else ("-lanes" if fixed_lanes else "")
        path = OUT / f"{stage}-{arm}{suffix}.json"
        stamp = path.with_suffix(".provenance.json")
        identity = dict(
            cases=spec[stage],
            arm=arm,
            checkpoint=digest(cp) if cp else cfg.eval.finetuned_checkpoint,
            terminal_goals=True,
        )
        if fixed_lanes:
            identity["fixed_lanes"] = True
        if not (path.exists() and stamp.exists() and read(stamp) == identity):
            if policy is two:
                policy.check_native = True
            collect(
                policy,
                spec[stage],
                pipes,
                False,
                False,
                path,
                check=policy is one,
                terminal_goals=True,
                fixed_lanes=fixed_lanes,
            )
            write(stamp, identity)
        rows[arm] = read(path)
    if fixed_scale or fixed_lanes:
        return
    contrasts = [
        ("one-rl", "one-base"),
        ("two-rl", "two-base"),
        ("one-mixed", "one-base"),
        ("one-mixed", "one-rl"),
        ("two-base", "one-base"),
    ]
    write(
        OUT / f"{stage}-summary.json",
        {f"{a}_vs_{b}": compare(rows[a], rows[b], stage) for a, b in contrasts},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "challenge", "standard"))
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--fixed-scale", action="store_true")
    controls.add_argument("--fixed-lanes", action="store_true")
    parser.add_argument("--previous", action="store_true")
    args = parser.parse_args()
    stage = args.stage
    OUT.mkdir(exist_ok=True, parents=True)
    with rollout_workers(10 if stage == "standard" else 12) as pipes:
        run(stage, pipes, args.fixed_scale, args.fixed_lanes, args.previous)
