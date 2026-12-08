"""Isolate the FP32 readout correction with the same reserved cases as the PPO audit."""

import argparse
import copy
import json
from pathlib import Path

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
from scripts.meanflow_rl_audit import OUT, PILOT, fixed_cases, digest
from scripts.meanflow_rl_policy import ChunkPolicy, optimizers, train_round
from scripts.meanflow_ppo import command_logp, outcome_advantages
from scripts.meanflow_rl_report import compare
from src.evaluation.libero_bench.VLANeXt_utils import get_vla_action


def verify_supervision(policy, episodes):
    row = next(ep[-1] for ep in episodes if ep[-1]["executed"] < 8)
    modified = dict(row, action=row["action"].clone())
    modified["action"][row["executed"] :] += 10.0
    values = []
    grads = []
    for sample in (row, modified):
        set_seed_everywhere(1431)
        loss = policy.supervised([sample])
        (grad,) = torch.autograd.grad(loss, policy.readout.weight)
        values.append(loss.item())
        grads.append(grad.detach())
    difference = (grads[0] - grads[1]).abs().max().item()
    assert values[0] == values[1] and difference == 0.0 and grads[0].norm() > 0
    return dict(executed=row["executed"], loss=values, gradient_max_difference=difference)


def verify_policy_gradient(policy, episodes):
    rows = [r for ep in episodes for r in ep]
    ids = torch.arange(0, len(rows), 17)
    selected = [rows[i] for i in ids.tolist()]

    def stack(key):
        return torch.stack([r[key] for r in selected]).to(policy.device)

    z, h, a = map(stack, ("latent", "readout_input", "action"))
    scale = policy.scale(stack("features")).detach().double()
    adv = outcome_advantages(episodes)[ids].to(policy.device).double()
    used = torch.tensor([r["executed"] for r in selected], device=policy.device)

    def logp():
        return command_logp(a.double(), policy.replay_mean(z, h).double(), scale, used)

    old = logp().detach()

    def score():
        return ((logp() - old).exp() * adv).mean()

    weight = policy.readout.weight
    (gradient,) = torch.autograd.grad(score(), weight)
    norm = gradient.norm()
    assert norm > 0
    direction = gradient / norm
    saved = weight.detach().clone()
    epsilon = 1e-5
    with torch.no_grad():
        try:
            weight.copy_(saved + epsilon * direction)
            plus = score().item()
            weight.copy_(saved - epsilon * direction)
            minus = score().item()
        finally:
            weight.copy_(saved)
    numerical = (plus - minus) / (2 * epsilon)
    relative = abs(numerical - norm.item()) / norm.item()
    if relative > 0.01:
        raise RuntimeError(f"Policy-gradient finite-difference mismatch {relative}")
    return dict(
        chunk_decisions=len(selected),
        directional_autograd=norm.item(),
        central_finite_difference=numerical,
        relative_error=relative,
    )


def run(stage, pipes):
    cases = fixed_cases()
    assert ("libero-plus" in Path(get_libero_path("bddl_files")).parts) == (stage != "standard")
    set_seed_everywhere(7123)
    cfg = config("meanflow")
    policy = ChunkPolicy(cfg, get_model(cfg))
    base = copy.deepcopy(policy.state())
    policy.enable_residual()
    opts = optimizers(policy)
    episodes = load(PILOT / "shared-round0-chunks.pt")
    write(OUT / "policy-gradient-parity.json", verify_policy_gradient(policy, episodes))
    if stage == "challenge":
        write(OUT / "supervision-parity.json", verify_supervision(policy, episodes))
        demos = load(PILOT / "demos-balanced.pt")
        for rd in (0, 1):
            name = f"residual{rd+1}"
            cp = OUT / f"{name}.pt"
            if cp.exists():
                state = load(cp)
                assert state["recipe"] == "residual-command-ppo-v1"
                policy.restore(state["policy"])
                for opt, saved in zip(opts, state["opt"], strict=True):
                    opt.load_state_dict(saved)
                continue
            if rd:
                episodes = collect(
                    policy,
                    cases["online"],
                    pipes,
                    True,
                    True,
                    OUT / "residual-online-episodes.json",
                    check=True,
                )
                save(OUT / "residual-online-chunks.pt", episodes)
            set_seed_everywhere(7200 + rd)
            result = train_round(policy, episodes, demos, "ppo", rd, opts)
            assert result["surrogate_gain"] >= -1e-6
            write(OUT / f"{name}-training.json", result)
            save(
                cp,
                dict(
                    policy=policy.state(),
                    opt=[o.state_dict() for o in opts],
                    recipe=result["recipe"],
                    round=rd,
                    arm="ppo",
                    base_checkpoint=cfg.eval.finetuned_checkpoint,
                ),
            )
            print(name, result, flush=True)
    for name, source, explore in (
        ("residual1", "residual1", True),
        ("residual2", "residual2", True),
        ("original-deploy", None, False),
        ("residual2-deploy", "residual2", False),
    ):
        cp = OUT / f"{source}.pt" if source else None
        policy.restore(load(cp)["policy"] if cp else base)
        path = OUT / f"{stage}-{name}.json"
        stamp = path.with_suffix(".provenance.json")
        identity = dict(
            cases=cases[stage],
            arm=name,
            checkpoint=digest(cp) if cp else cfg.eval.finetuned_checkpoint,
            explore=explore,
        )
        if not (path.exists() and stamp.exists() and json.loads(stamp.read_text()) == identity):
            collect(policy, cases[stage], pipes, explore, False, path, check=True)
            write(stamp, identity)
    if stage == "standard":
        # Verify the public checkpoint loader as well as the training wrapper.
        row = load(PILOT / "shared-round0-chunks.pt")[0][0]
        z = row["latent"][None].cuda()
        native = get_vla_action(
            cfg, policy.model, policy.model.processor, [row["obs"]], [row["label"]], initial_action_noise=z
        )
        cfg.eval.meanflow_rl_checkpoint = str(OUT / "residual2.pt")
        other = get_model(cfg)
        restored = get_vla_action(
            cfg, other, other.processor, [row["obs"]], [row["label"]], initial_action_noise=z
        )
        diff = abs(native - restored).max().item()
        assert diff == 0.0
        write(OUT / "deployment-parity.json", dict(max_absolute_action_difference=diff))
    summary = {}
    for name in ("residual1", "residual2"):
        rows = json.loads((OUT / f"{stage}-{name}.json").read_text())
        for control in (
            ("original", "legacy", "guarded1")
            if name == "residual1"
            else ("original", "guarded2", "residual1")
        ):
            ref = json.loads((OUT / f"{stage}-{control}.json").read_text())
            summary[f"{name}_vs_{control}"] = compare(rows, ref, stage)
    summary["deployment_vs_original"] = compare(
        json.loads((OUT / f"{stage}-residual2-deploy.json").read_text()),
        json.loads((OUT / f"{stage}-original-deploy.json").read_text()),
        stage,
    )
    write(OUT / f"{stage}-residual-summary.json", summary)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("stage", choices=("challenge", "standard"))
    stage = arg.parse_args().stage
    with rollout_workers(12 if stage == "challenge" else 10) as pipes:
        run(stage, pipes)
