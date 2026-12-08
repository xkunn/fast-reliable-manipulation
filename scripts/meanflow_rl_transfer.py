"""Measure out-of-fold PPO surrogate changes and separate mean and scale movement."""

import argparse
from collections import Counter
import copy

import numpy as np
import torch
from scripts.meanflow_ppo import command_logp, chunk_kl
from scripts.meanflow_rl import config, get_model, load, set_seed_everywhere, write
from scripts.meanflow_rl_audit import OUT as AUDIT, PILOT
from scripts.meanflow_rl_diagnosis import OUT, read
from scripts.meanflow_rl_lr_sweep import distributions
from scripts.meanflow_rl_policy import ChunkPolicy, optimizers, train_round


def center_advantages(episodes, training, held_out):
    sums = Counter()
    counts = Counter()
    for i in training:
        r = episodes[i][0]
        sums[r["label"]] += int(r["success"])
        counts[r["label"]] += 1
    values = []
    for i in held_out:
        r = episodes[i][0]
        label, success = r["label"], int(r["success"])
        own = int(i in training)
        baseline = (sums[label] - own * success) / (counts[label] - own)
        values.extend([success - baseline] * len(episodes[i]))
    return torch.tensor(values, dtype=torch.float64)


def logps(dist, ep):
    mu, sd, _ = dist
    rows = [r for e in ep for r in e]
    return command_logp(
        torch.stack([r["action"] for r in rows]).double(),
        mu,
        sd,
        torch.tensor([r["executed"] for r in rows]),
    )


def gain(policy, episodes, training, indices, prev):
    group = [episodes[i] for i in indices]
    current = logps(distributions(policy, group), group)
    ratios = (current - prev).exp()
    adv = center_advantages(episodes, training, indices)
    return dict(
        chunks=len(adv),
        raw=((ratios - 1) * adv).mean().item(),
        clipped=(torch.minimum(ratios * adv, ratios.clamp(0.8, 1.2) * adv) - adv).mean().item(),
    )


def movement(old, updated):
    mu, sd, _ = updated
    old_mu, old_sd, _ = old
    full = chunk_kl(old_mu, old_sd, mu, sd).mean().item()
    noise = chunk_kl(old_mu, old_sd, old_mu, sd).mean().item()
    return dict(
        joint_kl=full,
        scale_kl=noise,
        mean_kl=full - noise,
        scale_fraction=noise / full,
        pose_shift_rms=(mu[..., :6] - old_mu[..., :6]).square().mean().sqrt().item(),
        changed_gripper_sign=((mu[..., 6] > 0) != (old_mu[..., 6] > 0)).double().mean().item(),
    )


@torch.no_grad()
def batch_parity(policy):
    episodes = load(PILOT / "shared-round0-chunks.pt")
    rows = [ep[i] for ep in episodes for i in (0, len(ep) // 2)]
    z = torch.stack([r["latent"] for r in rows]).to(policy.device)

    def evaluate(order, batch_size):
        values = torch.empty_like(z)
        for indices in order.split(batch_size):
            group = [rows[i] for i in indices.tolist()]
            values[indices] = policy.sample(
                [r["obs"] for r in group], [r["label"] for r in group], z[indices]
            )[0]
        return values

    def compare_actions(a, b):
        d = a[..., :6] - b[..., :6]
        return dict(
            pose_rms=d.square().mean().sqrt().item(),
            max_pose=d.abs().max().item(),
            different_chunks=(a != b).flatten(1).any(1).sum().item(),
            gripper_flips=((a[..., 6] > 0) != (b[..., 6] > 0)).sum().item(),
        )

    order = torch.arange(len(rows))
    shuffled = torch.randperm(len(rows), generator=torch.Generator().manual_seed(34108))
    single = evaluate(order, 1)
    batch = evaluate(order, 8)
    result = dict(
        chunks=len(rows),
        repeated_batch=compare_actions(batch, evaluate(order, 8)),
        singleton_vs_batch=compare_actions(single, batch),
        shuffled_vs_batch=compare_actions(evaluate(shuffled, 8), batch),
    )
    policy.restore(load(AUDIT / "residual2.pt")["policy"])
    result["rl_vs_base_same_batch"] = compare_actions(evaluate(order, 8), batch)
    write(OUT / "batch-parity.json", result)
    print(result, flush=True)


def main(batch_check):
    set_seed_everywhere(7123)
    cfg = config("meanflow")
    policy = ChunkPolicy(cfg, get_model(cfg))
    if batch_check:
        batch_parity(policy)
        return
    policy.enable_residual()
    first = copy.deepcopy(policy.state())
    demos = load(PILOT / "demos-balanced.pt")
    result = []
    for rd, path in enumerate((PILOT / "shared-round0-chunks.pt", AUDIT / "residual-online-chunks.pt")):
        ep = load(path)
        start = load(AUDIT / "residual1.pt") if rd else None

        def reset():
            policy.restore(start["policy"] if start else first)
            opts = optimizers(policy)
            if start:
                for opt, saved in zip(opts, start["opt"], strict=True):
                    opt.load_state_dict(copy.deepcopy(saved))
            return opts

        reset()
        old = distributions(policy, ep)
        policy.restore(load(AUDIT / f"residual{rd+1}.pt")["policy"])
        step = movement(old, distributions(policy, ep))
        reset()
        # Keep all starts from one variant in the same fold. Stratify by task.
        meta_path = AUDIT / "residual-online-episodes.json" if rd else PILOT / "shared-round0-episodes.json"
        meta = read(meta_path)
        assert len(meta) == len(ep) and all(r["success"] == e[0]["success"] for r, e in zip(meta, ep))
        fold_ids = {}
        for family in sorted({r["family"] for r in meta}):
            variants = sorted({r["variant"] for r in meta if r["family"] == family})
            for v, ix in zip(
                variants, np.random.default_rng(625 + rd).permutation(len(variants)), strict=True
            ):
                fold_ids[v] = int(ix % 4)
        folds = []
        for k in range(4):
            opts = reset()
            test = [i for i, r in enumerate(meta) if fold_ids[r["variant"]] == k]
            train = [i for i, r in enumerate(meta) if fold_ids[r["variant"]] != k]
            subsets = [[ep[i] for i in ids] for ids in (train, test)]
            ref = [logps(distributions(policy, g), g) for g in subsets]
            set_seed_everywhere(7200 + rd)
            stats = train_round(policy, subsets[0], demos, "ppo", rd, opts)
            folds.append(
                dict(
                    fold=k,
                    held_out=[meta[i]["variant"] for i in test],
                    updates=stats["updates"],
                    train=gain(policy, ep, train, train, ref[0]),
                    test=gain(policy, ep, train, test, ref[1]),
                )
            )
        result.append(dict(round=rd + 1, movement=step, folds=folds))
        write(OUT / "transfer.json", result)
        print("completed withheld-variant fits", rd + 1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-parity", action="store_true")
    main(parser.parse_args().batch_parity)
