"""Run a paired, first-round PPO rate sweep and its conditional rollout expansion."""
import copy
from collections import Counter
import fcntl
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from scripts.meanflow_rl import behavior_signature, cache_matches, collect, config, get_model, load, save, set_seed_everywhere, worker, write
from scripts.meanflow_rl_policy import ChunkPolicy, log_probability, optimizers, train_round
from scripts.meanflow_rl_report import compare

PILOT = Path("outputs/reinflow-pilot")
OUT = Path("outputs/reinflow-lr-sweep")
RATES = {"full": 1.0, "quarter": 0.25, "tenth": 0.1}


def make_protocol():
    original = json.loads((PILOT / "splits.json").read_text())
    manifest = json.loads(Path("../libero-plus/libero/libero/benchmark/task_classification.json").read_text())["libero_10"]
    used = {case["variant"] for cases in original.values() for case in cases}
    rng = np.random.default_rng(191208)
    groups = {"development": [], "expansion": [], "confirmation": []}
    def add(fold, family, task, variants, starts):
        for variant in variants:
            for start in starts:
                groups[fold].append(dict(task=task, variant=str(variant), family=family, start=start,
                                         seed=int(rng.integers(2**30))))
    for family, category in [("lighting", "Light Conditions"), ("camera", "Camera Viewpoints")]:
        task = next(c["task"] for c in original["challenge"] if c["family"] == family)
        pool = [m["name"] for m in manifest if m["name"].startswith(task+"_")
                and m["category"] == category and m["name"] not in used]
        if family == "camera":
            pool = [v for v in pool if 330 <= int(v.split("_view_")[1].split("_")[0]) <= 344]
        variants = rng.permutation(sorted(pool))
        assert len(variants) >= 11
        add("development", family, task, variants[:8], (21, 39))
        add("confirmation", family, task, variants[8:11], (5, 17, 33, 45))
        train = sorted({c["variant"] for rd in range(3) for c in original[f"round{rd}"] if c["family"] == family})
        add("expansion", family, task, train, (9, 27))
    assert [len(groups[k]) for k in ("development","expansion","confirmation")] == [32,32,24]
    return dict(cases=groups, multipliers=RATES, max_mean_training_clip=.30, max_final_joint_kl=.10,
                selection="Eligible if success count >= matched baseline and both diagnostic limits pass. Rank by success count, then lower final KL.",
                exploration=True, training_seed=7200, workers=16)


@torch.no_grad()
def distributions(policy, episodes):
    rows = [row for episode in episodes for row in episode]
    means, scales, logps = [], [], []
    for offset in range(0, len(rows), 32):
        group = rows[offset:offset+32]
        def tensor(key):
            return torch.stack([r[key] for r in group]).to(policy.device)
        mean = policy.replay_mean(tensor("latent"), tensor("readout_input"))
        scale = policy.scale(tensor("features"))
        means.append(mean.cpu().double())
        scales.append(scale.cpu().double())
        logps.append(log_probability(tensor("action"), mean, scale).cpu())
    return torch.cat(means), torch.cat(scales), torch.cat(logps)


def diagnostics(old, new, episodes, stats):
    old_mean, old_sd, _ = old
    mean, sd, logp = new
    logged = torch.stack([r["logp"] for ep in episodes for r in ep])
    scale_term = (sd / old_sd).log() + old_sd.square() / (2*sd.square()) - .5
    mean_term = (mean-old_mean).square() / (2*sd.square())
    per_dim = scale_term + mean_term
    return dict(steps=stats["updates"], chunks=stats["chunks"],
                mean_training_clip=float(np.mean([r["clip_fraction"] for r in stats["losses"]])),
                final_joint_kl=per_dim.sum((-2,-1)).mean().item(),
                mean_joint_kl=mean_term.sum((-2,-1)).mean().item(),
                scale_joint_kl=scale_term.expand_as(mean_term).sum((-2,-1)).mean().item(),
                final_clip=((logp-logged).exp().sub(1).abs() > .2).float().mean().item())


def update(policy, episodes, demos, opts, rd, name):
    old = distributions(policy, episodes)
    logged = torch.stack([r["logp"] for ep in episodes for r in ep])
    old_error = (old[-1]-logged).abs().max().item()
    if old_error > .01:
        raise RuntimeError(f"Mismatch replaying the behavior policy: {old_error}")
    set_seed_everywhere(7200+rd)
    stats = train_round(policy, episodes, demos, "ppo_legacy", rd, opts)
    assert stats["updates"] == 32
    result = diagnostics(old, distributions(policy, episodes), episodes, stats)
    result["old_logp_max_error"] = old_error
    save(OUT/f"{name}.pt", dict(policy=policy.state(), opt=[o.state_dict() for o in opts],
                                base_checkpoint=policy.cfg.eval.finetuned_checkpoint, round=rd, arm="ppo"))
    write(OUT/f"{name}-training.json", dict(stats, diagnostics=result))
    return result


def evaluate(policy, cases, pipes, name):
    path = OUT/f"{name}-episodes.json"
    identity = dict(policy=behavior_signature(policy), cases=cases, explore=True)
    if not cache_matches(path, identity):
        collect(policy, cases, pipes, True, False, path, check=True)
        write(path.with_suffix(".provenance.json"), identity)
    rows = json.loads(path.read_text())
    if [{k:r[k] for k in c} for r,c in zip(rows,cases,strict=True)] != cases:
        raise RuntimeError("Saved episode IDs differ from the prespecified cases")
    return rows


def run(protocol, pipes):
    set_seed_everywhere(7123)
    cfg = config("meanflow")
    policy = ChunkPolicy(cfg, get_model(cfg))
    base = copy.deepcopy(policy.state())
    episodes = load(PILOT/"shared-round0-chunks.pt")
    demos = load(PILOT/"demos-balanced.pt")
    assert len(episodes)==16 and sum(len(ep) for ep in episodes)==992
    assert sorted(Counter(r["label"] for r in demos).values()) == [12]*10
    rates = {}
    for name, factor in RATES.items():
        policy.restore(base)
        opts = optimizers(policy, factor)
        rates[name] = update(policy, episodes, demos, opts, 0, name)
        if name == "full":
            previous = load(PILOT/"ppo-round0.pt")["policy"]
            diffs = {key:max((value.cpu()-previous[key][n]).abs().max().item() for n,value in state.items())
                     for key,state in policy.state().items() if isinstance(state,dict)}
            rates[name]["max_parameter_difference_vs_archived_1x"] = diffs
            print("1x reproduction differences", diffs, flush=True)
        print(name,rates[name],flush=True)
    cases = protocol["cases"]
    policy.restore(base)
    reference = evaluate(policy, cases["development"], pipes, "dev-original")
    eligible = []
    for name in RATES:
        policy.restore(load(OUT/f"{name}.pt")["policy"])
        rows = evaluate(policy, cases["development"], pipes, "dev-"+name)
        result = rates[name]
        result["development"] = compare(rows, reference, "development")
        result["eligible"] = (result["development"]["delta_pp"] >= 0
                              and result["mean_training_clip"] <= protocol["max_mean_training_clip"]
                              and result["final_joint_kl"] <= protocol["max_final_joint_kl"])
        if result["eligible"]:
            eligible.append(name)
    winner = min(eligible,key=lambda n:(-rates[n]["development"]["successes"], rates[n]["final_joint_kl"]),default=None)
    summary = dict(rates=rates, original_development=sum(r["success"] for r in reference),selected=winner)
    write(OUT/"selection.json",summary)
    if winner:
        state = load(OUT/f"{winner}.pt")
        policy.restore(state["policy"])
        opts = optimizers(policy,RATES[winner])
        for optimizer, saved in zip(opts,state["opt"]):
            optimizer.load_state_dict(saved)
        expanded = OUT/"expansion-chunks.pt"
        if not expanded.exists():
            more = collect(policy,cases["expansion"],pipes,True,True,OUT/"expansion-episodes.json",check=True)
            save(expanded,more)
        else:
            more = load(expanded)
        summary["expansion_training"] = update(policy,more,demos,opts,1,"expanded")
        summary["expansion_successes"] = sum(ep[0]["success"] for ep in more)
        trained = evaluate(policy,cases["confirmation"],pipes,"confirm-expanded")
        policy.restore(base)
        original = evaluate(policy,cases["confirmation"],pipes,"confirm-original")
        policy.restore(state["policy"])
        before = evaluate(policy,cases["confirmation"],pipes,"confirm-selected")
        summary["confirmation"] = dict(original=sum(r["success"] for r in original),
                                       selected=compare(before,original,"confirmation"),
                                       expanded=compare(trained,original,"confirmation"),
                                       expansion_vs_selected=compare(trained,before,"confirmation"))
    write(OUT/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = make_protocol()
        path = OUT/"protocol.json"
        if path.exists():
            assert json.loads(path.read_text())==protocol
        else:
            write(path,protocol)
        pipes, procs = [], []
        try:
            for _ in range(protocol["workers"]):
                parent,child = mp.Pipe()
                proc=mp.get_context("fork").Process(target=worker,args=(child,),daemon=True)
                proc.start()
                child.close()
                pipes.append(parent)
                procs.append(proc)
            run(protocol,pipes)
        finally:
            for p in pipes:
                try:
                    p.send(None)
                except (BrokenPipeError,EOFError):
                    pass
            for proc in procs:
                proc.join(3)


if __name__=="__main__":
    main()
