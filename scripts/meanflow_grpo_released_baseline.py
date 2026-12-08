"""Evaluate the released VLANeXt Long checkpoint on the frozen GRPO standard cases."""

import hashlib
from pathlib import Path

import torch
from libero.libero import get_libero_path

from scripts.meanflow_rl import (
    cache_matches,
    collect,
    config,
    get_model,
    get_vla_action,
    rollout_workers,
    set_seed_everywhere,
    write,
)
from scripts.meanflow_grpo_report import OUT, read
from scripts.meanflow_rl_report import compare


class ReleasedPolicy:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model = get_model(cfg)

    def sample(self, obs, labels, latent, jitter=None, capture=False):
        if jitter is not None or capture:
            raise ValueError("The released baseline uses native inference")
        actions = get_vla_action(
            self.cfg, self.model, self.model.processor, obs, labels, initial_action_noise=latent
        )
        actions = torch.as_tensor(actions, device=latent.device)
        if actions.shape != latent.shape:
            raise ValueError("Unexpected action chunk shape")
        return actions, actions, [], None


def main():
    if "libero-simulator" not in Path(get_libero_path("bddl_files")).parts:
        raise ValueError("Use the standard LIBERO distribution")
    spec = read("protocol.json")
    cases = spec["standard"]
    checkpoint = Path("checkpoints/VLANeXt-B-Long/VLANeXt_libero_10.pt")
    revision = (checkpoint.parent / "UPSTREAM_REVISION").read_text().strip()
    protocol_hash = hashlib.sha256((OUT / "protocol.json").read_bytes()).hexdigest()
    results = {}
    with rollout_workers(spec["workers"]) as pipes:
        set_seed_everywhere(spec["seed"])
        cfg = config("euler5")
        cfg.eval.finetuned_checkpoint = str(checkpoint)
        policy = ReleasedPolicy(cfg)
        if policy.model.scheduler_type != "flow_match" or policy.model.num_inference_timesteps != 5:
            raise ValueError("Expected the released five-step flow-matching sampler")
        for steps in (5, 1):
            path = OUT / f"standard-released-euler{steps}.json"
            stamp = dict(revision=revision, checkpoint=str(checkpoint), steps=steps, protocol=protocol_hash)
            if not cache_matches(path, stamp):
                cfg.model.diffusion_steps = policy.model.num_inference_timesteps = steps
                collect(
                    policy,
                    cases,
                    pipes,
                    False,
                    False,
                    path,
                    fixed_lanes=spec["fixed_lanes"],
                    terminal_goals=True,
                )
                write(path.with_suffix(".provenance.json"), stamp)
            rows = read(path.name)
            if [{k: r[k] for k in c} for r, c in zip(rows, cases, strict=True)] != cases:
                raise ValueError("The baseline cases differ from the frozen protocol")
            results[f"released{steps}"] = dict(
                successes=sum(r["success"] for r in rows),
                episodes=len(rows),
                comparisons={
                    a: compare(read(f"standard-{a}.json"), rows, "standard")
                    for a in ("base", "ppo", "grpo")
                },
            )
    write(OUT / "standard-released-comparison.json", results)


if __name__ == "__main__":
    main()
