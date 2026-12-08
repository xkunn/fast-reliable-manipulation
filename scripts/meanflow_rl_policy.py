"""One-step MeanFlow policy and guarded task-relative PPO / same-start GRPO updates."""

import copy
import hashlib
from collections import defaultdict
from pathlib import Path
from functools import partial

import numpy as np
import torch
from torch import nn

from src.evaluation.libero_bench.VLANeXt_utils import get_vla_action
from src.models.modules.mean_flow import (
    mean_flow_loss,
    new_readout_delta,
    one_step_endpoint,
    readout_correction,
)


def actor_optimizer(policy):
    """Use separate learning rates for the action readout and exploration scale."""
    return torch.optim.Adam(
        [
            {"params": policy.readout.parameters(), "lr": 8e-6},
            {"params": policy.scale_head.parameters(), "lr": 1e-4},
        ]
    )


def log_probability(action, mean, scale):
    return (
        torch.distributions.Normal(mean.float(), scale.float()).log_prob(action.float()).sum((-2, -1))
    )


class ChunkPolicy:
    def __init__(self, cfg, model):
        self.cfg = cfg
        self.model = model.requires_grad_(False).eval()
        if (
            model.scheduler_type != "mean_flow"
            or model.num_inference_timesteps != 1
            or model.condition_type != "soft"
            or model.use_action_input_policy
            or model.enable_future_image_loss
        ):
            raise ValueError("RL training requires the one-step soft-conditioned LIBERO MeanFlow checkpoint")
        self.readout = model.action_head.final_layer.linear
        self.native_readout = self.readout
        self.base_readout_state = {k: v.detach().clone() for k, v in self.readout.state_dict().items()}
        self.readout.requires_grad_(True)
        self.device = self.readout.weight.device
        width = model.lmm.config.text_config.hidden_size
        self.scale_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 7)).to(self.device)
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.constant_(self.scale_head[-1].bias, -1.1)
        if getattr(model, "meanflow_rl_delta", None) is not None:
            self.enable_residual()

    def enable_residual(self):
        if getattr(self.model, "meanflow_rl_delta", None) is None:
            self.native_readout.load_state_dict(self.base_readout_state)
            self.model.meanflow_rl_delta = new_readout_delta(self.native_readout)
        self.native_readout.requires_grad_(False)
        self.readout = self.model.meanflow_rl_delta.requires_grad_(True)

    def inputs(self, obs, labels):
        inputs = get_vla_action(
            self.cfg, self.model, self.model.processor, obs, labels, return_policy_inputs=True
        )
        inputs.pop("history_actions")
        return inputs

    def condition(self, obs, labels):
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            connector, hidden, _, pos = self.model.get_vlm_condition(**self.inputs(obs, labels))
            features = hidden[-1][:, -self.model.num_queries :].float().mean(1)
        head = self.model._conditioned_diffusion_head(connector, hidden, None, None, pos)
        return partial(self.model._mean_flow_velocity, head), features

    def scale(self, features):
        return (0.015 + 0.10 * self.scale_head(features.float()).sigmoid())[:, None, :]

    def replay_mean(self, latent, readout_input, *, base_endpoint=None):
        if base_endpoint is not None:
            delta = getattr(self.model, "meanflow_rl_delta", None)
            if delta is None or any(p.requires_grad for p in self.native_readout.parameters()):
                raise ValueError("Cached endpoints require a frozen base and trainable residual")
            return base_endpoint - readout_correction(delta, readout_input)
        with torch.autocast(readout_input.device.type, torch.bfloat16):
            # Large BF16 GEMMs select a different reduction kernel on the H20.
            # Keep replay in the rollout-sized regime even for a full-buffer update.
            velocity = torch.cat([self.native_readout(x) for x in readout_input.split(32)], dim=0)
        return one_step_endpoint(
            latent,
            velocity,
            self.model.lmm.dtype,
            getattr(self.model, "meanflow_rl_delta", None),
            readout_input,
        )

    @torch.no_grad()
    def sample(self, obs, labels, latent, jitter=None, capture=False):
        field, features = self.condition(obs, labels)
        t = torch.ones(len(obs), device=self.device)
        with torch.autocast("cuda", torch.bfloat16):
            velocity, hidden = field(
                latent.to(self.model.lmm.dtype).float(), t * 0, t, return_base_features=True
            )
        base = one_step_endpoint(latent, velocity, self.model.lmm.dtype)
        delta = getattr(self.model, "meanflow_rl_delta", None)
        mean = base if delta is None else base - readout_correction(delta, hidden)
        inputs = [hidden, base] if capture else []
        if jitter is None:
            return mean, features, inputs, None
        scale = self.scale(features)
        action = mean + scale * jitter
        return action, features, inputs, log_probability(action, mean, scale)

    def supervised(self, rows):
        observations = [r["obs"] for r in rows]
        field, _ = self.condition(observations, [r["label"] for r in rows])
        actions = torch.stack([r["action"] for r in rows]).to(self.device)
        lengths = torch.tensor([r.get("executed", 8) for r in rows], device=self.device)
        mask = torch.arange(8, device=self.device) < lengths[:, None]
        with torch.autocast("cuda", torch.bfloat16):
            losses = mean_flow_loss(field, actions, 0.5, 0.5, execution_mask=mask, reduction="none")
        return losses.mean()

    def state(self):
        fmt = {"readout_format": "fp32_delta"} if self.readout is not self.native_readout else {}
        return {**fmt, "readout": self.readout.state_dict(), "scale": self.scale_head.state_dict()}

    def restore(self, state):
        fmt = state.get("readout_format", "absolute")
        if fmt == "fp32_delta":
            self.enable_residual()
        elif fmt == "absolute":
            self.model.meanflow_rl_delta = None
            self.readout = self.native_readout.requires_grad_(True)
        else:
            raise ValueError(f"Unknown readout format {fmt}")
        self.readout.load_state_dict(state["readout"])
        self.scale_head.load_state_dict(state["scale"])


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


def command_logp(action, mean, scale, lengths):
    """Marginalize the unexecuted suffix and the magnitude of the binary gripper."""
    pose = torch.distributions.Normal(mean[..., :6], scale[..., :6]).log_prob(action[..., :6]).sum(-1)
    sign = torch.where(action[..., 6] > 0, 1.0, -1.0)
    grip = torch.special.log_ndtr(sign * mean[..., 6] / scale[..., 6])
    mask = torch.arange(action.shape[1], device=action.device) < lengths[:, None]
    return (pose + grip).masked_fill(~mask, 0.0).sum(-1)


def chunk_kl(old_mu, old_sd, mu, sd):
    """Exact forward KL per latent-conditioned raw chunk, including all coordinates."""
    # log1p avoids cancellation when scales are close.
    delta = (old_sd.double() - sd.double()) / sd.double()
    scale_term = delta + 0.5 * delta.square() - torch.log1p(delta)
    mean_term = 0.5 * ((mu.double() - old_mu.double()) / sd.double()).square()
    return (scale_term + mean_term).sum((-2, -1))


def episode_outcome(episode):
    """Read the task and terminal outcome shared by all chunks in a rollout."""
    if not episode:
        raise ValueError("Missing rollout decisions")
    first = episode[0]
    if any(row["label"] != first["label"] or row["success"] != first["success"] for row in episode):
        raise ValueError("Inconsistent task or terminal outcome within an episode")
    if any(row["executed"] != 8 for row in episode[:-1]) or not 1 <= episode[-1]["executed"] <= 8:
        raise ValueError("Unexpected executed chunk length")
    return first


def outcome_advantages(episodes):
    """Undiscounted terminal return minus a baseline independent of this episode."""
    totals = defaultdict(list)
    for ep in episodes:
        first = episode_outcome(ep)
        totals[first["label"]].append(float(first["success"]))
    result = []
    for ep in episodes:
        outcomes = totals[ep[0]["label"]]
        own = float(ep[0]["success"])
        baseline = (sum(outcomes) - own) / (len(outcomes) - 1) if len(outcomes) > 1 else 0.5
        result.extend([own - baseline] * len(ep))
    return torch.tensor(result)


def group_outcome_advantages(episodes, group_size):
    """Standardize episode outcomes across independently sampled attempts at the same reset."""
    if group_size < 2 or not episodes:
        raise ValueError("GRPO requires groups of at least two episodes")
    groups = defaultdict(list)
    for i, ep in enumerate(episodes):
        first = episode_outcome(ep)
        if first["success"] not in (False, True):
            raise ValueError("GRPO expects a binary terminal reward")
        groups[tuple(first["rollout_context"])].append(i)
    episode_adv = torch.zeros(len(episodes))
    counts = []
    for indices in groups.values():
        starts = [episodes[i][0] for i in indices]
        if (
            len(indices) != group_size
            or len({r["rollout_seed"] for r in starts}) != group_size
            or len({(r["start_hash"], r["label"]) for r in starts}) != 1
        ):
            raise ValueError(
                "GRPO requires matched reset fingerprints, labels, and distinct rollout seeds"
            )
        rewards = torch.tensor([r["success"] for r in starts], dtype=torch.float32)
        counts.append(int(rewards.sum().item()))
        std = rewards.std(unbiased=False)
        if std > 0:
            episode_adv[indices] = (rewards - rewards.mean()) / std
    lengths = torch.tensor([len(ep) for ep in episodes])
    return episode_adv.repeat_interleave(lengths), dict(
        group_size=group_size,
        groups=len(groups),
        mixed_groups=sum(0 < n < group_size for n in counts),
        successes_per_group=counts,
    )


@torch.no_grad()
def apply_guarded_step(optimizer, evaluate, max_backtracks=10, improves=None):
    """Backtrack a single Adam proposal; rejected proposals must not advance Adam."""
    params = [p for group in optimizer.param_groups for p in group["params"]]
    start = [p.clone() for p in params]
    previous_opt = copy.deepcopy(optimizer.state_dict())
    optimizer.step()
    proposal = [p.clone() for p in params]
    for j in range(max_backtracks + 1):
        fraction = 0.5**j
        if j:
            for p, old, new in zip(params, start, proposal, strict=True):
                p.copy_(torch.lerp(old, new, fraction))
        kl, clipped = evaluate()
        if 0 <= kl <= 0.05 and clipped <= 0.25 and (improves is None or improves()):
            return fraction, kl, clipped
    for p, old in zip(params, start, strict=True):
        p.copy_(old)
    optimizer.load_state_dict(previous_opt)
    kl, clipped = evaluate()
    return 0.0, kl, clipped


def guarded_ppo_round(policy, episodes, demonstrations, round_index, actor_opt, *, group_size=None):
    rows = [r for ep in episodes for r in ep]

    def stack(key):
        return torch.stack([r[key] for r in rows]).to(policy.device)

    actions, z = stack("action"), stack("latent")
    features, inputs = stack("features"), stack("readout_input")
    lengths = torch.tensor([r["executed"] for r in rows], device=policy.device)
    residual = getattr(policy.model, "meanflow_rl_delta", None) is not None
    cached = residual and "base_endpoint" in rows[0]
    if cached:
        signature = behavior_signature(policy)
        if any(ep[0].get("behavior_signature") != signature for ep in episodes):
            raise ValueError("Cached endpoints belong to a different behavior policy")
    endpoints = stack("base_endpoint") if cached else None

    def distribution():
        mu = (
            policy.replay_mean(z, inputs, base_endpoint=endpoints)
            if cached
            else policy.replay_mean(z, inputs)
        )
        return mu, policy.scale(features)

    with torch.no_grad():
        old_mu, old_sd = distribution()
        original = log_probability(actions, old_mu, old_sd)
        replay_error = (original - stack("logp")).abs().max().item()
        if not np.isfinite(replay_error) or replay_error > 0.01:
            raise ValueError(f"Stale or mismatched PPO behavior policy (logp error {replay_error})")
        replay_diagnostic = {}
        if cached:
            reconstructed = policy.replay_mean(z, inputs)
            old_error = (log_probability(actions, reconstructed, old_sd) - stack("logp")).abs()
            sizes = torch.tensor([r["collector_batch_size"] for r in rows], device=policy.device)
            replay_diagnostic = dict(
                recomputed_base_logp_max_error=old_error.max().item(),
                recomputed_base_mismatches=int((old_error > 0.01).sum().item()),
                mismatched_live_batch_sizes=sizes[old_error > 0.01].unique().tolist(),
            )
        old_logp = command_logp(actions, old_mu, old_sd, lengths)
        group_stats = {}
        if group_size is None:
            raw_adv = outcome_advantages(episodes).to(policy.device)
            adv = raw_adv / raw_adv.square().mean().sqrt().clamp_min(1e-6)
        else:
            raw_adv, group_stats = group_outcome_advantages(episodes, group_size)
            raw_adv = raw_adv.to(policy.device)
            adv = raw_adv

    def command_ratio(mean, scale):
        return (command_logp(actions, mean, scale, lengths) - old_logp).exp()

    def clipped_returns(ratio):
        return torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)

    @torch.no_grad()
    def evaluate():
        mean, sd = distribution()
        kl = chunk_kl(old_mu, old_sd, mean, sd).mean().item()
        ratios = command_ratio(mean, sd)
        clipped = ((ratios - 1).abs() > 0.2).float().mean().item()
        return kl, clipped

    @torch.no_grad()
    def surrogate():
        mean, sd = distribution()
        return clipped_returns(command_ratio(mean, sd)).mean().item()

    params = [p for group in actor_opt.param_groups for p in group["params"]]
    rng = np.random.default_rng(29120 + round_index)
    stats = []
    # A homogeneous-outcome round cannot distinguish the sampled policies' decisions.
    if raw_adv.abs().max().item() > 0:
        for _ in range(8):
            mean, sd = distribution()
            pg = -clipped_returns(command_ratio(mean, sd)).mean()
            batch = [demonstrations[i] for i in rng.integers(len(demonstrations), size=8)]
            demo = policy.supervised(batch)
            loss = pg + 0.1 * demo
            actor_opt.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            previous_score = -pg.detach().item()
            improves = (lambda: surrogate() >= previous_score - 1e-7) if residual else None
            fraction, kl, clipped = apply_guarded_step(actor_opt, evaluate, improves=improves)
            stats.append(
                dict(
                    policy=pg.item(),
                    demo=demo.item(),
                    grad_norm=grad_norm.item(),
                    fraction=fraction,
                    kl=kl,
                    clip_fraction=clipped,
                )
            )
            if fraction == 0:
                break
    final_kl, final_clipped = evaluate()
    with torch.no_grad():
        mean, sd = distribution()
        improvement = (clipped_returns(command_ratio(mean, sd)) - adv).mean().item()
    return dict(
        recipe=(
            "group-relative-command-v1"
            if group_size is not None
            else ("residual-command-ppo-v1" if residual else "command-ppo-v1")
        ),
        chunks=len(rows),
        updates=sum(r["fraction"] > 0 for r in stats),
        losses=stats,
        advantage_std=raw_adv.std(unbiased=False).item(),
        final_joint_kl=final_kl,
        final_command_clip=final_clipped,
        surrogate_gain=improvement,
        behavior_logp_max_error=replay_error,
        **replay_diagnostic,
        **group_stats,
    )
