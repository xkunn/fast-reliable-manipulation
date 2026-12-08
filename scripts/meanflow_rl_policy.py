"""Chunk-level ReinFlow and AWR updates for the one-step LIBERO specialist."""
from functools import partial

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.evaluation.libero_bench.VLANeXt_utils import get_vla_action
from src.models.modules.mean_flow import mean_flow_loss, new_readout_delta, one_step_endpoint, readout_correction


def optimizers(policy, factor=1.0):
    """Use separate learning rates for the action readout and exploration scale."""
    actor = torch.optim.Adam([
        {"params": policy.readout.parameters(), "lr": 8e-6 * factor},
        {"params": policy.scale_head.parameters(), "lr": 1e-4 * factor},
    ])
    critic = torch.optim.Adam([*policy.critic.parameters(), policy.clock_weight], lr=2e-4)
    return actor, critic


def log_probability(action, mean, scale):
    return torch.distributions.Normal(mean.float(), scale.float()).log_prob(action.float()).sum((-2, -1))


class ChunkPolicy:
    def __init__(self, cfg, model):
        self.cfg = cfg
        self.model = model.requires_grad_(False).eval()
        if (model.scheduler_type != "mean_flow" or model.num_inference_timesteps != 1
                or model.condition_type != "soft" or model.use_action_input_policy
                or model.enable_future_image_loss):
            raise ValueError("Pilot requires the one-step soft-conditioned LIBERO MeanFlow checkpoint")
        self.readout = model.action_head.final_layer.linear
        self.native_readout = self.readout
        self.base_readout_state = {k:v.detach().clone() for k,v in self.readout.state_dict().items()}
        self.readout.requires_grad_(True)
        self.device = self.readout.weight.device
        width = model.lmm.config.text_config.hidden_size
        self.critic = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64), nn.Tanh(),
                                    nn.Linear(64, 1)).to(self.device)
        self.clock_weight = nn.Parameter(torch.zeros(1, device=self.device))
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
        inputs = get_vla_action(self.cfg, self.model, self.model.processor, obs, labels,
                                return_policy_inputs=True)
        inputs.pop("history_actions")
        return inputs

    def condition(self, obs, labels):
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            connector, hidden, _, pos = self.model.get_vlm_condition(**self.inputs(obs, labels))
            features = hidden[-1][:, -self.model.num_queries:].float().mean(1)
        head = self.model._conditioned_diffusion_head(connector, hidden, None, None, pos)
        return partial(self.model._mean_flow_velocity, head), features

    def value(self, features, time_left):
        score = self.critic(features.float()).squeeze(-1) + self.clock_weight * time_left
        return score.sigmoid()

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
        return one_step_endpoint(latent, velocity, self.model.lmm.dtype,
                                 getattr(self.model, "meanflow_rl_delta", None), readout_input)

    @torch.no_grad()
    def sample(self, obs, labels, latent, jitter=None, capture=False):
        field, features = self.condition(obs, labels)
        t = torch.ones(len(obs), device=self.device)
        with torch.autocast("cuda", torch.bfloat16):
            velocity, hidden = field(latent.to(self.model.lmm.dtype).float(), t*0, t, return_base_features=True)
        base = one_step_endpoint(latent, velocity, self.model.lmm.dtype)
        delta = getattr(self.model, "meanflow_rl_delta", None)
        mean = base if delta is None else base - readout_correction(delta, hidden)
        inputs = [hidden, base] if capture else []
        if jitter is None:
            return mean, features, inputs, None
        scale = self.scale(features)
        action = mean + scale * jitter
        return action, features, inputs, log_probability(action, mean, scale)

    def supervised(self, rows, weights=None):
        observations = [r["obs"] for r in rows]
        field, _ = self.condition(observations, [r["label"] for r in rows])
        actions = torch.stack([r["action"] for r in rows]).to(self.device)
        lengths = torch.tensor([r.get("executed", 8) for r in rows], device=self.device)
        mask = torch.arange(8, device=self.device) < lengths[:, None]
        with torch.autocast("cuda", torch.bfloat16):
            losses = mean_flow_loss(field, actions, .5, .5, execution_mask=mask, reduction="none")
        if weights is None:
            return losses.mean()
        return (losses * weights).sum() / weights.sum()

    def state(self):
        fmt = {"readout_format": "fp32_delta"} if self.readout is not self.native_readout else {}
        return {**fmt, "readout": self.readout.state_dict(), "scale": self.scale_head.state_dict(),
                "critic": self.critic.state_dict(), "clock": self.clock_weight.detach()}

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
        self.critic.load_state_dict(state["critic"])
        self.clock_weight.data.copy_(state["clock"])


def train_round(policy, episodes, demonstrations, arm, round_index, optimizers, *, group_size=None):
    if (arm == "grpo") != (group_size is not None):
        raise ValueError("Specify group_size only for grouped GRPO rollouts")
    if arm in ("ppo", "grpo"):
        from scripts.meanflow_ppo import guarded_ppo_round
        return guarded_ppo_round(policy, episodes, demonstrations, round_index, optimizers[0],
                                 group_size=group_size)
    if arm not in ("ppo_legacy", "awr"):
        raise ValueError(f"Unknown RL arm {arm}")
    rows = [r for episode in episodes for r in episode]
    device = policy.device
    features = torch.stack([r["features"] for r in rows]).to(device)
    left = torch.tensor([r["time_left"] for r in rows], device=device)
    outcome = torch.tensor([r["success"] for r in rows], dtype=torch.float, device=device)
    rng = np.random.default_rng(19120 + round_index)
    actor_opt, critic_opt = optimizers
    # Compute GAE with the frozen rollout critic, before fitting it to this round.
    with torch.no_grad():
        old_value = policy.value(features, left)
    adv = torch.empty_like(outcome)
    offset = 0
    for episode in episodes:
        next_value = carry = 0.
        for j in reversed(range(len(episode))):
            idx = offset + j
            reward = float(episode[j]["success"]) if j == len(episode) - 1 else 0.
            delta = reward + next_value - old_value[idx]
            carry = delta + .95 * carry
            adv[idx] = carry
            next_value = old_value[idx]
        offset += len(episode)
    for _ in range(4):
        for ids in np.array_split(rng.permutation(len(rows)), max(1, len(rows)//64)):
            pred = policy.value(features[ids], left[ids])
            loss = F.binary_cross_entropy(pred, outcome[ids])
            critic_opt.zero_grad()
            loss.backward()
            critic_opt.step()
    with torch.no_grad():
        fitted = policy.value(features, left)
        awr_w = ((outcome - fitted) / .5).exp().clamp(max=10)
        gae_std = adv.std(unbiased=False)
        adv = (adv - adv.mean()) / gae_std.clamp_min(1e-6)
    # Two passes over a uniform sample of chunk decisions; equal update counts per arm.
    take = min(128, len(rows))
    chosen = rng.choice(len(rows), take, replace=False)
    stats = []
    for epoch in range(2):
        for ids in np.array_split(rng.permutation(chosen), max(1, take//8)):
            batch = [rows[i] for i in ids]
            demo = [demonstrations[i] for i in rng.integers(len(demonstrations), size=4)]
            bc = policy.supervised(demo)
            if arm == "ppo_legacy":
                def stack(key):
                    return torch.stack([r[key] for r in batch]).to(device)
                mean = policy.replay_mean(stack("latent"), stack("readout_input"))
                logp = log_probability(stack("action"), mean, policy.scale(features[ids]))
                log_ratio = logp - stack("logp")
                ratio = log_ratio.exp()
                a = adv[ids]
                policy_loss = -torch.minimum(a * ratio, a * ratio.clamp(.8, 1.2)).mean()
                clip_fraction = float(((ratio - 1).abs() > .2).float().mean().detach())
            else:
                policy_loss = policy.supervised(batch, awr_w[ids])
                clip_fraction = None
            loss = policy_loss + .1 * bc
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite actor loss")
            actor_opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(list(policy.readout.parameters()) + list(policy.scale_head.parameters()), 1.,
                                     error_if_nonfinite=True)
            actor_opt.step()
            stats.append({"policy": policy_loss.item(), "demo": bc.item(), "clip_fraction": clip_fraction})
    return {"chunks": len(rows), "updates": len(stats), "losses": stats,
            "critic_brier": (fitted-outcome).square().mean().item(),
            "advantage_std": gae_std.item() if arm=="ppo_legacy" else (outcome-fitted).std(unbiased=False).item(), "weight_range": [awr_w.min().item(), awr_w.max().item()]}
