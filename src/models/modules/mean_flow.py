"""MeanFlow for action chunks. Times run from clean actions (0) to noise (1)."""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


def mean_flow_loss(field, actions, diagonal_fraction, weight_power=0.0, return_metrics=False, *, objective="mf", execution_mask=None, reduction="mean"):
    actions = actions.float()
    noise = torch.randn_like(actions)
    batch = actions.shape[0]
    if execution_mask is not None:
        if (execution_mask.dtype != torch.bool or execution_mask.shape != actions.shape[:2]
                or not execution_mask[:, 0].all() or (execution_mask[:, 1:] & ~execution_mask[:, :-1]).any()):
            raise ValueError("Expected a boolean nonempty execution prefix per chunk")
        # Attention mixes timesteps. Hide unknown suffix labels in the field input
        # and JVP tangent as well as in the loss. Invalid slots stay pure noise.
        actions = torch.where(execution_mask[:, :, None], actions, noise)
    endpoints = torch.rand(2, batch, device=actions.device)
    r, t = endpoints.amin(dim=0), endpoints.amax(dim=0)
    diagonal = torch.rand_like(t) < diagonal_fraction
    # Draw diagonal times uniformly as in the original Flow Matching training.
    t = torch.where(diagonal, endpoints[0], t)
    r = torch.where(diagonal, t, r)
    velocity = noise - actions
    noisy_actions = actions + t[:, None, None] * velocity

    if objective == "endpoint_shortcut":
        # The local examples use FM supervision. A shortcut example spans [0, 1]
        # and learns the endpoint of two stopped, instantaneous Euler steps.
        ones = torch.ones_like(t)
        half = ones * 0.5
        with torch.no_grad():
            first = field(noise, ones, ones).float()
            if execution_mask is not None:
                first = first.masked_fill(~execution_mask[:, :, None], 0.0)
            middle = field(noise - 0.5 * first, half, half).float()
            teacher = 0.5 * (first + middle)
        local = diagonal[:, None, None]
        pred = field(torch.where(local, noisy_actions, noise),
                     torch.where(diagonal, r, torch.zeros_like(r)),
                     torch.where(diagonal, t, ones))
        target = torch.where(local, velocity, teacher).detach()
        correction = velocity - target
    else:
        # Differentiate in normalized time, including the head's timestep scaling.
        # The math attention backend supports forward AD for RoPE policy heads.
        with sdpa_kernel(SDPBackend.MATH):
            if objective == "imf":
                # iMF Algorithm 1 uses the boundary field as the instantaneous velocity.
                # This pass supplies only the stopped JVP correction.
                with torch.no_grad():
                    tangent = field(noisy_actions, t, t).to(noisy_actions.dtype)
                    if execution_mask is not None:
                        tangent = tangent.masked_fill(~execution_mask[:, :, None], 0.0)
            elif objective == "mf":
                tangent = velocity
            else:
                raise ValueError(f"Unknown MeanFlow objective: {objective!r}")
            pred, derivative = torch.func.jvp(
                field, (noisy_actions, r, t), (tangent, torch.zeros_like(r), torch.ones_like(t))
            )
        correction = (t - r)[:, None, None] * derivative.detach().float()
        # Reordering the iMF residual as pred - (velocity - correction) lets
        # both objectives use exactly the same supervision and robust weighting.
        target = (velocity - correction).detach()
    error = (pred.float() - target).square()
    if execution_mask is None:
        mse = error.flatten(1).mean(1)
    else:
        mse = (error.mean(dim=-1) * execution_mask).sum(1) / execution_mask.sum(1)
    # MeanFlow Eq. 22: weight each example independently, outside the gradient.
    loss = mse / (mse.detach() + 1e-3).pow(weight_power) if weight_power else mse
    if reduction == "mean":
        loss = loss.mean()
    elif reduction != "none":
        raise ValueError(f"Unknown MeanFlow loss reduction: {reduction}")
    if not return_metrics:
        return loss
    return loss, {
        "raw_mse": mse.detach().mean(),
        "correction_rms": correction.square().mean().sqrt(),
        "velocity_rms": velocity.detach().square().mean().sqrt(),
        "prediction_rms": pred.detach().float().square().mean().sqrt(),
    }


def sample_mean_flow(field, noise, steps):
    action = noise.float()
    for step in range(steps, 0, -1):
        t = action.new_full((action.shape[0],), step / steps)
        r = action.new_full((action.shape[0],), (step - 1) / steps)
        action = action - (t - r)[:, None, None] * field(action, r, t).float()
    return action


def new_readout_delta(base):
    delta = torch.nn.Linear(base.in_features, base.out_features, device=base.weight.device, dtype=torch.float32)
    torch.nn.init.zeros_(delta.weight)
    torch.nn.init.zeros_(delta.bias)
    return delta


def readout_correction(delta, features):
    with torch.autocast(device_type=features.device.type, enabled=False):
        return delta(features.float())


def one_step_endpoint(latent, velocity, base_dtype, delta=None, features=None):
    base = (latent.to(base_dtype).float() - velocity.float()).to(base_dtype).float()
    return base if delta is None else base - readout_correction(delta, features)
