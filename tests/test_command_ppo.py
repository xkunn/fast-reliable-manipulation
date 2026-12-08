import copy
import math
import unittest

import torch

from scripts.meanflow_ppo import (
    apply_guarded_step,
    chunk_kl,
    command_logp,
    group_outcome_advantages,
    guarded_ppo_round,
    outcome_advantages,
)
from scripts.meanflow_rl_policy import ChunkPolicy, log_probability
from src.models.modules.mean_flow import mean_flow_loss, new_readout_delta, one_step_endpoint


class CommandPPOTests(unittest.TestCase):
    def test_likelihood_marginalizes_sign_and_unused_suffix(self):
        mean = torch.zeros(1, 8, 7, dtype=torch.double, requires_grad=True)
        scale = torch.ones(1, 1, 7, dtype=torch.double)
        a = torch.zeros_like(mean)
        a[:, 0, 6] = 0.01
        b = a.clone()
        b[:, 0, 6] = 4
        b[:, 1:] = 99
        length = torch.tensor([1])
        logp = command_logp(a, mean, scale, length)
        torch.testing.assert_close(logp, command_logp(b, mean, scale, length))
        self.assertAlmostEqual(logp.item(), -3 * math.log(2 * math.pi) - math.log(2))
        (grad,) = torch.autograd.grad(logp.sum(), mean)
        self.assertAlmostEqual(grad[0, 0, 6].item(), math.sqrt(2 / math.pi))
        self.assertEqual(grad[:, 1:].abs().max().item(), 0.0)

        # Finite difference for a mixed continuous / binary action.
        def f(mu):
            return command_logp(a, mu, scale, length).sum()

        self.assertTrue(torch.autograd.gradcheck(f, (mean,)))

    def test_forward_kl_matches_torch_distribution(self):
        torch.manual_seed(3)
        a, b = torch.randn(2, 8, 7), torch.randn(2, 8, 7)
        p, q = torch.rand(2, 1, 7) + 0.1, torch.rand(2, 1, 7) + 0.1
        expected = torch.distributions.kl_divergence(
            torch.distributions.Normal(a, p), torch.distributions.Normal(b, q)
        ).sum((-2, -1))
        torch.testing.assert_close(chunk_kl(a, p, b, q).float(), expected)
        self.assertEqual(chunk_kl(a, p, a, p).abs().max().item(), 0.0)

    def test_episode_baseline_uses_other_episodes_and_preserves_early_credit(self):
        def episode(label, score, n):
            return [dict(label=label, success=score, executed=8) for _ in range(n)]

        data = [episode("a", 1, 3), episode("a", 0, 1), episode("a", 0, 2), episode("b", 1, 2)]
        torch.testing.assert_close(
            outcome_advantages(data), torch.tensor([1.0, 1.0, 1.0, -0.5, -0.5, -0.5, 0.5, 0.5])
        )

    def test_grpo_standardizes_by_matched_episode_and_zeros_tied_groups(self):
        episodes = []
        expected = []
        for i in range(4):
            for variant in ("mixed", "tied"):
                success = variant == "tied" or i == 0
                size = i + 1
                rows = [dict(label="same", success=success, executed=8) for _ in range(size)]
                rows[0].update(rollout_context=("task", variant, 0), start_hash=variant, rollout_seed=i)
                episodes.append(rows)
                value = 0 if variant == "tied" else (math.sqrt(3) if success else -1/math.sqrt(3))
                expected.extend([value] * size)
        values, stats = group_outcome_advantages(episodes, 4)
        torch.testing.assert_close(values, torch.tensor(expected))
        self.assertEqual(stats["mixed_groups"], 1)
        self.assertEqual(stats["successes_per_group"], [1, 4])
        for key, value in (("start_hash", "wrong"), ("rollout_seed", 0)):
            broken = copy.deepcopy(episodes)
            broken[2][0][key] = value
            with self.assertRaisesRegex(ValueError, "matched reset"):
                group_outcome_advantages(broken, 4)
        with self.assertRaisesRegex(ValueError, "matched reset"):
            group_outcome_advantages(episodes[:-1], 4)

    def test_rollback_restores_adam_moments_and_backtracking_retains_one_step(self):
        p = torch.nn.Parameter(torch.tensor([1.0]))
        opt = torch.optim.Adam([p], lr=0.1)
        p.grad = torch.ones_like(p)
        opt.step()
        initial = p.detach().clone()
        before = copy.deepcopy(opt.state_dict())
        fraction, *_ = apply_guarded_step(opt, lambda: (1.0, 1.0), max_backtracks=2)
        self.assertEqual(fraction, 0.0)
        torch.testing.assert_close(p, initial)
        for k, v in opt.state_dict()["state"][0].items():
            torch.testing.assert_close(v, before["state"][0][k])
        fraction, kl, _ = apply_guarded_step(opt, lambda: ((p - initial).abs().item(), 0.0))
        self.assertTrue(0 < fraction < 1)
        self.assertLessEqual(kl, 0.05)
        self.assertEqual(opt.state[p]["step"].item(), 2)

    def test_residual_preserves_zero_point_and_sub_bf16_updates(self):
        base = torch.nn.Linear(2, 1)
        delta = new_readout_delta(base)
        z = torch.ones(1, 1, 1)
        v = torch.zeros_like(z)
        h = torch.ones(1, 1, 2)
        reference = one_step_endpoint(z, v, torch.bfloat16)
        torch.testing.assert_close(
            one_step_endpoint(z, v, torch.bfloat16, delta, h), reference, rtol=0, atol=0
        )
        with torch.no_grad():
            delta.bias.fill_(0.0001)
        with torch.autocast("cpu", torch.bfloat16):
            adjusted = one_step_endpoint(z, v, torch.bfloat16, delta, h)
        self.assertLess(adjusted.item(), reference.item())
        self.assertEqual(adjusted.bfloat16().float().item(), reference.item())
        adjusted.sum().backward()
        torch.testing.assert_close(delta.bias.grad, -torch.ones_like(delta.bias))

    def test_complete_actor_round_improves_rewarded_direction_and_rejects_stale_rows(self):
        class ToyPolicy:
            device = "cpu"

            def __init__(self):
                self.model = torch.nn.Module()
                self.model.meanflow_rl_delta = torch.nn.Linear(1, 1)
                self.shift = torch.nn.Parameter(torch.tensor(0.0))

            def replay_mean(self, z, h):
                return z + self.shift * h

            def scale(self, features):
                return torch.ones(len(features), 1, 7)

            def supervised(self, rows):
                return self.shift.square()

        policy = ToyPolicy()
        opt = torch.optim.Adam([policy.shift], lr=0.01)
        episodes = []
        for sign in (1, -1):
            z = torch.zeros(8, 7)
            h = z.clone()
            h[0, 0] = 1
            action = h * sign
            ep = [
                dict(
                    label="toy",
                    success=sign == 1,
                    executed=8,
                    latent=z,
                    readout_input=h,
                    action=action,
                    features=torch.zeros(2),
                    logp=log_probability(action, z, torch.ones(1, 7)),
                )
            ]
            episodes.append(ep)
        stats = guarded_ppo_round(policy, episodes, [{}], 0, opt)
        self.assertGreater(policy.shift.item(), 0.0)
        self.assertGreater(stats["surrogate_gain"], 0.0)
        self.assertLessEqual(stats["final_joint_kl"], 0.05)
        self.assertLessEqual(stats["final_command_clip"], 0.25)
        episodes[0][0]["logp"] += 1.0
        with self.assertRaisesRegex(ValueError, "behavior policy"):
            guarded_ppo_round(policy, episodes, [{}], 1, opt)

    def test_replay_keeps_native_projection_in_small_batches(self):
        from types import SimpleNamespace

        native = torch.nn.Linear(4, 2)
        shell = SimpleNamespace(
            model=SimpleNamespace(lmm=SimpleNamespace(dtype=torch.bfloat16)), native_readout=native
        )
        seen = []
        handle = native.register_forward_pre_hook(lambda m, args: seen.append(args[0].shape[0]))
        try:
            z = torch.randn(70, 8, 2)
            hidden = torch.randn(70, 8, 4)
            out = ChunkPolicy.replay_mean(shell, z, hidden)
        finally:
            handle.remove()
        self.assertEqual(seen, [32, 32, 6])
        self.assertEqual(out.shape, z.shape)

    def test_cached_endpoint_preserves_collected_mean_and_residual_gradient(self):
        from types import SimpleNamespace

        native = torch.nn.Linear(4, 2).requires_grad_(False)
        delta = new_readout_delta(native)
        policy = SimpleNamespace(native_readout=native, model=SimpleNamespace(meanflow_rl_delta=delta))
        h = torch.randn(3, 8, 4)
        collected = torch.randn(3, 8, 2)
        z = torch.zeros_like(collected)
        with torch.no_grad():
            delta.bias.fill_(0.0125)
        out = ChunkPolicy.replay_mean(policy, z, h, base_endpoint=collected)
        torch.testing.assert_close(out, collected-0.0125)
        out.sum().backward()
        torch.testing.assert_close(delta.bias.grad, torch.full_like(delta.bias, -24.))
        native.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "frozen base"):
            ChunkPolicy.replay_mean(policy, z, h, base_endpoint=collected)

    def test_nonlocal_field_cannot_see_unexecuted_targets(self):
        mask = torch.tensor([[True, True, False, False]])
        a = torch.zeros(1, 4, 2)
        changed = a.clone()
        changed[:, 2:] = 40

        def field(z, r, t):
            return z.mean(1, keepdim=True).expand_as(z)

        for obj in ("mf", "imf", "endpoint_shortcut"):
            torch.manual_seed(56)
            loss = mean_flow_loss(field, a, 0.3, execution_mask=mask, objective=obj)
            torch.manual_seed(56)
            repeated = mean_flow_loss(field, changed, 0.3, execution_mask=mask, objective=obj)
            torch.testing.assert_close(loss, repeated)
        with self.assertRaises(ValueError):
            mean_flow_loss(field, a, 0.5, execution_mask=torch.tensor([[True, False, True, False]]))

    def test_masked_imf_and_shortcut_keep_unknown_slots_stationary(self):
        from unittest.mock import patch

        mask = torch.tensor([[True, False]])
        actions = torch.zeros(1, 2, 1)
        calls = []

        def field(z, r, t):
            calls.append(z)
            return torch.ones_like(z) + z.mean(1, keepdim=True)

        with patch.object(torch.func, "jvp", wraps=torch.func.jvp) as jvp:
            mean_flow_loss(field, actions, 0.0, objective="imf", execution_mask=mask)
            tangent = jvp.call_args.args[2][0]
            self.assertEqual(tangent[0, 1].item(), 0.0)
        calls.clear()
        mean_flow_loss(field, actions, 0.0, objective="endpoint_shortcut", execution_mask=mask)
        torch.testing.assert_close(calls[0][:, 1], calls[1][:, 1], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
