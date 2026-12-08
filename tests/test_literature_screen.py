import unittest

import numpy as np
import torch

from src.evaluation.libero_bench.chunk_ensemble import PoseChunkEnsemble
from src.models.modules.mean_flow import mean_flow_loss
from src.models.modules.policies import ActionDiffusionTransformerMoE


class LiteratureScreenTests(unittest.TestCase):
    def test_aligned_plans_keep_new_gripper_and_do_not_mix_episodes(self):
        ensemble = PoseChunkEnsemble()
        first = np.tile(np.arange(8, dtype=np.float32)[:, None], (1, 7))
        newer = np.full((8, 7), -1, dtype=np.float32)
        np.testing.assert_array_equal(ensemble.update(first, 4), first[:4])
        got = ensemble.update(newer, 4)
        expected = (first[4:, :6] + np.exp(-0.01) * newer[:4, :6]) / (1 + np.exp(-0.01))
        np.testing.assert_allclose(got[:, :6], expected, rtol=1e-6)
        np.testing.assert_array_equal(got[:, 6], newer[:4, 6])
        np.testing.assert_array_equal(PoseChunkEnsemble().update(newer, 4), newer[:4])

    def test_shortcut_gradient_uses_stopped_two_step_teacher(self):
        actions = torch.randn(3, 8, 7)
        for local_fraction in (0., 0.5, 1.):
            theta = torch.tensor(0.6, requires_grad=True)
            def field(z, r, t):
                return theta * (z + (t + 2 * r)[:, None, None])
            torch.manual_seed(27)
            noise = torch.randn_like(actions)
            times = torch.rand(2, len(actions))[0]
            mask = torch.rand_like(times) < local_fraction
            t = times[:, None, None]
            velocity = noise - actions
            v1 = theta.detach() * (noise + 3)
            v2 = theta.detach() * (noise - 0.5 * v1 + 1.5)
            error_fm = theta * (actions + t * velocity + 3 * t) - velocity
            error_shortcut = theta * (noise + 1) - (v1 + v2) / 2
            expected = torch.where(mask[:, None, None], error_fm, error_shortcut).square().mean()
            torch.manual_seed(27)
            actual = mean_flow_loss(field, actions, local_fraction, objective="endpoint_shortcut")
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(torch.autograd.grad(actual, theta)[0], torch.autograd.grad(expected, theta)[0])

    def test_skipping_keeps_feature_pairing_and_sdpa_matches_reference(self):
        head = ActionDiffusionTransformerMoE(7, 16, hidden_size=16, depth=3, num_heads=4).eval()
        for block in head.blocks:
            torch.nn.init.normal_(block.adaLN_modulation[-1].bias)
        torch.nn.init.normal_(head.final_layer.linear.weight)
        z, t = torch.randn(2, 8, 7), torch.ones(2)
        features = [torch.randn(2, 5, 16) for _ in head.blocks]
        baseline = head(z, t, features)
        for block in head.blocks:
            block.use_sdpa = True
        torch.testing.assert_close(head(z, t, features), baseline)
        head.eval_skip_blocks = {1}
        skipped = head(z, t, features)
        features[1] = torch.randn_like(features[1])
        torch.testing.assert_close(head(z, t, features), skipped)
        self.assertFalse(torch.allclose(baseline, skipped))
