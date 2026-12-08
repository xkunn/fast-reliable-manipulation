"""Regression tests for chunk likelihoods and weighted actor supervision."""
import unittest

import torch

from scripts.meanflow_rl_policy import log_probability
from src.models.modules.mean_flow import mean_flow_loss


class MeanFlowRLTests(unittest.TestCase):
    def test_joint_ratio_uses_all_controls_and_replays_old_sample(self):
        old = torch.zeros(2, 8, 7)
        scale = torch.full((2, 1, 7), .1)
        torch.manual_seed(0)
        action = old + scale * torch.randn_like(old)
        old_logp = log_probability(action, old, scale)
        new = old.clone().requires_grad_()
        ratio = (log_probability(action, new, scale) - old_logp).exp()
        torch.testing.assert_close(ratio, torch.ones(2))
        ratio.sum().backward()
        torch.testing.assert_close(new.grad, (action-old)/scale.square())
        self.assertEqual(old_logp.shape, (2,))

    def test_weighting_happens_before_reduction_and_masks_suffix(self):
        actions = torch.ones(2, 8, 7)
        gain = torch.nn.Parameter(torch.tensor(1.))
        def field(z, r, t):
            return gain * z
        mask = torch.arange(8) < torch.tensor([[1], [8]])
        torch.manual_seed(71)
        losses = mean_flow_loss(field, actions, 1., execution_mask=mask, reduction="none")
        torch.manual_seed(71)
        changed = actions.clone()
        changed[0, 1:] = 1e3
        repeated = mean_flow_loss(field, changed, 1., execution_mask=mask, reduction="none")
        torch.testing.assert_close(losses, repeated)
        torch.manual_seed(71)
        masked = mean_flow_loss(field, actions, 1., execution_mask=mask)
        torch.testing.assert_close(masked, losses.mean())
        losses.sum().backward()
        self.assertTrue(torch.isfinite(gain.grad))


if __name__ == "__main__":
    unittest.main()
