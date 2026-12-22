import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch"), "requires training environment")
class ToolPolicyTest(unittest.TestCase):
    def test_joint_reward(self):
        import torch
        from chartqa.training.grpo.tool_policy import reward
        scores = torch.tensor([[0., 1., 0., 1.], [0., 0., 1., 1.]])
        self.assertEqual(reward(scores, True).tolist(), [0., .5, .5, 1.5])
        self.assertEqual(reward(scores, False).tolist(), [0., .5, .5, 1.])

    def test_policy_gradient_and_reference(self):
        import torch
        from chartqa.training.grpo.tool_policy import objective
        logits = torch.zeros((1, 2), requires_grad=True)
        lp = logits.log_softmax(-1)
        loss, kl = objective(lp, lp.detach(), torch.tensor([[0, 1]]), torch.tensor([[-1., 1.]]))
        loss.mean().backward()
        self.assertEqual(kl.item(), 0.)
        self.assertLess(logits.grad[0, 1].item(), 0.)
        self.assertGreater(logits.grad[0, 0].item(), 0.)

    def test_second_turn_observes_real_output(self):
        from chartqa.training.grpo.tool_policy import observe, prompt
        raw = '<evidence>{"x":2,"y":3}</evidence><calculation>2+3=6</calculation><answer>6</answer>'
        q = "What is the sum?"
        obs, result = observe(q, raw)
        self.assertNotIn("observation", prompt(q, raw))
        self.assertIn("observation: 5", prompt(q, raw, obs))
        self.assertIn("<answer>5</answer>", result)
