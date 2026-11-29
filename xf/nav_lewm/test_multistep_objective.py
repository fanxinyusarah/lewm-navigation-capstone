import unittest
import torch
from multistep_objective import rollout_predictions, two_step_rollout_loss


class Dynamics(torch.nn.Module):
    def predict(self, history, actions):
        output = history.clone()
        output[:, -1] = history[:, -1] + actions[:, -1]
        return output


class TestRollout(unittest.TestCase):
    def test_prediction_uses_predicted_not_true_intermediate(self):
        frames = torch.tensor([[[0.], [0.], [0.], [100.], [3.]]], requires_grad=True)
        actions = torch.tensor([[[0.], [0.], [1.], [2.]]], requires_grad=True)
        loss, first, second = two_step_rollout_loss(Dynamics(), frames, actions)
        self.assertEqual(first.item(), 1.)
        self.assertEqual(second.item(), 3.)
        self.assertEqual(loss.item(), 0.)
        second.sum().backward()
        self.assertEqual(frames.grad[0, 3].item(), 0.)
        self.assertEqual(actions.grad[0, 2].item(), 1.)
        self.assertEqual(actions.grad[0, 3].item(), 1.)

    def test_insufficient_history_is_rejected(self):
        with self.assertRaises(ValueError):
            two_step_rollout_loss(Dynamics(), torch.zeros(1, 4, 1), torch.zeros(1, 4, 1))

    def test_four_steps_use_each_aligned_action_without_future_observations(self):
        frames = torch.tensor([[[0.], [0.], [10.], [100.], [100.], [100.], [100.]]], requires_grad=True)
        actions = torch.tensor([[[0.], [0.], [1.], [2.], [3.], [4.]]], requires_grad=True)
        predictions = rollout_predictions(Dynamics(), frames, actions, 3, 4)
        self.assertEqual([p.item() for p in predictions], [11., 13., 16., 20.])
        predictions[-1].sum().backward()
        self.assertEqual(frames.grad[0, :, 0].tolist(), [0., 0., 1., 0., 0., 0., 0.])
        self.assertEqual(actions.grad[0, :, 0].tolist(), [0., 0., 1., 1., 1., 1.])


if __name__ == '__main__':
    unittest.main()
