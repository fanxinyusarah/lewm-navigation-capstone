import unittest
import torch

from planning.planning_scores import score_candidates


class ToyModel(torch.nn.Module):
    def action_encoder(self, actions):
        return actions

    def predict(self, history, actions):
        # Model uses only current action, making the expected ranking explicit.
        out = history.clone()
        out[:, -1] = history[:, -1] + actions[:, -1]
        return out


class ScoreTest(unittest.TestCase):
    def test_action_sequence_and_goal_ranking(self):
        model = ToyModel().eval()
        history = torch.zeros(1, 3, 1)
        past = torch.full((1, 2, 1), 99.)
        candidates = torch.tensor([[[[1.], [1.]], [[0.], [0.]], [[2.], [2.]]]])
        scores, final = score_candidates(model, history, past, candidates, torch.tensor([[2.]]))
        torch.testing.assert_close(final.flatten(), torch.tensor([2., 0., 4.]))
        torch.testing.assert_close(scores.flatten(), torch.tensor([0., 4., 4.]))
        self.assertFalse(scores.requires_grad)

    def test_reject_invalid_inputs_and_training_mode(self):
        model = ToyModel()
        args = (torch.zeros(1, 3, 1), torch.zeros(1, 2, 1),
                torch.zeros(1, 1, 1, 1), torch.zeros(1, 1))
        with self.assertRaises(ValueError):
            score_candidates(model, *args)
        model.eval()
        with self.assertRaises(ValueError):
            score_candidates(model, args[0], args[1], args[2] * float('nan'), args[3])
        with self.assertRaises(ValueError):
            score_candidates(model, args[0], args[1][:, :1], args[2], args[3])


if __name__ == '__main__':
    unittest.main()
