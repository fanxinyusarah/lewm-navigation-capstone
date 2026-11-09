import unittest
import numpy as np
import torch

from continuous_planner import choose_control


class TestModel(torch.nn.Module):
    def action_encoder(self, x):
        return x

    def predict(self, history, actions):
        result = history.clone()
        result[:, -1] = history[:, -1] + actions[:, -1]
        return result


class PlannerTest(unittest.TestCase):
    def test_selection_and_training_axis_mapping(self):
        model = TestModel().eval()
        # One forward metre maps to raw MP3D axes [0, 1, 0].
        result = choose_control(model, torch.zeros(1, 3, 3), torch.zeros(1, 2, 3),
                                torch.tensor([[0., 2., 0.]]), [0, 0, 0], [1, 1, 1],
                                [0., 1.], [0.], 1., 2)
        np.testing.assert_allclose(result['first_control_v_omega'], [1., 0.])
        self.assertEqual(result['candidate_index'], 1)
        self.assertAlmostEqual(float(result['scores'][1]), 0.)

    def test_invalid_normalizer_rejected(self):
        with self.assertRaises(ValueError):
            choose_control(TestModel().eval(), torch.zeros(1, 3, 3), torch.zeros(1, 2, 3),
                           torch.zeros(1, 3), [0, 0, 0], [1, 0, 1], [1.], [0.], 1., 1)


if __name__ == '__main__':
    unittest.main()
