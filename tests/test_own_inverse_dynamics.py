import unittest
import torch
from training.own_inverse_dynamics import InverseDynamics, inverse_loss


class TestInverse(unittest.TestCase):
    def test_alignment_and_gradient(self):
        class Difference(torch.nn.Module):
            def forward(self, z):
                return z[:, 1:] - z[:, :-1]
        latent = torch.tensor([[[0.], [1.], [3.], [6.]]], requires_grad=True)
        actions = torch.tensor([[[1.], [2.], [4.], [999.]]])
        loss = inverse_loss(Difference(), latent, actions)
        self.assertAlmostEqual(loss.item(), 1. / 3.)
        loss.backward()
        self.assertGreater(latent.grad.abs().sum().item(), 0.)

    def test_head_and_invalid_shapes(self):
        head = InverseDynamics(4, 3)
        z = torch.randn(2, 4, 4, requires_grad=True)
        loss = inverse_loss(head, z, torch.zeros(2, 4, 3))
        loss.backward()
        self.assertIsNotNone(head.network[0].weight.grad)
        self.assertIsNotNone(z.grad)
        with self.assertRaises(ValueError):
            inverse_loss(head, z, torch.zeros(2, 2, 3))

    def test_grouped_categorical_loss(self):
        head = InverseDynamics(4, 7)
        z = torch.randn(2, 4, 4)
        actions = torch.cat((torch.nn.functional.one_hot(torch.ones(2, 4, dtype=torch.long), 3),
                             torch.nn.functional.one_hot(torch.zeros(2, 4, dtype=torch.long), 4)), -1).float()
        loss = inverse_loss(head, z, actions, groups=[3, 4])
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(head.network[0].weight.grad)
        with self.assertRaises(ValueError):
            inverse_loss(head, z, actions, groups=[3, 5])


if __name__ == '__main__':
    unittest.main()
