"""An independently implemented inverse-dynamics auxiliary head for LeWM.

The idea follows the team's B1 experiment; this implementation does not claim
to be a new method or an exact reproduction of another training pipeline.
"""
import torch
from torch import nn


class InverseDynamics(nn.Module):
    def __init__(self, latent_dim, action_dim, hidden_dim=512):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(latent_dim * 2, hidden_dim), nn.GELU(),
                                     nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
                                     nn.Linear(hidden_dim, action_dim))

    def forward(self, latent):
        if latent.ndim != 3 or latent.shape[1] < 2:
            raise ValueError('expected at least two latent frames')
        return self.network(torch.cat((latent[:, :-1], latent[:, 1:]), dim=-1))


def inverse_loss(head, latent, action, groups=None):
    """Predict action[t] for latent[t] -> latent[t+1]; optional grouped CE."""
    if action.ndim != 3 or latent.shape[0] != action.shape[0] or action.shape[1] < latent.shape[1] - 1:
        raise ValueError('actions must cover all adjacent latent transitions')
    pred = head(latent)
    target = action[:, :latent.shape[1] - 1]
    if pred.shape != target.shape:
        raise ValueError('action dimension mismatch')
    if groups is None:
        return (pred.float() - target.float()).square().mean()
    if sum(groups) != pred.shape[-1] or any(g < 2 for g in groups):
        raise ValueError('invalid categorical group sizes')
    losses = [torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.argmax(-1).flatten())
              for logits, labels in zip(pred.float().split(groups, -1), target.split(groups, -1))]
    return torch.stack(losses).mean()
