"""Autoregressive latent rollout auxiliary objectives for navigation LeWM.

Input latents and encoded actions must be temporally aligned: action at index t
is the transition from frame t to t+1. No ground-truth intermediate latent is
used when predicting the second future step. This is a research ablation, not a
claim of a novel algorithm or improved control performance.
"""
import torch


def rollout_predictions(model, latents, action_embeddings, history_size, horizon):
    """Unroll from the first history without using later observations."""
    if latents.ndim != 3 or action_embeddings.ndim != 3:
        raise ValueError('expected batch, time, feature tensors')
    if (history_size < 1 or horizon < 1 or latents.shape[1] < history_size + horizon
            or action_embeddings.shape[1] < history_size + horizon - 1
            or latents.shape[0] != action_embeddings.shape[0]):
        raise ValueError('insufficient or incompatible temporal context')
    history = latents[:, :history_size]
    predictions = []
    for step in range(horizon):
        prediction = model.predict(history, action_embeddings[:, step:step + history_size])[:, -1:]
        predictions.append(prediction)
        history = torch.cat((history[:, 1:], prediction), dim=1)
    return predictions


def two_step_rollout_loss(model, latents, action_embeddings, history_size=3):
    """Return second-step MSE and both predictions for one aligned batch."""
    first, second = rollout_predictions(model, latents, action_embeddings, history_size, 2)
    target = latents[:, history_size + 1:history_size + 2]
    loss = (second.float() - target.float()).square().mean()
    return loss, first, second
