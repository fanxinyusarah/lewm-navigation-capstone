"""Two-step latent rollout auxiliary objective for navigation LeWM.

Input latents and encoded actions must be temporally aligned: action at index t
is the transition from frame t to t+1. No ground-truth intermediate latent is
used when predicting the second future step. This is a research ablation, not a
claim of a novel algorithm or improved control performance.
"""
import torch


def two_step_rollout_loss(model, latents, action_embeddings, history_size=3):
    """Return second-step MSE and both predictions for one aligned batch.

    Requires at least H+2 observations and H+1 actions. Gradients flow through
    both rollout steps and through target embeddings, matching the existing
    joint-embedding training setup; SIGReg must be retained by the caller.
    """
    if latents.ndim != 3 or action_embeddings.ndim != 3:
        raise ValueError('expected batch, time, feature tensors')
    if (history_size < 1 or latents.shape[1] < history_size + 2
            or action_embeddings.shape[1] < history_size + 1
            or latents.shape[0] != action_embeddings.shape[0]):
        raise ValueError('insufficient or incompatible temporal context')
    first = model.predict(latents[:, :history_size],
                          action_embeddings[:, :history_size])[:, -1:]
    predicted_history = torch.cat((latents[:, 1:history_size], first), dim=1)
    second = model.predict(predicted_history,
                           action_embeddings[:, 1:history_size + 1])[:, -1:]
    target = latents[:, history_size + 1:history_size + 2]
    loss = (second.float() - target.float()).square().mean()
    return loss, first, second
