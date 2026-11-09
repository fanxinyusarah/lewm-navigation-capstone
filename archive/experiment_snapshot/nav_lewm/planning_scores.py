"""Open-loop goal scoring for a frozen LeWM, without simulator assumptions.

Actions passed here must already use the checkpoint's coordinate convention
and training-set normalization. Candidate sequences are not collision checked.
"""
import torch


@torch.inference_mode()
def score_candidates(model, history_latent, history_actions, candidates, goal_latent):
    """Return one latent MSE per candidate and its final predicted latent.

    Shapes: history_latent (B, 3, D), history_actions (B, 2, A),
    candidates (B, C, H, A), goal_latent (B, D). The two past actions
    lead into the three observations; the first candidate action leads out
    of the last observation. H is the planning horizon in model steps.
    """
    if model.training:
        raise ValueError('model must be in evaluation mode')
    tensors = (history_latent, history_actions, candidates, goal_latent)
    if any(not torch.is_tensor(t) or not torch.isfinite(t).all() for t in tensors):
        raise ValueError('all inputs must be finite tensors')
    if history_latent.ndim != 3 or history_latent.shape[1] != 3:
        raise ValueError('history must contain exactly three latent frames')
    b, _, d = history_latent.shape
    if candidates.ndim != 4:
        raise ValueError('candidate actions must have shape (batch, candidates, horizon, action_dim)')
    cb, count, horizon, action_dim = candidates.shape
    if (cb != b or count < 1 or horizon < 1 or action_dim < 1 or
            history_actions.shape != (b, 2, action_dim) or goal_latent.shape != (b, d)):
        raise ValueError('incompatible input shapes')
    if any(t.device != history_latent.device for t in tensors):
        raise ValueError('all inputs must be on the same device')
    actions = torch.cat((history_actions[:, None].expand(-1, count, -1, -1), candidates), dim=2)
    actions = model.action_encoder(actions.reshape(b * count, 2 + horizon, action_dim))
    history = history_latent[:, None].expand(-1, count, -1, -1).reshape(b * count, 3, d)
    for step in range(horizon):
        pred = model.predict(history[:, -3:], actions[:, step:step + 3])[:, -1:]
        history = torch.cat((history, pred), dim=1)
    final = pred[:, 0].reshape(b, count, d)
    scores = (final.float() - goal_latent[:, None].float()).square().mean(-1)
    if not torch.isfinite(scores).all():
        raise ValueError('nonfinite model prediction')
    return scores, final
