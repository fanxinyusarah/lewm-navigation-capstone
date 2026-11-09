"""A single open-loop planning decision; execution and collision checks are external.

Only use after calibrating the controller's frame and time interval against
the model's data, and after constraining the control grid to feasible values.
"""
import numpy as np
import torch

from controller_candidates import constant_candidates, relative_waypoints, canonical_to_mp3d_training_axes
from planning_scores import score_candidates


def choose_control(model, history_latent, past_actions_normalized, goal_latent,
                   action_mean, action_std, speeds, angular_rates, dt, horizon):
    """Score constant (v, omega) candidates and return the first selected control.

    Batch size must be one. The return value is a candidate decision, not an
    executed command. Action statistics must come from this checkpoint's training
    split; all pose increments must follow this project's MP3D convention.
    """
    if history_latent.ndim != 3 or history_latent.shape[0] != 1:
        raise ValueError('expected one history')
    device = history_latent.device
    mean = torch.as_tensor(action_mean, device=device, dtype=torch.float32)
    std = torch.as_tensor(action_std, device=device, dtype=torch.float32)
    if (mean.shape != (3,) or std.shape != (3,) or not torch.isfinite(mean).all()
            or not torch.isfinite(std).all() or (std <= 0).any()):
        raise ValueError('expected finite three-dimensional training statistics with positive std')
    controls = constant_candidates(speeds, angular_rates, horizon)
    steps = canonical_to_mp3d_training_axes(relative_waypoints(controls, dt))
    normalized = (torch.as_tensor(steps, device=device, dtype=torch.float32) - mean) / std
    scores, _ = score_candidates(model, history_latent, past_actions_normalized,
                                 normalized.unsqueeze(0), goal_latent)
    index = int(scores[0].argmin().item())
    return {'candidate_index': index, 'first_control_v_omega': controls[index, 0].copy(),
            'control_sequence_v_omega': controls[index].copy(),
            'scores': scores[0].float().cpu().numpy().copy(),
            'action_sequences_raw': np.asarray(steps).copy()}
