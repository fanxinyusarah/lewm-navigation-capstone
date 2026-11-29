"""Four-step endpoint predictors with a shared head architecture."""

import torch
from torch import nn


FITTED_POLICIES = ('fitted_ar', 'direct')


class EndpointHead(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.norm = nn.LayerNorm(latent_dim)
        self.network = nn.Sequential(
            nn.Linear(3 * latent_dim + 6 * 3 + 4, 512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Linear(512, latent_dim),
        )
        nn.init.normal_(self.network[-1].weight, std=.005)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, history, actions, step):
        step_encoding = history.new_zeros((history.shape[0], 4))
        step_encoding[:, step - 1] = 1
        context = torch.cat((self.norm(history).flatten(1), actions.flatten(1), step_encoding), dim=-1)
        return history[:, -1] + self.network(context)


def predict_endpoint(head, history, actions, policy):
    """Condition both arms on the same two past and four ordered future actions."""
    if history.ndim != 3 or history.shape[1] != 3 or actions.shape != (history.shape[0], 6, 3):
        raise ValueError('Expected three latent frames and six aligned xyt actions')
    if policy == 'direct':
        return head(history, actions, 4)
    if policy != 'fitted_ar':
        raise ValueError(f'Unknown endpoint predictor: {policy}')
    for step in range(1, 5):
        prediction = head(history, actions, step)
        history = torch.cat((history[:, 1:], prediction.unsqueeze(1)), dim=1)
    return prediction


def score_endpoint_candidates(head, history, past_actions, candidates, goal, policy):
    batch, count, horizon, action_dim = candidates.shape
    if (horizon, action_dim) != (4, 3) or history.shape[:2] != (batch, 3) or past_actions.shape != (batch, 2, 3):
        raise ValueError('Incompatible four-step candidate input')
    latent_dim = history.shape[-1]
    histories = history[:, None].expand(-1, count, -1, -1).reshape(batch * count, 3, latent_dim)
    actions = torch.cat((past_actions[:, None].expand(-1, count, -1, -1), candidates), dim=2)
    prediction = predict_endpoint(head, histories, actions.reshape(batch * count, 6, 3), policy)
    scores = (prediction.reshape(batch, count, latent_dim).float() - goal[:, None].float()).square().mean(-1)
    if not torch.isfinite(scores).all():
        raise ValueError('Nonfinite fitted endpoint score')
    return scores


def load_heads(path, base_checkpoint):
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    if bundle['base_checkpoint'] != base_checkpoint or set(bundle['heads']) != set(FITTED_POLICIES):
        raise ValueError('Fitted endpoint heads do not match the base checkpoint')
    heads = {}
    for policy in FITTED_POLICIES:
        head = EndpointHead(bundle['latent_dim'])
        head.load_state_dict(bundle['heads'][policy])
        heads[policy] = head.cuda().eval()
    return heads
