"""Action-conditioned goal ranking and image-based near-goal control."""

import itertools

import torch
from torch import nn


BASE_CHECKPOINT = 'own_b1_rollout4_control_s3072_24604090_0/weights_epoch_10.pt'
SEEDS = (3072, 1, 2)
LONG_CONTROLS = tuple(itertools.product((.25, .30), (-1., 0., 1.)))
LONG_SEQUENCES = tuple(pair * 2 for pair in itertools.product(LONG_CONTROLS, repeat=2))
FINE_CONTROLS = tuple(itertools.product((.10, .15, .25), (-1.5, -1., -.5, 0., .5, 1., 1.5)))
FINE_SEQUENCES = tuple((control,) for control in FINE_CONTROLS)
STOP_RADIUS = .12
ENTRY_RADIUS = .5
STEP_LIMIT = 20


def state_features(history, goal):
    current = history[:, -1]
    return torch.cat((history.flatten(1), goal, goal - current, goal * current), dim=-1)


class ActionRanker(nn.Module):
    def __init__(self, input_dim, sequences, learn_stop=False):
        super().__init__()
        actions = torch.tensor(sequences).flatten(1)
        actions[:, ::2] /= .3
        actions[:, 1::2] /= 1.5
        self.register_buffer('actions', actions, persistent=False)
        self.state = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, 192), nn.GELU())
        self.motion = nn.Linear(actions.shape[-1], 192)
        self.value = nn.Sequential(nn.Linear(192, 96), nn.GELU(), nn.Linear(96, 1))
        self.stop = nn.Linear(192, 1) if learn_stop else None

    def forward(self, features):
        state = self.state(features)
        candidates = self.motion(self.actions)
        scores = self.value(state[:, None, :] + candidates[None, :, :]).squeeze(-1)
        stop_logit = self.stop(state).squeeze(-1) if self.stop is not None else None
        return scores, stop_logit


def make_head(kind, input_dim):
    return ActionRanker(input_dim, LONG_SEQUENCES if kind == 'rank' else FINE_SEQUENCES,
                        learn_stop=kind == 'precision')


def load_heads(path, scene):
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    if scene in bundle['training_scenes'] or bundle['base_checkpoint'] != BASE_CHECKPOINT:
        raise ValueError('Evaluation scene overlaps training or wrong encoder checkpoint')
    heads = {}
    for kind in ('rank', 'precision'):
        heads[kind] = {}
        for seed in SEEDS:
            head = make_head(kind, bundle['input_dims'][kind])
            head.load_state_dict(bundle['heads'][kind][str(seed)])
            heads[kind][seed] = head.cuda().eval()
    return heads
