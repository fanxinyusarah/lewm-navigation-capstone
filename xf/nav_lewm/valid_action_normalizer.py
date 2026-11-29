"""Fit action z-scores on non-terminal training rows only."""
import h5py
import numpy as np
import stable_pretraining as spt
import torch
from utils import ZScoreNormalizer


def valid_action_normalizer(dataset, h5_path):
    action = np.asarray(dataset.get_col_data('action'))
    with h5py.File(str(h5_path), 'r') as h:
        terminal = np.asarray(h['ep_offset'][:]) + np.asarray(h['ep_len'][:]) - 1
        if len(h['action']) != len(action):
            raise ValueError('loaded action rows do not match HDF5 rows')
        if not np.allclose(action[terminal], 0):
            raise ValueError('terminal actions not consistently zero padded')
    valid = np.isfinite(action).all(axis=1)
    valid[terminal] = False
    values = torch.from_numpy(action[valid].copy())
    mean, std = values.mean(0, keepdim=True), values.std(0, keepdim=True)
    if not torch.isfinite(std).all() or (std <= 1e-6).any():
        raise ValueError('invalid action statistics')
    print('NONTERMINAL_ACTION_STATS', int(valid.sum()), mean.tolist(), std.tolist(), flush=True)
    return spt.data.transforms.WrapTorchTransform(ZScoreNormalizer(mean, std), source='action', target='action')
