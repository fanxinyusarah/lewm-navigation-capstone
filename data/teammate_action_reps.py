"""Action representations aligned with the teammate's published definitions.

Input is this project's local base x/y/yaw. The axis transform to teammate
forward/left/yaw was checked on sampled MP3D trajectories, not on Habitat.
"""
import numpy as np


def canonical(base_actions):
    x = np.asarray(base_actions, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError('expected finite [N,3] actions')
    return np.stack((x[:, 1], -x[:, 0], x[:, 2]), axis=1)


def fit_edges(xyt, valid, bins=(3, 5, 7)):
    x = np.asarray(xyt, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    if x.ndim != 2 or x.shape[1] != 3 or valid.shape != (len(x),) or not valid.any():
        raise ValueError('invalid bin-fitting data')
    return [np.quantile(x[valid, i], np.arange(1, n) / n).astype(np.float32) for i, n in enumerate(bins)]


def encode(xyt, representation, stride=8, edges=None):
    a = np.asarray(xyt, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all() or stride < 1:
        raise ValueError('invalid canonical actions or stride')
    if representation == 'xy':
        return a[:, :2].copy()
    if representation == 'xyt':
        return a.copy()
    if representation == 'xysc':
        return np.column_stack((a[:, :2], np.sin(a[:, 2]), np.cos(a[:, 2]))).astype('f4')
    if representation == 'disc':
        tau = np.deg2rad(1.25 * stride)
        cls = np.where(a[:, 2] >= tau, 2, np.where(a[:, 2] <= -tau, 3,
                       np.where(np.linalg.norm(a[:, :2], axis=1) < .02, 0, 1)))
        return np.eye(4, dtype='f4')[cls]
    if representation == 'dbin':
        if edges is None or len(edges) != 3:
            raise ValueError('dbin requires train-fitted edges')
        return np.concatenate([np.eye(len(edge) + 1, dtype='f4')[np.digitize(a[:, i], edge)]
                               for i, edge in enumerate(edges)], axis=1)
    raise ValueError(f'unsupported representation: {representation}')
