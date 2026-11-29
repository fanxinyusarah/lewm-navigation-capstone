"""Summarize held-out navigation with the episode as the paired comparison unit."""

import argparse
import json
from pathlib import Path

import numpy as np

from goal_feature_policy import SEEDS


def summarize(episodes, variant_names=('rgb', 'rgb_lewm')):
    expected = {f'{variant}_{seed}' for variant in variant_names for seed in SEEDS}
    if len(episodes) < 2 or len({tuple(episode['start']) for episode in episodes}) != len(episodes):
        raise ValueError('Expected distinct paired episodes')
    for episode in episodes:
        if set(episode['policies']) != expected:
            raise ValueError('Missing or unexpected policies')
        for policy in episode['policies'].values():
            distances = np.asarray([step['distance_m'] for step in policy['steps']])
            if not 1 <= len(distances) <= 20 or not np.isfinite(distances).all():
                raise ValueError('Invalid trajectory')
            if (distances.min() != policy['closest_distance_m'] or distances[-1] != policy['final_distance_m']
                    or bool(distances.min() < 0.12) != policy['reached_0_12m']
                    or bool(distances.min() < 0.5) != policy['reached_0_5m']):
                raise ValueError('Trajectory and recorded metrics disagree')
    rng = np.random.default_rng(42)
    draws = rng.integers(len(episodes), size=(10000, len(episodes)))
    summary = {}
    for metric in ('reached_0_5m', 'reached_0_12m', 'closest_distance_m', 'final_distance_m'):
        values = {}
        for variant in variant_names:
            values[variant] = np.asarray([[episode['policies'][f'{variant}_{seed}'][metric]
                                            for seed in SEEDS] for episode in episodes], dtype=float)
        delta = (values['rgb_lewm'] - values['rgb']).mean(axis=1)
        summary[metric] = {
            'means': {variant: float(matrix.mean()) for variant, matrix in values.items()},
            'seed_means': {variant: dict(zip(map(str, SEEDS), matrix.mean(axis=0).tolist()))
                           for variant, matrix in values.items()},
            'mean_difference': float(delta.mean()),
            'paired_episode_bootstrap_95ci': np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist(),
        }
    return {'episodes': len(episodes), 'metrics': summary}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = {'note': 'DINOv2 + LeWM minus DINOv2. Episode bootstrap conditional on two selected scenes '
                      'and fixed encoder, averaging the three policy seeds per episode.', 'scenes': {}}
    for path in args.inputs:
        data = json.loads(path.read_text())
        if data['scene'] in output['scenes']:
            raise ValueError(f'Duplicate scene: {data["scene"]}')
        output['scenes'][data['scene']] = summarize(data['episodes'])
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
