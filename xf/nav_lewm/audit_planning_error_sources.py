"""Decompose selected endpoint distance using saved paired candidate evaluations."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


METRICS = (
    'predicted_choice_m', 'actual_image_choice_m', 'best_endpoint_m',
    'predicted_minus_actual_image_m', 'actual_image_minus_best_m',
)


def candidate_data(outcomes, horizon):
    commands = np.asarray([item['nominal'] for item in outcomes])
    realized = np.asarray([item['realized'] for item in outcomes])
    distances = np.asarray([item['end_distance_m'] for item in outcomes])
    if (commands.shape != (36, horizon, 2) or realized.shape != (36, horizon, 3)
            or not all(np.isfinite(x).all() for x in (commands, realized, distances))):
        raise ValueError('Invalid candidate outcomes')
    length, turn = commands[..., 0], np.deg2rad(10 * commands[..., 1])
    nominal_xy = np.stack([length * np.cos(turn), length * np.sin(turn)], axis=-1)
    translation_error = np.linalg.norm(realized[..., :2] - nominal_xy, axis=-1)
    yaw_error = (realized[..., 2] - turn + np.pi) % (2 * np.pi) - np.pi
    aligned = ((translation_error <= 0.01) & (abs(yaw_error) <= np.deg2rad(1))).all(axis=1)
    return distances, aligned


def summarize(data):
    episodes = data['episodes']
    if len(episodes) < 2 or len({episode['episode'] for episode in episodes}) != len(episodes):
        raise ValueError('Expected distinct episodes')
    results = {}
    for horizon in (2, 4):
        horizon_key = str(horizon)
        rows = defaultdict(list)
        counts = []
        expected_models = set(episodes[0]['models'])
        for episode in episodes:
            if set(episode['models']) != expected_models:
                raise ValueError('Checkpoints differ across episodes')
            distances, aligned = candidate_data(episode['outcomes'][horizon_key], horizon)
            counts.append(int(aligned.sum()))
            for subset, mask in [('all', np.ones_like(aligned)), ('matched_motion', aligned)]:
                if mask.sum() < 2:
                    continue
                endpoint = distances[mask]
                per_group = defaultdict(list)
                for name, horizons in episode['models'].items():
                    checkpoint = re.fullmatch(
                        r'own_b1_rollout2_10k_(control|rollout)_s\d+_\d+(?:/weights_epoch_(\d+)\.pt)?', name
                    )
                    if checkpoint is None:
                        raise ValueError(f'Unexpected checkpoint name: {name}')
                    group, epoch = checkpoint.group(1), checkpoint.group(2) or '10'
                    scores = horizons[horizon_key]
                    pred, actual = (np.asarray(scores[key]) for key in ('predicted_goal_scores', 'actual_goal_scores'))
                    if any(x.shape != distances.shape or not np.isfinite(x).all() for x in (pred, actual)):
                        raise ValueError('Invalid model scores')
                    pred_choice = endpoint[pred[mask].argmin()]
                    actual_choice = endpoint[actual[mask].argmin()]
                    best = endpoint.min()
                    per_group[group, epoch].append([pred_choice, actual_choice, best,
                                                    pred_choice - actual_choice, actual_choice - best])
                for (group, epoch), values in per_group.items():
                    if len(values) != 3:
                        raise ValueError('Expected three checkpoints per group and epoch')
                    rows[f'{group}_epoch_{epoch}', subset].append(np.mean(values, axis=0))
        results[horizon_key] = {'mean_motion_matched_candidates': float(np.mean(counts)), 'groups': {}}
        for (group, subset), values in rows.items():
            values = np.asarray(values)
            rng = np.random.default_rng(42)
            draws = rng.integers(len(values), size=(10000, len(values)))
            intervals = np.quantile(values[draws].mean(axis=1), [0.025, 0.975], axis=0).T
            results[horizon_key]['groups'].setdefault(group, {})[subset] = {
                'episodes': len(values),
                'means': dict(zip(METRICS, values.mean(axis=0).tolist())),
                'episode_bootstrap_95ci': dict(zip(METRICS, intervals.tolist())),
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = {'note': 'Actual endpoint image and realized motion are available retrospectively. '
                      'Motion matching filters candidates per episode and does not isolate a causal effect. '
                      'Intervals resample episodes within a scene after averaging the three seeds.', 'scenes': {}}
    for path in args.inputs:
        data = json.loads(path.read_text())
        if data['scene'] in result['scenes']:
            raise ValueError(f'Duplicate scene {data["scene"]}')
        result['scenes'][data['scene']] = summarize(data)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
