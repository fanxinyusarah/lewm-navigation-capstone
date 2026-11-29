"""Compare checkpoint stages and prediction inputs on identical simulator candidates."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def paired_summary(values):
    rng = np.random.default_rng(42)
    indices = rng.integers(len(values), size=(10000, len(values)))
    lower, upper = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
    return {'mean': float(values.mean()), 'episode_bootstrap_95ci': [float(lower), float(upper)]}


def evaluate(data):
    episodes = data['episodes']
    if data['epochs'] != [3, 10] or len(episodes) < 2:
        raise ValueError('Expected epochs 3 and 10 and at least two episodes')
    if len({tuple(episode['start']) for episode in episodes}) != len(episodes):
        raise ValueError('Expected distinct starting positions')
    methods = {
        'commands': 'predicted_goal_scores',
        'end_image': 'actual_goal_scores',
        'realized_actions': 'realized_action_goal_scores',
        'observed_history': 'observed_history_goal_scores',
    }
    error_fields = {
        'commands': 'prediction_mse',
        'realized_actions': 'realized_action_prediction_mse',
        'observed_history': 'observed_history_prediction_mse',
    }
    expected_seeds = {'3072', '1', '2'}
    result = {}
    for horizon in ('2', '4'):
        rows = defaultdict(list)
        errors = defaultdict(list)
        expected_models = set(episodes[0]['models'])
        score_fields = next(iter(episodes[0]['models'].values()))[horizon]
        available = {name: key for name, key in methods.items() if key in score_fields}
        for episode in episodes:
            candidates = episode['outcomes'][horizon]
            distances = np.asarray([item['end_distance_m'] for item in candidates])
            if distances.shape != (36,) or not np.isfinite(distances).all() or set(episode['models']) != expected_models:
                raise ValueError('Candidate or checkpoint mismatch')
            models = defaultdict(dict)
            model_errors = defaultdict(dict)
            for name, checkpoint in episode['models'].items():
                match = re.fullmatch(r'own_b1_rollout2_10k_(control|rollout)_s(\d+)_\d+/weights_epoch_(3|10)\.pt', name)
                if match is None:
                    raise ValueError(f'Unexpected model name: {name}')
                group, seed, epoch = match.groups()
                model_scores = checkpoint[horizon]
                for method, key in available.items():
                    scores = np.asarray(model_scores[key])
                    if scores.shape != distances.shape or not np.isfinite(scores).all():
                        raise ValueError(f'Invalid scores for {name} at horizon {horizon}')
                    bucket = models[group, epoch, method]
                    if seed in bucket:
                        raise ValueError(f'Duplicate model seed: {name}')
                    bucket[seed] = distances[scores.argmin()]
                    if method in error_fields:
                        mse = np.asarray(model_scores[error_fields[method]])
                        if mse.shape != distances.shape or not np.isfinite(mse).all() or (mse < 0).any():
                            raise ValueError(f'Invalid prediction errors for {name} at horizon {horizon}')
                        model_errors[group, epoch, method][seed] = mse.mean()
            for key, values in models.items():
                if set(values) != expected_seeds:
                    raise ValueError(f'Incomplete seed coverage: {key}')
                rows[key].append(np.mean(list(values.values())))
            for key, values in model_errors.items():
                errors[key].append(np.mean(list(values.values())))
        groups = {}
        for group in ('control', 'rollout'):
            distances = {epoch: {method: np.array(rows[group, epoch, method]) for method in available}
                         for epoch in ('3', '10')}
            groups[group] = {
                'mean_selected_distance_m': {epoch: {method: float(v.mean()) for method, v in d.items()}
                                             for epoch, d in distances.items()},
                'epoch10_minus_epoch3_m': {method: paired_summary(distances['10'][method] - distances['3'][method])
                                           for method in available},
                'input_contrasts_m': {},
                'mean_candidate_prediction_mse': {},
                'prediction_mse_input_contrasts': {},
            }
            for epoch, values in distances.items():
                contrasts = [('end_image', 'commands'), ('realized_actions', 'commands'),
                             ('observed_history', 'realized_actions'), ('end_image', 'observed_history')]
                groups[group]['input_contrasts_m'][epoch] = {
                    f'{right}_minus_{left}': paired_summary(values[right] - values[left])
                    for right, left in contrasts if right in values and left in values
                }
                epoch_errors = {method: np.array(errors[group, epoch, method])
                                for method in values if method in error_fields}
                groups[group]['mean_candidate_prediction_mse'][epoch] = {
                    method: float(value.mean()) for method, value in epoch_errors.items()
                }
                groups[group]['prediction_mse_input_contrasts'][epoch] = {
                    f'{right}_minus_{left}': paired_summary(epoch_errors[right] - epoch_errors[left])
                    for right, left in contrasts if right in epoch_errors and left in epoch_errors
                }
        result[horizon] = groups
    return {'episodes': len(episodes), 'horizons': result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', type=Path, nargs='+')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = {'note': 'Lower selected endpoint distance is better. Intervals resample common episodes '
                      'after averaging matched model seeds. Realized actions and simulator images are retrospective references.',
              'scenes': {}}
    for path in args.files:
        data = json.loads(path.read_text())
        if data['scene'] in output['scenes']:
            raise ValueError(f'Duplicate scene: {data["scene"]}')
        output['scenes'][data['scene']] = evaluate(data)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
