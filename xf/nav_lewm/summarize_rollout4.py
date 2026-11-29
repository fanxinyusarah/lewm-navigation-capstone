"""Validate and summarize the paired navigation evaluations for four-step training."""

import argparse
import json
import math
import random
import re
from pathlib import Path
from statistics import mean, quantiles


VARIANTS = ('control', 'rollout2', 'rollout4')
SEEDS = (3072, 1, 2)
CHECKPOINT = re.compile(r'own_b1_rollout4_(control|rollout2|rollout4)_s(3072|1|2)_\d+_\d+/weights_epoch_10\.pt')


def model_key(name):
    match = CHECKPOINT.fullmatch(name)
    if not match:
        raise ValueError(f'Unexpected checkpoint: {name}')
    return match[1], int(match[2])


def paired_summary(episodes):
    values = {
        variant: [mean(ep[variant, seed] for seed in SEEDS) for ep in episodes]
        for variant in VARIANTS
    }
    rng = random.Random(42)
    draws = [rng.choices(range(len(episodes)), k=len(episodes)) for _ in range(10000)]
    contrasts = {}
    for control in VARIANTS[:-1]:
        delta = [trial - baseline for trial, baseline in zip(values['rollout4'], values[control])]
        interval = quantiles([mean(delta[i] for i in draw) for draw in draws], n=40, method='inclusive')
        contrasts[f'rollout4_minus_{control}'] = {'mean': mean(delta), 'paired_95ci': [interval[0], interval[-1]]}
    return {'means': {name: mean(rows) for name, rows in values.items()}, 'contrasts': contrasts}


def summarize_scene(rank, closed):
    episodes = rank['episodes']
    expected = {(variant, seed) for variant in VARIANTS for seed in SEEDS}
    if len(episodes) != 40 or len({tuple(ep['start']) for ep in episodes}) != 40 or set(closed) != expected:
        raise ValueError('Expected 40 distinct tasks and all nine checkpoints')
    if any(len(result['episodes']) != 40 or result['planning_horizon'] != 4 for result in closed.values()):
        raise ValueError('Missing trajectories or wrong planning horizon')
    ranking = {horizon: [] for horizon in ('2', '4')}
    reached = {threshold: [] for threshold in (.12, .5)}
    for i, episode in enumerate(episodes):
        models = {model_key(name): fields for name, fields in episode['models'].items()}
        if set(models) != expected:
            raise ValueError('Unpaired ranking models')
        for horizon, rows in ranking.items():
            candidates = episode['outcomes'][horizon]
            if [candidate['index'] for candidate in candidates] != list(range(36)):
                raise ValueError('Invalid candidate order')
            distances = [candidate['end_distance_m'] for candidate in candidates]
            if not all(math.isfinite(distance) for distance in distances):
                raise ValueError('Nonfinite ranking outcomes')
            row = {}
            for key, fields in models.items():
                scores = fields[horizon]['predicted_goal_scores']
                if len(scores) != 36 or not all(math.isfinite(score) for score in scores):
                    raise ValueError('Invalid scores')
                row[key] = distances[min(range(36), key=scores.__getitem__)]
            rows.append(row)
        closest = {}
        for key, result in closed.items():
            case = result['episodes'][i]
            if (case['episode'] != episode['episode'] or case['start_position'] != episode['start']
                    or case['goal_position'] != episode['goal'] or case['history_hashes'] != episode['history_hashes']
                    or case['goal_hash'] != episode['goal_hash']):
                raise ValueError('Closed-loop and ranking tasks differ')
            trajectory = case['policies']['model']
            distances = [step['euclidean_distance_m'] for step in trajectory['steps']]
            if (not 1 <= len(distances) <= 20 or not all(math.isfinite(d) for d in distances)
                    or distances[-1] != trajectory['final_distance_m']
                    or any(distance < .12 for distance in distances[:-1])
                    or (distances[-1] < .12) != trajectory['within_0_12m']):
                raise ValueError('Invalid trajectory')
            closest[key] = min(distances)
        for threshold, rows in reached.items():
            rows.append({key: dist < threshold for key, dist in closest.items()})
    return {
        'episodes': len(episodes),
        'selected_endpoint_m': {horizon: paired_summary(rows) for horizon, rows in ranking.items()},
        'closed_reached': {str(threshold): paired_summary(rows) for threshold, rows in reached.items()},
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predict', type=Path, nargs='+', required=True)
    parser.add_argument('--rank', type=Path, nargs='+', required=True)
    parser.add_argument('--closed', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    prediction_runs = [json.loads(path.read_text()) for path in args.predict]
    predictions = {model_key(data['model']): data for data in prediction_runs}
    if (len(prediction_runs) != len(VARIANTS) * len(SEEDS)
            or set(predictions) != {(variant, seed) for variant in VARIANTS for seed in SEEDS}
            or any(data['samples'] != 20000 or len(data['frame_horizons']) != 8 for data in predictions.values())):
        raise ValueError('Expected a 20,000-window, eight-step prediction evaluation for each model')
    prediction_metrics = {
        metric: {variant: [mean(predictions[variant, seed]['metrics'][metric][step] for seed in SEEDS)
                            for step in range(8)] for variant in VARIANTS}
        for metric in ('normalized_mse', 'matched_over_copy')
    }

    closed = {}
    for path in args.closed:
        data = json.loads(path.read_text())
        scene_models = closed.setdefault(data['scene'].split(' ', 1)[0], {})
        key = model_key(data['model'])
        if key in scene_models:
            raise ValueError('Duplicate model and scene')
        scene_models[key] = data
    scenes = {}
    for path in args.rank:
        data = json.loads(path.read_text())
        scene = data['scene']
        if scene in scenes:
            raise ValueError('Duplicate ranking scene')
        scenes[scene] = summarize_scene(data, closed[scene])
    if len(scenes) != 2 or set(scenes) != set(closed):
        raise ValueError('Expected two paired scenes')
    output = {
        'prediction_curves': prediction_metrics,
        'scenes': scenes,
        'note': 'Three matched training seeds per arm. Episode bootstrap conditional on sampled episodes and models. '
                'Four-step MPC uses repeated two-action patterns and simulator-based stopping at 0.12 m.',
    }
    with args.output.open('x') as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
        handle.write('\n')
