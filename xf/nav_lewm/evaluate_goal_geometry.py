"""Compare first STOP decisions for geometry scores on verified visual-stride routes."""

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean, quantiles

import torch

from fit_goal_geometry import score_episodes
from local_goal_geometry import SCORE_NAMES
from navigation_controls import BASE_CHECKPOINT, STOP_RADIUS


def tally(rows, cohort):
    n = len(cohort)
    rng = random.Random(42)
    draws = [rng.choices(cohort, k=n) for _ in range(10000)] if n > 1 else []
    report = {'episodes': n, 'methods': {}}
    for name, values in rows.items():
        selected = [values[i] for i in cohort]
        counts = {metric: sum(row[metric] for row in selected) for metric in
                  ('correct', 'false', 'no_stop', 'false_12_to_20cm', 'valid_signal_at_arrival')}
        deltas = [int(x['correct']) - int(b['correct']) for x, b in zip(values, rows['old_latent'])]
        interval = quantiles([sum(deltas[i] for i in sample) / n for sample in draws], n=40) if draws else None
        report['methods'][name] = {
            'counts': counts, 'correct_delta_vs_old_latent': mean(deltas[i] for i in cohort),
            'paired_95ci': [interval[0], interval[-1]] if interval else None,
        }
    return report


def evaluate(raw, archive, old_fit, bundle):
    scene = raw['scene']
    if (scene != archive['scene'] or scene in bundle['training_scenes']
            or any(x['base_checkpoint'] != BASE_CHECKPOINT for x in (raw, archive, old_fit, bundle))
            or raw['stride_gate'] != archive['stride_gate'] or raw['stride_gate'] != bundle['stride_gate']
            or len(raw['episodes']) > len(archive['episodes'])):
        raise ValueError('Evaluation metadata mismatch')
    new_scores, distances = score_episodes(raw['episodes'], bundle['weights'])
    if not torch.isfinite(distances).all():
        raise ValueError('Invalid measured distances')
    rows = {name: [] for name in ('oracle', 'old_latent', 'old_learned', *SCORE_NAMES)}
    for index, (case, previous) in enumerate(zip(raw['episodes'], archive['episodes'])):
        expected = [previous['initial_distance_m'], *(step['euclidean_distance_m'] for step in previous['steps'])]
        if (case['episode'] != index or case['episode'] != previous['episode'] or case['distances'] != expected
                or any(case[k] != previous[k] for k in ('start_position', 'goal_position', 'goal_hash'))):
            raise ValueError(f'Geometry labels differ from verified route {index}')
        reached = next((i for i, d in enumerate(expected) if d < STOP_RADIUS), None)
        for name in rows:
            valid_at_arrival = reached is not None
            if name == 'oracle':
                first = reached
            elif name.startswith('old_'):
                old = name.removeprefix('old_')
                threshold = old_fit['calibration'][old]['threshold']
                first = next((i for i, value in enumerate(previous['stop_scores'][old]) if value >= threshold), None)
            else:
                scores, valid = new_scores[name]
                threshold = bundle['calibration'][name]['threshold']
                if not math.isfinite(threshold) or not torch.isfinite(scores[index]).all():
                    raise ValueError('Nonfinite geometry score')
                valid_at_arrival = (valid[index] & (distances[index] < STOP_RADIUS)).any().item()
                hits = (valid[index] & (scores[index] >= threshold)).nonzero()
                first = int(hits[0]) if len(hits) else None
            d = expected[first] if first is not None else None
            rows[name].append({'correct': d is not None and d < STOP_RADIUS,
                               'false': d is not None and d >= STOP_RADIUS, 'no_stop': d is None,
                               'false_12_to_20cm': d is not None and STOP_RADIUS <= d < .20,
                               'valid_signal_at_arrival': valid_at_arrival})
    depth_scores, depth_valid = new_scores['depth_pnp_12cm']
    near = (distances < .5) & depth_valid
    count = len(raw['episodes'])
    return {'scene': scene, 'all': tally(rows, list(range(count))),
            'other60': tally(rows, list(range(40, count))) if count > 40 else None,
            'pnp_near_frames': int(near.sum()), 'total_near_frames': int((distances < .5).sum()),
            'pnp_near_mae_m': (-depth_scores[near] - distances[near]).abs().mean().item() if near.any() else None,
            'note': 'Same visual-stride motion traces, first STOP after up to 20 moves. RGB methods use only '
                    'image correspondences. PnP methods additionally use current-frame measured depth. '
                    'Confidence intervals pair by episode within each scene.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ('run', 'archive', 'old-fit', 'bundle', 'output'):
        parser.add_argument('--' + item, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    raw, archive, old_fit = [json.loads(path.read_text()) for path in (args.run, args.archive, args.old_fit)]
    bundle = torch.load(args.bundle, weights_only=True, map_location='cpu')
    result = evaluate(raw, archive, old_fit, bundle)
    with args.output.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
