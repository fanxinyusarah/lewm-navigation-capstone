"""Compare stride policies using the identical RGB-D stopping criterion."""

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean, quantiles


RADIUS = .12
CONDITIONS = ('original_stride', 'visual_stride')


def checked_routes(normal, switched, archive):
    for key in ('scene', 'base_checkpoint'):
        if not normal[key] == switched[key] == archive[key]:
            raise ValueError('Route metadata differs')
    if not normal['stride_gate'] == switched['stride_gate'] == archive['gate']:
        raise ValueError('Wrong visual switch checkpoint')
    count = len(normal['episodes'])
    if not 1 <= count <= 100 or len(switched['episodes']) != 100 or len(archive['episodes']) != 100:
        raise ValueError('Incorrect archived or evaluated task count')
    rows = []
    for i, (original, visual, prior) in enumerate(zip(normal['episodes'], switched['episodes'], archive['episodes'])):
        if any(not original[k] == visual[k] == prior[k] for k in
               ('episode', 'start_position', 'goal_position', 'goal_hash')) or original['episode'] != i:
            raise ValueError('Starts or goals differ')
        if (original['history_hashes'] != prior['history_hashes'] or original['first_switch'] is not None
                or original['initial_distance_m'] != prior['initial_distance_m']):
            raise ValueError('Original-stride observations or stride changed')
        estimates = {'original_stride': original['pnp_m'],
                     'visual_stride': [signal['pnp_m'] for signal in visual['signals']]}
        distances = {'original_stride': original['distances'], 'visual_stride': visual['distances']}
        if original['distances'] != [original['initial_distance_m'], *(s['euclidean_distance_m'] for s in original['steps'])]:
            raise ValueError('Original-stride trajectory and labels differ')
        for method, policy in zip(CONDITIONS, ('normal', 'latent')):
            archived_steps = prior['policies'][policy]['steps']
            prefix = [prior['initial_distance_m'], *(s['euclidean_distance_m'] for s in archived_steps)]
            full = distances[method]
            if (len(full) != 21 or len(estimates[method]) != 21 or full[:len(prefix)] != prefix
                    or not all(d >= 0. and math.isfinite(d) for d in full)
                    or any(x is not None and (x < 0. or not math.isfinite(x)) for x in estimates[method])):
                raise ValueError('Trajectories or range estimates invalid')
            first_hit = next((i for i, d in enumerate(full) if d < RADIUS), None)
            expected_hit = len(archived_steps) if prefix[-1] < RADIUS else None
            if first_hit != expected_hit or (policy == 'normal' and original['steps'][:len(archived_steps)] != archived_steps):
                raise ValueError('Recorded first arrival or normal path differs from archive')
        rows.append({name: (distances[name], estimates[name]) for name in CONDITIONS})
    return rows


def assess(rows, threshold):
    outcome = {name: [] for name in CONDITIONS}
    for row in rows:
        for name, (distances, estimates) in row.items():
            first_stop = next((i for i, value in enumerate(estimates) if value is not None and value <= threshold), None)
            stop_error = distances[first_stop] if first_stop is not None else None
            reached = min(distances) < RADIUS
            outcome[name].append({
                'correct': stop_error is not None and stop_error < RADIUS,
                'false': stop_error is not None and stop_error >= RADIUS,
                'no_stop': first_stop is None, 'oracle_reachable': reached,
                'valid_estimate_at_arrival': any(d < RADIUS and x is not None for d, x in zip(distances, estimates)),
            })
    measures = {name: {metric: sum(row[metric] for row in cases) for metric in cases[0]}
                for name, cases in outcome.items()}
    n = len(rows)
    rng = random.Random(42)
    draws = [rng.choices(range(n), k=n) for _ in range(10000)] if n > 1 else []
    effects = {}
    for metric in ('correct', 'false', 'oracle_reachable'):
        difference = [int(v[metric]) - int(a[metric])
                      for v, a in zip(outcome['visual_stride'], outcome['original_stride'])]
        interval = quantiles([sum(difference[i] for i in draw) / n for draw in draws], n=40) if draws else None
        effects[metric] = {'delta': mean(difference), 'paired_95ci': [interval[0], interval[-1]] if interval else None}
    return {'episodes': n, 'threshold_m': threshold, 'counts': measures, 'visual_minus_original': effects}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('normal', 'switched', 'archive', 'calibration', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    normal, switched, archive, fit = [json.loads(path.read_text()) for path in
                                     (args.normal, args.switched, args.archive, args.calibration)]
    if fit['base_checkpoint'] != normal['base_checkpoint'] or fit['stride_gate'] != normal['stride_gate']:
        raise ValueError('Expected the independent training-scene calibration')
    rows = checked_routes(normal, switched, archive)
    calibrated_threshold = -fit['calibration']['depth_pnp_calibrated']['threshold']
    output = {'scene': normal['scene'],
              'fixed_12cm': {'all': assess(rows, RADIUS), 'newer60': assess(rows[40:], RADIUS) if len(rows) > 40 else None},
              'conservative': {'all': assess(rows, calibrated_threshold),
                               'newer60': assess(rows[40:], calibrated_threshold) if len(rows) > 40 else None},
              'note': 'Both arms use the same SIFT RGB-D rule to STOP, including a final check after 20 moves. '
                      'Full traces are paired by start and goal, and truncated at each first STOP for scoring. '
                      'The goal radius is fixed at 0.12 m. The conservative threshold was calibrated previously.'}
    with args.output.open('x') as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
        handle.write('\n')
