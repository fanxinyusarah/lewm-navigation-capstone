"""Check archived trajectory prefixes and aggregate replayed visual stops."""

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean, quantiles


POLICIES = ('oracle', 'latent', 'learned')


def checked_rows(raw, archive, fit, count):
    if (raw['scene'] != archive['scene'] or raw['scene'] in fit['training_scenes']
            or raw['base_checkpoint'] != archive['base_checkpoint'] or raw['base_checkpoint'] != fit['base_checkpoint']
            or raw['stride_gate'] != archive['gate'] or len(raw['episodes']) != count
            or len(archive['episodes']) < count
            or len({tuple(row['start_position']) for row in raw['episodes']}) != count):
        raise ValueError('Calibration or scene metadata mismatch')
    rows = []
    for index, (row, old) in enumerate(zip(raw['episodes'], archive['episodes'])):
        if row['episode'] != index or any(row[key] != old[key] for key in (
                'episode', 'start_position', 'goal_position', 'initial_distance_m', 'history_hashes', 'goal_hash')):
            raise ValueError(f'Visual stop task {index} differs from archive')
        reference = old['policies']['latent']
        steps = row['steps']
        check_count = len(reference['steps'])
        if len(steps) != 20 or steps[:check_count] != reference['steps']:
            raise ValueError(f'Visual stride prefix differs on task {index}')
        switch = row['first_switch']
        prior_switch = switch if switch is not None and switch['decision'] < check_count else None
        if prior_switch != reference['first_switch']:
            raise ValueError('Stride gate switch differs')
        distances = [row['initial_distance_m'], *(step['euclidean_distance_m'] for step in steps)]
        if not all(math.isfinite(d) and d >= 0 for d in distances):
            raise ValueError('Invalid measured distances')
        first_hit = next((i for i, d in enumerate(distances) if d < .12), None)
        expected_hit = check_count if reference['steps'][-1]['euclidean_distance_m'] < .12 else None
        if first_hit != expected_hit:
            raise ValueError('Archived first arrival differs from replay')
        entry = {}
        for policy in POLICIES:
            if policy == 'oracle':
                decision = first_hit
            else:
                scores = row['stop_scores'][policy]
                if len(scores) != 21 or not all(math.isfinite(v) for v in scores):
                    raise ValueError('Invalid visual stop scores')
                threshold = fit['calibration'][policy]['threshold']
                decision = next((i for i, value in enumerate(scores) if value >= threshold), None)
            halted_distance = distances[decision] if decision is not None else None
            wrong = halted_distance is not None and halted_distance >= .12
            right = halted_distance is not None and halted_distance < .12
            entry[policy] = {
                'correct': right, 'false': wrong, 'no_stop': decision is None,
                'false_12_to_20cm': wrong and halted_distance < .20,
                'ever_in_range_before_stop': any(d < .12 for d in distances[:decision + 1]) if decision is not None else first_hit is not None,
                'route_entered_range': first_hit is not None,
                'missed_arrival': (decision is None and first_hit is not None) or
                                  (wrong and first_hit is not None and first_hit < decision),
                'stop_distance_m': halted_distance,
            }
        rows.append(entry)
    return rows


def aggregate(rows):
    output = {'episodes': len(rows), 'policies': {}}
    for policy in POLICIES:
        values = [row[policy] for row in rows]
        counts = {key: sum(row[key] for row in values) for key in values[0] if key != 'stop_distance_m'}
        stop_distances = [row['stop_distance_m'] for row in values if row['stop_distance_m'] is not None]
        output['policies'][policy] = {'counts': counts, 'mean_stop_distance_m': mean(stop_distances) if stop_distances else None}
    rng = random.Random(42)
    n = len(rows)
    draws = [rng.choices(range(n), k=n) for _ in range(10000)] if n > 1 else []
    for metric in ('correct', 'false'):
        differences = [int(row['learned'][metric]) - int(row['latent'][metric]) for row in rows]
        bounds = quantiles([sum(differences[i] for i in draw) / n for draw in draws], n=40) if draws else None
        output['learned_minus_latent_' + metric] = {
            'difference': mean(differences), 'paired_95ci': [bounds[0], bounds[-1]] if bounds else None,
        }
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('run', 'archive', 'fit', 'output'):
        parser.add_argument('--' + arg, type=Path, required=True)
    parser.add_argument('--episodes', type=int, required=True)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('Episode count must be positive')
    raw, archive, fit = [json.loads(path.read_text()) for path in (args.run, args.archive, args.fit)]
    rows = checked_rows(raw, archive, fit, args.episodes)
    output = {'scene': raw['scene'], 'all': aggregate(rows), 'previous_first40': aggregate(rows[:40]),
              'other60': aggregate(rows[40:]) if len(rows) > 40 else None,
              'note': 'Visual STOP uses observations up to the first threshold crossing, including a final '
                      'check after 20 moves. Each policy follows the same motion prefix until it stops. '
                      'Oracle labels and physical distances are used for evaluation only.'}
    with args.output.open('x') as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
        handle.write('\n')
