"""Check the archived stride controls and score paired evaluation cohorts."""

import argparse
import itertools
import json
import math
import random
from pathlib import Path
from statistics import mean, quantiles


POLICIES = ('normal', 'oracle', 'always_short', 'latent', 'learned', 'learned_confirmed')
CONTROLS = tuple(itertools.product((.25, .30), (-1., 0., 1.)))


def checked_rows(raw, archive, calibration, episode_count):
    if (raw['scene'] != archive['scene'] or raw['scene'] in calibration['training_scenes']
            or raw['base_checkpoint'] != archive['base_checkpoint']
            or raw['base_checkpoint'] != calibration['base_checkpoint'] or len(raw['episodes']) != episode_count):
        raise ValueError('Incompatible archive, gate, or evaluation scene')
    if len(archive['episodes']) != 40 or len({tuple(row['start_position']) for row in raw['episodes']}) != episode_count:
        raise ValueError('Missing archived states or repeated evaluation starts')
    rows = []
    for index, episode in enumerate(raw['episodes']):
        policies = episode['policies']
        if episode['episode'] != index or set(policies) != set(POLICIES):
            raise ValueError('Unexpected episode or policy')
        if index < len(archive['episodes']):
            old = archive['episodes'][index]
            keys = ('episode', 'start_position', 'goal_position', 'goal_hash', 'history_hashes')
            if any(episode[key] != old[key] for key in keys):
                raise ValueError('Baseline start or goal differs')
            normal = old['baseline']['steps']
            near = old.get('near')
            oracle = normal if near is None else normal[:near['entry_step']] + near['short']['steps']
            if policies['normal']['steps'] != normal or policies['oracle']['steps'] != oracle:
                raise ValueError(f'Archived trajectory mismatch on episode {index}')
        row = {}
        for policy, trace in policies.items():
            path, switch = trace['steps'], trace['first_switch']
            distances = [step['euclidean_distance_m'] for step in path]
            if (not 1 <= len(distances) <= 20 or not all(math.isfinite(d) and d >= 0 for d in distances)
                    or any(d < .12 for d in distances[:-1]) or len(distances) < 20 and distances[-1] >= .12):
                raise ValueError('Invalid distance or stopping behavior')
            prior = [episode['initial_distance_m'], *distances[:-1]]
            first_near = next((i for i, remaining in enumerate(prior) if remaining < .5), None)
            decision = switch['decision'] if switch is not None else None
            if decision is not None and (not 0 <= decision < len(path) or switch['distance_m'] != prior[decision]):
                raise ValueError('Switch position differs from trace')
            if ((policy == 'normal' and switch is not None) or (policy == 'always_short' and decision != 0)
                    or (policy == 'oracle' and decision != first_near)):
                raise ValueError('Incorrect fixed or oracle switch')
            for i, step in enumerate(path):
                candidate = step['candidate_index']
                if not 0 <= candidate < 36:
                    raise ValueError('Unknown action candidate')
                length, turn = CONTROLS[candidate // 6]
                if decision is not None and i >= decision:
                    length *= .4
                if (step['command_distance_m'], step['turn']) != (length, turn):
                    raise ValueError('Unexpected stride or turn')
            row[policy] = {
                'reach_0_12m': min(distances) < .12, 'reach_0_5m': min(distances) < .5,
                'closest_m': min(distances), 'switch': switch is not None,
                'early': decision is not None and (first_near is None or decision < first_near),
                'outside_switch': decision is not None and prior[decision] >= .5,
                'near_opportunity': first_near is not None,
                'missed': decision is None and first_near is not None,
            }
        rows.append(row)
    return rows


def aggregate(rows):
    n = len(rows)
    rng = random.Random(42)
    draws = [rng.choices(range(n), k=n) for _ in range(10000)] if n > 1 else []
    data = {'episodes': n, 'policies': {}}
    for policy in POLICIES:
        selected = [row[policy] for row in rows]
        deltas = [int(row[policy]['reach_0_12m']) - int(row['normal']['reach_0_12m']) for row in rows]
        bounds = quantiles([sum(deltas[i] for i in draw) / n for draw in draws], n=40) if draws else None
        counts = {key: sum(row[key] for row in selected) for key in
                  ('reach_0_12m', 'reach_0_5m', 'switch', 'early', 'outside_switch', 'near_opportunity', 'missed')}
        data['policies'][policy] = {
            'counts': counts, 'reach_0_12m': counts['reach_0_12m'] / n, 'reach_0_5m': counts['reach_0_5m'] / n,
            'mean_closest_m': mean(row['closest_m'] for row in selected), 'delta_vs_normal': mean(deltas),
            'paired_95ci': [bounds[0], bounds[-1]] if bounds else None,
        }
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'archive', 'calibration', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--episodes', required=True, type=int)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('Expected a positive episode count')
    raw, archive, calibration = [json.loads(p.read_text()) for p in (args.run, args.archive, args.calibration)]
    rows = checked_rows(raw, archive, calibration, args.episodes)
    result = {'scene': raw['scene'], 'all': aggregate(rows), 'archived_tasks': aggregate(rows[:40]),
              'new_tasks': aggregate(rows[40:]) if len(rows) > 40 else None,
              'note': 'Early switching precedes the first true near-goal decision on that policy’s path. '
                      'Missed switches count paths with a true near-goal decision and no switch. '
                      'Bootstrap pairs by episode within each scene. Simulator-distance stopping is shared.'}
    with args.output.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
