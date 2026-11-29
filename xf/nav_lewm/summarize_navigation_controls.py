"""Validate both interventions against the original simulator traces."""

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean, quantiles

from summarize_endpoint_heads import CANDIDATES, read


SEEDS = {'1', '2', '3072'}


def distances(trace):
    return [step['euclidean_distance_m'] for step in trace['steps']]


def paired(rows, reference, methods):
    rng = random.Random(42)
    draws = [rng.choices(range(len(rows)), k=len(rows)) for _ in range(10000)] if len(rows) > 1 else []
    output = {}
    for metric in rows[0]:
        results = rows[0][metric]
        comparisons = {}
        for method in methods:
            difference = [row[metric][method] - row[metric][reference] for row in rows]
            bounds = quantiles([mean(difference[i] for i in draw) for draw in draws], n=40) if draws else None
            comparisons[method] = {'difference': mean(difference),
                                   'paired_95ci': [bounds[0], bounds[-1]] if bounds else None}
        output[metric] = {'means': {key: mean(row[metric][key] for row in rows) for key in results},
                          'vs_' + reference: comparisons}
    return output


def summarize(run, baseline, ranking, fit, count):
    if (run['scene'] != ranking['scene'] or run['scene'] != baseline['scene'].split()[0]
            or run['scene'] in fit['training_scenes'] or run['base_checkpoint'] != baseline['model']
            or len(run['episodes']) != count or min(len(ranking['episodes']), len(baseline['episodes'])) < count):
        raise ValueError('Incompatible experiment or held-out scene metadata')
    rank_rows, near_rows, stop_rows = [], [], []
    for case, standard, ref in zip(run['episodes'], baseline['episodes'], ranking['episodes']):
        if (any(case[key] != standard[key] for key in ('episode', 'start_position', 'goal_position', 'goal_hash', 'history_hashes'))
                or case['start_position'] != ref['start'] or case['goal_position'] != ref['goal']
                or case['goal_hash'] != ref['goal_hash'] or case['history_hashes'] != ref['history_hashes']):
            raise ValueError('Starts or goals differ')
        archived = standard['policies']['model']['steps']
        if archived != [{k: v for k, v in step.items() if k != 'candidate_index'} for step in case['baseline']['steps']]:
            raise ValueError('Original trajectory does not reproduce')
        endpoints = ref['outcomes']['4']
        if [row['nominal'] for row in endpoints] != CANDIDATES or set(case['rank']) != SEEDS:
            raise ValueError('Candidate order or model seeds differ')
        row = {'selected_endpoint_m': {}, 'reach_0_12m': {}, 'reach_0_5m': {}}
        for name, variants in (('original', [case['baseline']]), ('ranker', list(case['rank'].values()))):
            selected, near, strict = [], [], []
            for trace in variants:
                scores = trace['initial_scores']
                steps = trace['steps']
                d = distances(trace)
                if (len(scores) != 36 or not all(math.isfinite(v) for v in scores)
                        or not 1 <= len(steps) <= 20 or not all(math.isfinite(v) for v in d)):
                    raise ValueError('Invalid ranking trace')
                best = min(range(36), key=scores.__getitem__)
                step = steps[0]
                if step['candidate_index'] != best or CANDIDATES[best][0] != [step['command_distance_m'], step['turn']]:
                    raise ValueError('Score and executed action differ')
                selected.append(endpoints[best]['end_distance_m'])
                strict.append(min(d) < .12)
                near.append(min(d) < .5)
            row['selected_endpoint_m'][name] = mean(selected)
            row['reach_0_12m'][name] = mean(strict)
            row['reach_0_5m'][name] = mean(near)
        rank_rows.append(row)
        base_distances = distances(case['baseline'])
        entry = next((i for i, d in enumerate(base_distances, 1) if d < .5), None)
        eligible = entry is not None and entry < 20 and base_distances[entry - 1] >= .12
        if eligible != ('near' in case):
            raise ValueError('Inconsistent near-goal intervention switch')
        if not eligible:
            continue
        near = case['near']
        start = near['entry_distance_m']
        if (near['entry_step'] != entry or start != base_distances[entry - 1]
                or set(near['learned']) != SEEDS or not 1 <= len(near['short']['steps']) <= 20 - entry):
            raise ValueError('Mismatched entry or decision budget')
        original_d = min(base_distances[entry - 1:])
        short_d = min([start, *distances(near['short'])])
        learned_d, correct_stops, false_stops = [], [], []
        for branch in near['learned'].values():
            path = [start, *distances(branch)]
            if len(path) != 21 - entry or not all(math.isfinite(d) for d in path):
                raise ValueError('Invalid precision path')
            learned_d.append(min(path))
            stop = branch['first_stop']
            if stop and (not 0 <= stop['decision'] < 20 - entry or stop['distance_m'] != path[stop['decision']]):
                raise ValueError('Invalid predicted stop')
            correct_stops.append(bool(stop and stop['distance_m'] < .12))
            false_stops.append(bool(stop and stop['distance_m'] >= .12))
        near_rows.append({'closest_m': {'original': original_d, 'short': short_d, 'precision': mean(learned_d)},
                          'reach_0_12m': {'original': original_d < .12, 'short': short_d < .12,
                                          'precision': mean(d < .12 for d in learned_d)}})
        stop_rows.append({'correct_stop': mean(correct_stops), 'false_stop': mean(false_stops),
                          'no_stop': 1 - mean(correct_stops) - mean(false_stops)})
    return {'scene': run['scene'], 'episodes': count, 'training_scenes': fit['training_scenes'],
            'rank': paired(rank_rows, 'original', ('ranker',)), 'near_eligible_episodes': len(near_rows),
            'near': paired(near_rows, 'original', ('short', 'precision')) if near_rows else {},
            'conditional_autonomous_stop': {key: mean(row[key] for row in stop_rows) for key in stop_rows[0]} if stop_rows else {},
            'note': 'The ranking and precision interventions are separate. The precision branch begins at a '
                    'simulator-distance trigger on the archived route. Its first predicted STOP determines '
                    'conditional stopping metrics; forced continued movement measures approach ability.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'baseline', 'ranking', 'fit', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--episodes', type=int, required=True)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('Expected at least one episode')
    result = summarize(read(args.run), read(args.baseline), read(args.ranking), read(args.fit), args.episodes)
    with args.output.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
