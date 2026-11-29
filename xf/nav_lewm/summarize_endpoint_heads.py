"""Compare fitted endpoint heads on identical archived candidates and closed-loop tasks."""

import argparse
import itertools
import json
import math
import random
from pathlib import Path
from statistics import mean, quantiles


POLICIES = ('model', 'fitted_ar', 'direct')
CONTROLS = list(itertools.product((.25, .30), (-1., 0., 1.)))
CANDIDATES = [[list(action) for action in pair * 2] for pair in itertools.product(CONTROLS, repeat=2)]


def read(path):
    return json.loads(path.read_text())


def metrics_for_run(run, baseline, rank, count):
    scene = rank['scene']
    if (run['model'] != baseline['model'] or run['scene'] != baseline['scene']
            or run['scene'].split()[0] != scene or run['planning_horizon'] != 4
            or len(run['episodes']) != count or len(baseline['episodes']) < count or len(rank['episodes']) < count):
        raise ValueError('Incompatible evaluation metadata')
    result = []
    for i, (case, old, fixed) in enumerate(zip(run['episodes'], baseline['episodes'], rank['episodes'])):
        if (case['episode'] != i or any(case[key] != old[key] for key in
                                        ('episode', 'start_position', 'goal_position', 'history_hashes', 'goal_hash'))
                or case['start_position'] != fixed['start'] or case['goal_position'] != fixed['goal']
                or case['history_hashes'] != fixed['history_hashes'] or case['goal_hash'] != fixed['goal_hash']):
            raise ValueError(f'Task mismatch at episode {i}')
        outcomes = fixed['outcomes']['4']
        if (len(outcomes) != 36 or [row['index'] for row in outcomes] != list(range(36))
                or [row['nominal'] for row in outcomes] != CANDIDATES):
            raise ValueError('Candidate indices and controls differ from the archive')
        if set(case['policies']) != set(POLICIES):
            raise ValueError('Missing predictor')
        standard_steps = [{key: value for key, value in step.items() if key != 'candidate_index'}
                          for step in case['policies']['model']['steps']]
        if standard_steps != old['policies']['model']['steps']:
            raise ValueError(f'Original planner trajectory differs on episode {i}')
        row = {}
        for policy, trace in case['policies'].items():
            steps = trace['steps']
            scores = trace['initial_candidates']['scores']
            distances = [step['euclidean_distance_m'] for step in steps]
            if (not 1 <= len(steps) <= 20 or len(scores) != 36 or not all(math.isfinite(s) for s in scores)
                    or not all(math.isfinite(d) and d >= 0 for d in distances)
                    or distances[-1] != trace['final_distance_m'] or any(d < .12 for d in distances[:-1])
                    or (distances[-1] < .12) != trace['within_0_12m']
                    or len(steps) < 20 and distances[-1] >= .12):
                raise ValueError('Invalid trajectory or candidate scores')
            selected = min(range(36), key=scores.__getitem__)
            if steps[0]['candidate_index'] != selected:
                raise ValueError('First decision did not select minimum score')
            for step in steps:
                idx = step['candidate_index']
                if not 0 <= idx < 36 or (step['command_distance_m'], step['turn']) != CONTROLS[idx // 6]:
                    raise ValueError('Executed commands differ from selected candidate')
            closest = min(distances)
            row[policy] = {'selected_endpoint_m': outcomes[selected]['end_distance_m'],
                           'reach_0_12m': closest < .12, 'reach_0_5m': closest < .5, 'closest_m': closest}
        result.append(row)
    return result


def summarize(runs, baselines, rank, training, count):
    run_models = {run['model'] for run in runs}
    if (len(run_models) != len(runs) or not runs
            or set(baselines) != run_models or set(training) != run_models):
        raise ValueError('Expected each checkpoint once in each input')
    metrics = []
    for run in runs:
        metadata = training[run['model']]
        if (rank['scene'] not in metadata['scenes']['val']
                or set(metadata['scenes']['train']) & set(metadata['scenes']['val'])):
            raise ValueError('Expected scene-held-out evaluation')
        metrics.append(metrics_for_run(run, baselines[run['model']], rank, count))
    rng = random.Random(42)
    draws = [rng.choices(range(count), k=count) for _ in range(10000)] if count > 1 else []
    results = {}
    for metric in metrics[0][0]['model']:
        values = {policy: [mean(seed[i][policy][metric] for seed in metrics) for i in range(count)]
                  for policy in POLICIES}
        contrasts = {}
        for variant in ('model', 'fitted_ar'):
            differences = [direct - other for direct, other in zip(values['direct'], values[variant])]
            interval = quantiles([mean(differences[i] for i in draw) for draw in draws], n=40) if draws else None
            contrasts[f'direct_minus_{variant}'] = {
                'mean': mean(differences), 'paired_95ci': [interval[0], interval[-1]] if interval else None,
            }
        results[metric] = {'means': {policy: mean(scores) for policy, scores in values.items()},
                           'contrasts': contrasts}
    return {'scene': rank['scene'], 'episodes': count, 'checkpoints': sorted(run_models),
            'metrics': results, 'validation': {key: data['validation'] for key, data in training.items()},
            'note': 'Same archived candidate geometry and paired simulator tasks. Bootstrap pairs by episode; '
                    'both fitted predictors use the same frozen encoders and final-feature supervision.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', type=Path, required=True)
    parser.add_argument('--baselines', nargs='+', type=Path, required=True)
    parser.add_argument('--training', nargs='+', type=Path, required=True)
    parser.add_argument('--ranking', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=40)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('Expected at least one episode')
    baselines = {run['model']: run for run in map(read, args.baselines)}
    training = {run['base_checkpoint']: run for run in map(read, args.training)}
    result = summarize([read(path) for path in args.runs], baselines, read(args.ranking), training, args.episodes)
    with args.output.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
