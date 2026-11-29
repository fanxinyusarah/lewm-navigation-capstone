"""Verify closed-loop oracle traces and compare policies on paired tasks."""

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean, quantiles


POLICIES = ('model', 'actual_image', 'true_distance')
CONTROLS = [(distance, turn) for distance in (.25, .30) for turn in (-1., 0., 1.)]


def read(path):
    return json.loads(path.read_text())


def summarize(runs, baselines, ranking, episode_count):
    if len(baselines) != len(runs) or len(ranking['episodes']) < episode_count:
        raise ValueError('Missing reference runs')
    if len({run['model'] for run in runs}) != len(runs):
        raise ValueError('Repeated checkpoint')
    by_metric = {metric: [] for metric in ('reach_0_12m', 'reach_0_5m', 'closest_m')}
    for i in range(episode_count):
        reference = ranking['episodes'][i]
        actual = reference['outcomes']['4']
        expected_distances = [candidate['end_distance_m'] for candidate in actual]
        expected_hashes = [candidate['frame_sha256'] for candidate in actual]
        metrics = {metric: {policy: [] for policy in POLICIES} for metric in by_metric}
        for run, baseline in zip(runs, baselines):
            if (run['model'] != baseline['model'] or run['scene'] != baseline['scene']
                    or run['scene'].split()[0] != ranking['scene'] or run['planning_horizon'] != 4
                    or len(run['episodes']) != episode_count):
                raise ValueError('Evaluation metadata does not match')
            episode = run['episodes'][i]
            previous = baseline['episodes'][i]
            if any(episode[key] != previous[key] for key in
                   ('episode', 'start_position', 'goal_position', 'history_hashes', 'goal_hash')):
                raise ValueError('Different closed-loop starts or goals')
            if (episode['start_position'] != reference['start'] or episode['goal_position'] != reference['goal']
                    or episode['goal_hash'] != reference['goal_hash']
                    or episode['history_hashes'] != reference['history_hashes']):
                raise ValueError('Different fixed-state starts or goals')

            policies = episode['policies']
            if set(policies) != set(POLICIES):
                raise ValueError('Missing or unexpected policies')
            baseline_steps = [{key: val for key, val in step.items() if key != 'candidate_index'}
                              for step in policies['model']['steps']]
            if baseline_steps != previous['policies']['model']['steps']:
                raise ValueError(f'Model baseline differs on episode {i}')
            for policy, result in policies.items():
                steps = result['steps']
                distances = [step['euclidean_distance_m'] for step in steps]
                if (not 1 <= len(steps) <= 20 or not all(math.isfinite(d) and d >= 0. for d in distances)
                        or distances[-1] != result['final_distance_m']
                        or any(d < .12 for d in distances[:-1])
                        or bool(min(distances) < .12) != result['within_0_12m']
                        or len(steps) < 20 and distances[-1] >= .12):
                    raise ValueError('Invalid trajectory')
                for step in steps:
                    index = step['candidate_index']
                    if (not 0 <= index < 36 or
                            (step['command_distance_m'], step['turn']) != CONTROLS[index // 6]):
                        raise ValueError('Candidate and executed first action disagree')
                if policy != 'model':
                    first = result['initial_candidates']
                    if first['distances_m'] != expected_distances:
                        raise ValueError(f'Lookahead and step-by-step candidate distances differ on episode {i}')
                    if policy == 'actual_image' and first['image_hashes'] != expected_hashes:
                        raise ValueError(f'Lookahead and step-by-step candidate images differ on episode {i}')
                    scores = first['scores']
                    best = min(range(36), key=scores.__getitem__)
                    if (len(scores) != 36 or not all(math.isfinite(v) for v in scores)
                            or steps[0]['candidate_index'] != best
                            or steps[0]['selected_endpoint_distance_m'] != expected_distances[best]
                            or policy == 'true_distance' and scores != expected_distances):
                        raise ValueError('Scoring and candidate selection disagree')
                closest = min(distances)
                metrics['reach_0_12m'][policy].append(closest < .12)
                metrics['reach_0_5m'][policy].append(closest < .5)
                metrics['closest_m'][policy].append(closest)
        for metric, scores in metrics.items():
            by_metric[metric].append({policy: mean(values) for policy, values in scores.items()})

    rng = random.Random(42)
    draws = [rng.choices(range(episode_count), k=episode_count) for _ in range(10000)] if episode_count > 1 else []
    output = {}
    for metric, rows in by_metric.items():
        contrasts = {}
        for method, standard in (('actual_image', 'model'), ('true_distance', 'actual_image'), ('true_distance', 'model')):
            differences = [row[method] - row[standard] for row in rows]
            interval = quantiles([mean(differences[i] for i in epoch) for epoch in draws], n=40) if draws else None
            contrasts[f'{method}_minus_{standard}'] = {
                'mean': mean(differences), 'paired_95ci': [interval[0], interval[-1]] if interval else None,
            }
        output[metric] = {'means': {policy: mean(row[policy] for row in rows) for policy in POLICIES},
                          'contrasts': contrasts}
    return {'scene': ranking['scene'], 'episodes': episode_count,
            'checkpoints': [run['model'] for run in runs], 'metrics': output,
            'note': 'Same 36 candidate patterns and 20-decision limit. Both true-outcome policies use simulator '
                    'lookahead before each decision. Only first actions are executed. Gains are conditional '
                    'on these tasks, horizon and checkpoints. Episode bootstrap pairs across policies and seeds.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--baselines', type=Path, nargs='+', required=True)
    parser.add_argument('--ranking', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=40)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('Expected a positive episode count')
    runs = [read(path) for path in args.runs]
    raw_baselines = [read(path) for path in args.baselines]
    by_model = {run['model']: run for run in raw_baselines}
    results = summarize(runs, [by_model[run['model']] for run in runs], read(args.ranking), args.episodes)
    with args.output.open('x') as handle:
        json.dump(results, handle, indent=2, allow_nan=False)
        handle.write('\n')
