"""Summarize paired fine-stride rollouts, resampling by episode."""

import argparse
import json
import math
import random
from pathlib import Path
from statistics import quantiles


def summarize(data, reference):
    episodes = data['episodes']
    if len(episodes) < 2 or len({tuple(ep['start']) for ep in episodes}) != len(episodes):
        raise ValueError('Expected distinct paired episodes')
    if data['near_goal_scale'] != 0.4:
        raise ValueError('Unexpected treatment scale')
    if len(reference['episodes']) != len(episodes) or reference['checkpoint'] != data['checkpoint']:
        raise ValueError('Expected the original evaluation of these checkpoints and episodes')

    groups = {variant: [] for variant in ('rgb', 'rgb_lewm')}
    for episode, baseline in zip(episodes, reference['episodes']):
        for key in ('episode', 'start', 'goal', 'start_hash', 'goal_hash'):
            if episode[key] != baseline[key]:
                raise ValueError(f'Original trial and stride trial disagree on {key}')
        for variant, rows in groups.items():
            counts = dict(entered=0, actionable=0, normal=0, fine=0, both=0)
            for seed in (3072, 1, 2):
                name = f'{variant}_{seed}'
                policy = episode['policies'][name]
                prior = baseline['policies'][name]
                steps = policy['steps']
                if steps != prior['steps']:
                    raise ValueError(f'Baseline rollout changed for episode {episode["episode"]}, {name}')
                entry = policy.get('near_goal')
                entry_index = next((i for i, step in enumerate(steps) if step['distance_m'] < .5), None)
                if (entry is None) != (entry_index is None):
                    raise ValueError('Inconsistent entry')
                if entry is None:
                    continue
                counts['entered'] += 1
                entry_distance = steps[entry_index]['distance_m']
                limit = 20 - entry_index - 1
                distances = [step['distance_m'] for step in entry['fine_steps']]
                reached = min([entry_distance, *distances]) < .12
                if (entry['entry_step'] != entry_index + 1 or entry['entry_distance_m'] != entry_distance
                        or entry['remaining_decisions'] != limit or len(distances) > limit
                        or not all(dist >= 0. and math.isfinite(dist) for dist in distances)
                        or min([entry_distance, *distances]) != entry['fine_closest_distance_m']
                        or reached != entry['fine_reached_0_12m']):
                    raise ValueError('Inconsistent fine-stride trajectory')
                if entry_distance < .12 or not limit:
                    if distances or reached != policy['reached_0_12m']:
                        raise ValueError('Outcome changed without an intervention')
                    continue
                if not distances or (len(distances) != limit and distances[-1] >= .12):
                    raise ValueError('Fine rollout stopped early')
                if entry['fine_steps'][0]['index'] != steps[entry_index + 1]['index']:
                    raise ValueError('The first action class differs at the shared pose')
                counts['actionable'] += 1
                counts['normal'] += policy['reached_0_12m']
                counts['fine'] += reached
                counts['both'] += reached and policy['reached_0_12m']
            rows.append(counts)
    summary = {}
    for variant, rows in groups.items():
        counts = {key: sum(row[key] for row in rows) for key in rows[0]}
        n = counts['actionable']
        if not n:
            raise ValueError(f'No eligible interventions for {variant}')
        rng = random.Random(42)
        differences = []
        for _ in range(10000):
            drawn = rng.choices(rows, k=len(rows))
            total = sum(row['actionable'] for row in drawn)
            if total:
                differences.append(sum(row['fine'] - row['normal'] for row in drawn) / total)
        ci = quantiles(differences, n=40, method='inclusive')
        summary[variant] = {
            'total_runs': 3 * len(rows),
            'counts': counts,
            'normal_only_successes': counts['normal'] - counts['both'],
            'fine_only_successes': counts['fine'] - counts['both'],
            'normal_rate': counts['normal'] / n,
            'fine_rate': counts['fine'] / n,
            'paired_delta': (counts['fine'] - counts['normal']) / n,
            'paired_95ci': [ci[0], ci[-1]],
        }
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path, nargs='+')
    parser.add_argument('--baseline', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    baselines = [json.loads(path.read_text()) for path in args.baseline]
    references = {data['scene']: data for data in baselines}
    scenes = {}
    for path in args.inputs:
        data = json.loads(path.read_text())
        scene = data['scene']
        if scene in scenes:
            raise ValueError(f'Duplicate scene: {scene}')
        scenes[scene] = summarize(data, references[scene])
    output = {
        'scenes': scenes,
        'note': 'Conditional on first entering 0.5 m Euclidean outside 0.12 m with a decision remaining. '
                'Both branches have the same remaining decisions. Bootstrap resamples episode clusters. '
                'Fixed policies, shared simulator snapshot, and privileged distance trigger and success.',
    }
    with args.output.open('x') as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
        handle.write('\n')
