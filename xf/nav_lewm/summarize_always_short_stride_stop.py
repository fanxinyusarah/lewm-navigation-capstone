"""Score the matched always-short baseline from the archived route files."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from statistics import quantiles

from summarize_stride_stop import CONDITIONS, RADIUS, assess, checked_routes


SCENES = ('JF19kD82Mey', 'jtcxE69GiFV', 'Z6MFQCViBuw', 'sKLMLpTHeUy')
METHODS = ('original_stride', 'always_short', 'visual_stride')
TASK_KEYS = ('episode', 'start_position', 'goal_position', 'initial_distance_m',
             'history_hashes', 'goal_hash')


def load(path):
    return json.loads(path.read_text())


def trace(route):
    distances = [route['initial_distance_m'], *(step['euclidean_distance_m'] for step in route['steps'])]
    return distances, route['pnp_m']


def correct(route, threshold):
    distances, estimates = route
    first = next((i for i, value in enumerate(estimates) if value is not None and value <= threshold), None)
    return int(first is not None and distances[first] < RADIUS)


def previous_routes(outputs, scene, index):
    if index < 2:
        earlier = outputs / 'stride_stop_20261129'
        normal = load(earlier / f'stride_stop_normal_25059814_{scene}.json')
        visual = load(outputs / 'geometry_stop_20261129' / f'geometry_frames_25004492_{index + 2}.json')
        archive = load(outputs / 'visual_stride_20261128' / f'visual_stride_eval_24879223_{scene}.json')
        stats = load(earlier / f'stride_stop_summary_25059814_{scene}.json')
        return normal['episodes'], checked_routes(normal, visual, archive), {
            key: stats[key]['all'] for key in ('fixed_12cm', 'conservative')}
    newer = outputs / 'stride_stop_new_scenes_20261129'
    raw = load(newer / f'stride_new_scenes_eval_25078498_{scene}.json')['episodes']
    rows = [{name: trace(pair[name]) for name in CONDITIONS} for pair in raw]
    return [pair['original_stride'] for pair in raw], rows, load(
        newer / f'stride_new_scenes_summary_25078498_{scene}.json')


def summarize(outputs, job):
    source = outputs / 'always_short_stride_stop_20261129'
    fit = load(outputs / 'geometry_stop_20261129' / 'geometry_fit_25004493.json')
    thresholds = {'fixed_12cm': RADIUS, 'conservative': -fit['calibration']['depth_pnp_calibrated']['threshold']}
    result = {key: {'scenes': {}, 'total': {method: Counter() for method in METHODS}} for key in thresholds}
    differences = {key: [] for key in thresholds}
    for index, scene in enumerate(SCENES):
        starts, rows, previous = previous_routes(outputs, scene, index)
        data = load(source / f'always_short_eval_{job}_{scene}.json')
        if (data['scene'] != scene or any(data[key] != fit[key] for key in ('base_checkpoint', 'stride_gate'))
                or len(data['episodes']) != len(starts) or len(starts) != len(rows) or len(rows) != 100):
            raise ValueError(f'Task count, scene, or checkpoint differs in {scene}')
        pairs = []
        for route, start, row in zip(data['episodes'], starts, rows):
            if (any(route[key] != start[key] for key in TASK_KEYS) or route['first_switch']['decision'] != 0
                    or len(route['steps']) != 20 or len(route['pnp_m']) != 21
                    or any(step['command_distance_m'] not in (.10, .12) for step in route['steps'])):
                raise ValueError(f'Invalid matched short-stride trace in {scene}')
            pairs.append({'original_stride': trace(route), 'visual_stride': row['visual_stride']})
        for key, threshold in thresholds.items():
            stats = assess(pairs, threshold)
            prior = previous[key]['counts']
            if stats['counts']['visual_stride'] != prior['visual_stride']:
                raise ValueError(f'Archived visual-stride result differs in {scene}')
            counts = {**prior, 'always_short': stats['counts']['original_stride']}
            result[key]['scenes'][scene] = {'counts': counts, 'visual_minus_always_short': stats['visual_minus_original']}
            for name, metrics in counts.items():
                result[key]['total'][name].update(metrics)
            differences[key].append([correct(pair['visual_stride'], threshold) - correct(pair['original_stride'], threshold)
                                     for pair in pairs])
    for key, groups in differences.items():
        rng = random.Random(42)
        draws = [sum(sum(rng.choices(group, k=len(group))) for group in groups) / len(groups)
                 for _ in range(10000)]
        cutoffs = quantiles(draws, n=40)
        result[key]['stratified_correct_95ci_pp'] = [cutoffs[0], cutoffs[-1]]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outputs', type=Path, default=Path('outputs'))
    parser.add_argument('--job', default='25083775')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.outputs, args.job)
    with args.output.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
