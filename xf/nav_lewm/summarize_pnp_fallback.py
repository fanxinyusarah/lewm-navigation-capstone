"""Check held-out ORB fallback traces and report episode-level STOP changes."""

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean, quantiles


def outcomes(values, distances):
    first = next((i for i, estimate in enumerate(values) if estimate is not None and estimate <= .12), None)
    if first is None:
        return 'no_stop'
    return 'correct' if distances[first] < .12 else 'false'


def summarize(raw, archive, count):
    if (len(raw['episodes']) != count or len(archive['episodes']) < count
            or any(raw[key] != archive[key] for key in ('scene', 'base_checkpoint', 'stride_gate'))):
        raise ValueError('Fallback replay metadata differs from baseline')
    rows = []
    for case, prior in zip(raw['episodes'], archive['episodes']):
        if (any(case[key] != prior[key] for key in
                ('episode', 'start_position', 'goal_position', 'goal_hash', 'distances'))
                or len(case['signals']) != len(prior['signals']) or len(case['signals']) != 21):
            raise ValueError('Archived episode, positions or candidate frames differ')
        sift, fallback = [], []
        attempts, estimates, near_estimates = 0, 0, 0
        for signal, original, distance in zip(case['signals'], prior['signals'], case['distances']):
            eligible = original['pnp_m'] is None and round(math.expm1(original['rgb'][9])) >= 12
            orb = signal['orb_pnp_m']
            if (signal['pnp_m'] != original['pnp_m'] or signal['fallback_attempted'] != eligible
                    or orb is not None and (not eligible or not math.isfinite(orb) or orb < 0)):
                raise ValueError('Unpaired datum or ineligible ORB fallback')
            attempts += eligible
            estimates += orb is not None
            near_estimates += orb is not None and distance < .12
            sift.append(signal['pnp_m'])
            fallback.append(signal['pnp_m'] if signal['pnp_m'] is not None else orb)
        rows.append({'episode': case['episode'], 'sift': outcomes(sift, case['distances']),
                     'fallback': outcomes(fallback, case['distances']), 'reached': min(case['distances']) < .12,
                     'attempts': attempts, 'estimates': estimates, 'near_estimates': near_estimates})
    counts = {policy: {name: sum(row[policy] == name for row in rows) for name in ('correct', 'false', 'no_stop')}
              for policy in ('sift', 'fallback')}
    delta = [int(row['fallback'] == 'correct') - int(row['sift'] == 'correct') for row in rows]
    rng = random.Random(42)
    bounds = quantiles([sum(rng.choices(delta, k=count)) / count for _ in range(10000)], n=40) if count > 1 else None
    return {'scene': raw['scene'], 'episodes': count, 'counts': counts,
            'arrivals': sum(row['reached'] for row in rows),
            'recovered': [r['episode'] for r in rows if r['sift'] != 'correct' and r['fallback'] == 'correct'],
            'lost': [r['episode'] for r in rows if r['sift'] == 'correct' and r['fallback'] != 'correct'],
            'added_false': [r['episode'] for r in rows if r['sift'] != 'false' and r['fallback'] == 'false'],
            'fallback_frames': {name: sum(row[name] for row in rows) for name in ('attempts', 'estimates', 'near_estimates')},
            'correct_delta': mean(delta), 'paired_95ci': [bounds[0], bounds[-1]] if bounds else None,
            'note': 'Frozen SIFT reference and physical 12 cm threshold. ORB supplies a range estimate only '
                    'where SIFT has none, with the same PnP acceptance criteria. Exact archived motion replay.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('run', 'archive', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--episodes', type=int, required=True)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('Expected a positive episode count')
    run, archive = [json.loads(path.read_text()) for path in (args.run, args.archive)]
    result = summarize(run, archive, args.episodes)
    with args.output.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
