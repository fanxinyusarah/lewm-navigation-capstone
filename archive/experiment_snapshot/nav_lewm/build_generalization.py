"""Freeze an episode-grouped seen/new-scene diagnostic split before training."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from .build_waypoint5_hdf5 import build
from .validate_hdf5 import validate_file, validate_matched_pair


def origins(path):
    records = []
    with h5py.File(path, 'r') as h:
        for index, (offset, length) in enumerate(zip(h['ep_offset'][:], h['ep_len'][:])):
            start, end = int(offset), int(offset + length)
            scenes = h['scene_id'].asstr()[start:end]
            if len(set(scenes)) != 1 or length < 20:
                raise ValueError('each source episode needs one scene and >=20 frames')
            digest = hashlib.sha256()
            digest.update(str(int(length)).encode())
            for key in ('position_world', 'yaw_world'):
                values = np.round(np.asarray(h[key][start:end], dtype=np.float64), 5)
                if not np.isfinite(values).all():
                    raise ValueError('nonfinite source pose')
                values[values == 0] = 0  # canonicalize signed zero
                digest.update(values.tobytes())
            records.append({'index': index, 'scene': str(scenes[0]),
                            'pose_fingerprint': digest.hexdigest()})
    return records


def split_records(records, seed=20261023, fraction=.2, singleton_policy='error'):
    if not 0 < fraction < 1:
        raise ValueError('held-out fraction must be between zero and one')
    if singleton_policy not in ('error', 'train-only'):
        raise ValueError('unknown singleton scene policy')
    groups = {}
    for record in records:
        groups.setdefault(record['scene'], {}).setdefault(record['pose_fingerprint'], []).append(record['index'])
    generator = np.random.default_rng(seed)
    training, seen = [], []
    for scene in sorted(groups):
        trajectories = [groups[scene][key] for key in sorted(groups[scene])]
        if len(trajectories) < 2:
            if singleton_policy == 'train-only':
                training.extend(trajectories[0])
                continue
            raise ValueError(f'{scene}: fewer than two distinct trajectory groups')
        order = generator.permutation(len(trajectories))
        hold = min(len(trajectories) - 1, max(1, int(round(len(trajectories) * fraction))))
        for j, index in enumerate(order):
            (seen if j < hold else training).extend(trajectories[int(index)])
    return sorted(training), sorted(seen)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--singleton-policy', choices=('error', 'train-only'), default='error')
    args = p.parse_args()
    if args.output_root.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_root}')
    source_train = args.source_root / 'nav_continuous_train.h5'
    source_unseen = args.source_root / 'nav_continuous_val.h5'
    pool, unseen = origins(source_train), origins(source_unseen)
    train_ids, seen_ids = split_records(pool, singleton_policy=args.singleton_policy)
    train_scenes = {r['scene'] for r in pool if r['index'] in train_ids}
    seen_scenes = {r['scene'] for r in pool if r['index'] in seen_ids}
    unseen_scenes = {r['scene'] for r in unseen}
    singleton_scenes = {scene for scene in train_scenes
                        if len({r['pose_fingerprint'] for r in pool if r['scene'] == scene}) == 1}
    expected_seen = train_scenes - singleton_scenes if args.singleton_policy == 'train-only' else train_scenes
    assert seen_scenes and seen_scenes == expected_seen
    assert not train_scenes & unseen_scenes
    assert not set(train_ids) & set(seen_ids)
    assert set(train_ids) | set(seen_ids) == {r['index'] for r in pool}
    assert not {r['pose_fingerprint'] for r in pool if r['index'] in train_ids} & {
        r['pose_fingerprint'] for r in pool if r['index'] in seen_ids}
    args.output_root.mkdir(parents=True)
    manifest = {'protocol': 'generalization_waypoint5_v2' if args.singleton_policy == 'train-only' else 'generalization_waypoint5_v1',
                'singleton_policy': args.singleton_policy,
                'scene_coverage': {'train': sorted(train_scenes), 'seen_val': sorted(seen_scenes),
                                   'unseen_val': sorted(unseen_scenes),
                                   'train_only_singleton': sorted(singleton_scenes)},
                'split_seed': 20261023, 'held_out_group_fraction': .2,
                'grouping': 'original episode; identical full rounded pose streams kept together',
                'train_source': str(source_train), 'unseen_source': str(source_unseen),
                'train_ids': train_ids, 'seen_val_ids': seen_ids,
                'source_records': pool, 'unseen_records': unseen,
                'counts': {}}
    (args.output_root / 'split_manifest.json').write_text(json.dumps(manifest, indent=2))
    for name, source, indices in (('train', source_train, train_ids),
                                   ('seen_val', source_train, seen_ids),
                                   ('unseen_val', source_unseen, list(range(len(unseen))))):
        target = args.output_root / f'{name}.h5'
        manifest['counts'][name] = build(source, target, stride=5, episode_indices=indices)
        validate_file(target, 'continuous')
        with h5py.File(target, 'r') as h:
            assert set(h['source_episode_index'][:]) == set(indices)
    if manifest['counts']['train']['four_frame_windows'] < 1600:
        raise ValueError('not enough training windows for the fixed 50 x batch32 protocol')
    validate_matched_pair(args.output_root / 'train.h5', args.output_root / 'unseen_val.h5', 'continuous')
    # Seen validation intentionally shares scenes but never source episodes.
    (args.output_root / 'split_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (args.output_root / 'READY.json').write_text(json.dumps(manifest['counts'], indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
