"""Replace only action labels on the immutable generalization-v2 RGB windows."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from .action_representation import NUM_ACTION_TOKENS
from .build_waypoint5_hdf5 import _compose_waypoint


def require_equal(left, right, message):
    if not np.array_equal(left, right):
        raise ValueError(message)


def build_split(reference, continuous_source, discrete_source, output):
    """Share exact frozen RGB/metadata via read-only external HDF5 links.

    Only new action arrays are materialized. Existing data must stay in place;
    the absolute reference dependencies are recorded in every output file.
    """
    reference = Path(reference).resolve()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    destinations = {kind: output / f'{kind}_{reference.stem}.h5'
                    for kind in ('continuous', 'discrete')}
    for path in destinations.values():
        if path.exists() or path.with_suffix('.h5.tmp').exists():
            raise FileExistsError(f'refusing to overwrite {path}')
    with h5py.File(reference, 'r') as ref, h5py.File(continuous_source, 'r') as cont, \
            h5py.File(discrete_source, 'r') as disc:
        if int(ref.attrs['source_frame_stride']) != 5:
            raise ValueError('the locked comparison requires source stride five')
        if cont.attrs.get('action_representation') != 'continuous' or disc.attrs.get('action_representation') != 'discrete':
            raise ValueError('incorrect raw source action representations')
        if cont['action'].shape[1:] != (3,) or disc['action'].shape[1:] != (1,):
            raise ValueError('raw sources must have one primitive action per frame')
        for key in ('ep_offset', 'ep_len', 'scene_id', 'position_world', 'yaw_world'):
            require_equal(cont[key][:], disc[key][:], f'raw sources disagree: {key}')
        lengths, offsets = ref['ep_len'][:], ref['ep_offset'][:]
        if not len(lengths) or any(len(ref[key]) != len(lengths)
                                   for key in ('ep_offset', 'source_episode_index', 'source_phase')):
            raise ValueError('reference provenance/episode metadata length mismatch')
        expected_offsets = np.concatenate(([0], np.cumsum(lengths[:-1])))
        require_equal(offsets, expected_offsets, 'invalid reference episode offsets')
        if (lengths < 4).any():
            raise ValueError('reference contains an unusable episode')
        total = int(lengths.sum())
        if ref['pixels'].shape[0] != total:
            raise ValueError('reference length mismatch')
        continuous = np.zeros((total, 15), dtype=np.float32)
        discrete = np.zeros((total, 5), dtype=np.int64)
        current_source = None
        for offset, length, source_id, phase in zip(
                offsets, lengths, ref['source_episode_index'][:], ref['source_phase'][:]):
            offset, length, source_id, phase = map(int, (offset, length, source_id, phase))
            if not 0 <= source_id < len(cont['ep_len']) or not 0 <= phase < 5:
                raise ValueError('invalid source episode/phase provenance')
            start = int(cont['ep_offset'][source_id])
            end = start + int(cont['ep_len'][source_id])
            indices = np.arange(start + phase, end, 5)
            if len(indices) != length:
                raise ValueError('reference phase length differs from raw source')
            rows = slice(offset, offset + length)
            if current_source != source_id:
                cont_pixels = cont['pixels'][start:end]
                require_equal(cont_pixels, disc['pixels'][start:end], 'raw continuous/discrete RGB mismatch')
                current_source = source_id
            require_equal(ref['pixels'][rows], cont_pixels[indices - start], 'reference/source RGB mismatch')
            for key in ('scene_id', 'position_world', 'yaw_world'):
                require_equal(ref[key][rows], cont[key][indices], f'reference/source mismatch: {key}')
            for j, index in enumerate(indices[:-1]):
                chunk = cont['action'][index:index + 5]
                tokens = disc['action'][index:index + 5, 0]
                if chunk.shape != (5, 3) or not np.isfinite(chunk).all():
                    raise ValueError('invalid continuous chunk')
                if tokens.shape != (5,) or not np.issubdtype(tokens.dtype, np.integer):
                    raise ValueError('invalid discrete chunk')
                if (tokens < 0).any() or (tokens >= NUM_ACTION_TOKENS).any():
                    raise ValueError('out-of-vocabulary action token')
                if not np.allclose(_compose_waypoint(chunk), ref['action'][offset + j], atol=1e-6, rtol=1e-5):
                    raise ValueError('action interval does not compose to the reference waypoint')
                continuous[offset + j] = chunk.reshape(15)
                discrete[offset + j] = tokens
            require_equal(ref['action'][offset + length - 1], np.zeros(3), 'reference terminal action is not zero')
        metadata = ('pixels', 'position_world', 'yaw_world', 'scene_id', 'ep_len', 'ep_offset',
                    'source_episode_index', 'source_phase')
        for kind, actions in (('continuous', continuous), ('discrete', discrete)):
            destination = destinations[kind]
            temporary = destination.with_suffix('.h5.tmp')
            with h5py.File(temporary, 'x', libver='latest') as dst:
                for key in metadata:
                    dst[key] = h5py.ExternalLink(str(reference), '/' + key)
                dst.create_dataset('action', data=actions)
                dst.attrs['schema_version'] = 'nav-lewm-aligned-actions-v1'
                dst.attrs['action_representation'] = kind
                dst.attrs['source_frame_stride'] = 5
                dst.attrs['reader_frameskip'] = 1
                dst.attrs['action_semantics'] = 'five_ordered_primitive_transitions'
                dst.attrs['reference_hdf5'] = str(reference)
                dst.attrs['continuous_source'] = str(Path(continuous_source).resolve())
                dst.attrs['discrete_source'] = str(Path(discrete_source).resolve())
                dst.attrs['terminal_action'] = 'zero placeholder; excluded from predictor context'
            temporary.rename(destination)
    return {'episodes': len(lengths), 'frames': total, 'four_frame_windows': int((lengths - 3).sum())}


def check_real_loader(root, reference_root, expected):
    """Check actual installed SWMR reader, including multiprocess RGB access."""
    import stable_worldmodel as swm
    import torch
    for split, counts in expected.items():
        def load(path):
            return swm.data.load_dataset(str(path), format='hdf5', num_steps=4, frameskip=1,
                                        keys_to_load=['pixels', 'action'], keys_to_cache=['action'], transform=None)
        ref = load(reference_root / f'{split}.h5')
        for kind, dimension in (('continuous', 15), ('discrete', 5)):
            data = load(root / f'{kind}_{split}.h5')
            if len(data) != len(ref) or len(data) != counts['four_frame_windows']:
                raise ValueError('actual reader produced unequal comparison windows')
            if data.get_dim('action') != dimension:
                raise ValueError('actual reader action dimension mismatch')
            for index in (0, len(data) // 2, len(data) - 1):
                sample, target = data[index], ref[index]
                if not torch.equal(sample['pixels'], target['pixels']) or sample['action'].shape != (4, dimension):
                    raise ValueError('actual reader image/action mismatch')
                if kind == 'discrete' and sample['action'].dtype != torch.int64:
                    raise ValueError('discrete tokens lost integer dtype')
            loader = torch.utils.data.DataLoader(torch.utils.data.Subset(data, [0, 1]),
                                                 batch_size=2, num_workers=2)
            if next(iter(loader))['action'].shape != (2, 4, dimension):
                raise ValueError('multiprocess loader action mismatch')
    print('ACTUAL_LOADER_PARITY_PASSED', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--check-loader', action='store_true')
    args = parser.parse_args()
    if args.output_root.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_root}')
    ready = json.loads((args.reference_root / 'READY.json').read_text())
    manifest_bytes = (args.reference_root / 'split_manifest.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest['protocol'] != 'generalization_waypoint5_v2':
        raise ValueError('expected the frozen v2 reference manifest')
    args.output_root.mkdir(parents=True)
    counts = {}
    for split in ('train', 'seen_val', 'unseen_val'):
        source = Path(manifest['unseen_source' if split == 'unseen_val' else 'train_source'])
        discrete_source = source.with_name(source.name.replace('nav_continuous_', 'nav_discrete_', 1))
        counts[split] = build_split(args.reference_root / f'{split}.h5', source, discrete_source, args.output_root)
        if counts[split] != ready[split]:
            raise ValueError('new split counts differ from frozen reference')
    if args.check_loader:
        check_real_loader(args.output_root, args.reference_root, counts)
    report = {'protocol': 'generalization_v2_aligned_action_sequences',
              'reference_root': str(args.reference_root.resolve()),
              'reference_manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
              'scene_coverage': manifest['scene_coverage'], 'counts': counts,
              'reader_frameskip': 1, 'source_frame_stride': 5,
              'action_dimensions': {'continuous': 15, 'discrete': 5},
              'actual_loader_checked': args.check_loader,
              'dependency': 'RGB and metadata are external links to immutable reference HDF5 files'}
    (args.output_root / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    (args.output_root / 'READY.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
