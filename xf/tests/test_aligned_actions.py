import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from nav_lewm.build_aligned_actions import build_split, main
from nav_lewm.build_waypoint5_hdf5 import build


def source_pair(root, split='train', lengths=(25, 30)):
    root.mkdir(parents=True, exist_ok=True)
    total = sum(lengths)
    tokens = np.resize(np.array([1, 4, 5, 1, 1], dtype=np.int64), total)
    action = np.zeros((total, 3), dtype=np.float32)
    action[:, 0] = (tokens == 1) * .25
    action[:, 2] = (tokens == 4) * .26 - (tokens == 5) * .26
    offsets = np.concatenate(([0], np.cumsum(lengths[:-1]))).astype(np.int64)
    for offset, length in zip(offsets, lengths):
        action[offset + length - 1] = 0
        tokens[offset + length - 1] = 0
    pixels = np.arange(total, dtype=np.uint8)[:, None, None, None].repeat(3, axis=3)
    position = np.column_stack((np.arange(total), np.zeros(total))).astype(np.float32)
    scenes = np.repeat([f'{split}_scene_{i}' for i in range(len(lengths))], lengths)
    paths = []
    for kind, values in [('continuous', action), ('discrete', tokens[:, None])]:
        path = root / f'nav_{kind}_{split}.h5'
        with h5py.File(path, 'w', libver='latest') as h:
            h.attrs['action_representation'] = kind
            h['pixels'] = pixels
            h['action'] = values
            h['position_world'] = position
            h['yaw_world'] = np.zeros((total, 1), dtype=np.float32)
            h['ep_len'] = lengths
            h['ep_offset'] = offsets
            h.create_dataset('scene_id', data=np.array(scenes, dtype=h5py.string_dtype()))
        paths.append(path)
    return paths


class AlignedActionsTest(unittest.TestCase):
    def test_exact_window_labels_and_read_only_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cont, disc = source_pair(root / 'raw')
            ref = root / 'train.h5'
            expected = build(cont, ref, episode_indices=[1])
            before = hashlib.sha256(ref.read_bytes()).hexdigest()
            output = root / 'out'
            self.assertEqual(build_split(ref, cont, disc, output), expected)
            with h5py.File(ref, 'r', swmr=True) as r, \
                    h5py.File(output / 'continuous_train.h5', 'r', swmr=True) as c, \
                    h5py.File(output / 'discrete_train.h5', 'r', swmr=True) as d, \
                    h5py.File(cont, 'r') as raw_c, h5py.File(disc, 'r') as raw_d:
                self.assertIsInstance(c.get('pixels', getlink=True), h5py.ExternalLink)
                self.assertEqual(c['action'].shape, (30, 15))
                self.assertEqual(d['action'].shape, (30, 5))
                self.assertEqual(d['action'].dtype, np.dtype('int64'))
                np.testing.assert_array_equal(c['pixels'][:], r['pixels'][:])
                np.testing.assert_array_equal(d['pixels'][:], r['pixels'][:])
                for length, offset, phase in zip(r['ep_len'][:], r['ep_offset'][:], r['source_phase'][:]):
                    length, offset, phase = int(length), int(offset), int(phase)
                    for j in range(length - 1):
                        start = 25 + phase + j * 5
                        np.testing.assert_array_equal(c['action'][offset + j], raw_c['action'][start:start + 5].reshape(15))
                        np.testing.assert_array_equal(d['action'][offset + j], raw_d['action'][start:start + 5, 0])
                    np.testing.assert_array_equal(c['action'][offset + length - 1], np.zeros(15))
                    np.testing.assert_array_equal(d['action'][offset + length - 1], np.zeros(5))
                self.assertEqual(int((r['ep_len'][:] - 3).sum()), 15)
            self.assertEqual(hashlib.sha256(ref.read_bytes()).hexdigest(), before)
            with self.assertRaises(FileExistsError):
                build_split(ref, cont, disc, output)

    def test_rejects_source_rgb_and_metadata_mismatch(self):
        for key in ('pixels', 'position_world'):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cont, disc = source_pair(root / 'raw')
                ref = root / 'train.h5'
                build(cont, ref)
                with h5py.File(disc, 'r+') as h:
                    values = h[key][0]
                    h[key][0] = values + 1
                with self.assertRaisesRegex(ValueError, 'mismatch|disagree'):
                    build_split(ref, cont, disc, root / 'out')

    def test_rejects_misaligned_waypoint_and_unknown_tokens(self):
        for target in ('waypoint', 'token'):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cont, disc = source_pair(root / 'raw')
                ref = root / 'train.h5'
                build(cont, ref)
                with h5py.File(ref if target == 'waypoint' else disc, 'r+') as h:
                    h['action'][0] = [9, 9, 9] if target == 'waypoint' else [99]
                with self.assertRaises(ValueError):
                    build_split(ref, cont, disc, root / 'out')

    def test_three_split_cli_ready_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cont, disc = source_pair(root / 'raw')
            unseen, _ = source_pair(root / 'raw', 'val', (25,))
            refs = root / 'refs'
            refs.mkdir()
            counts = {}
            for split, source, ids in [('train', cont, [0]), ('seen_val', cont, [1]), ('unseen_val', unseen, [0])]:
                counts[split] = build(source, refs / f'{split}.h5', episode_indices=ids)
            (refs / 'READY.json').write_text(json.dumps(counts))
            (refs / 'split_manifest.json').write_text(json.dumps({
                'protocol': 'generalization_waypoint5_v2', 'train_source': str(cont),
                'unseen_source': str(unseen), 'scene_coverage': {'train': ['a'], 'seen_val': ['a'], 'unseen_val': ['b']}}))
            output = root / 'aligned'
            with patch('sys.argv', ['build', '--reference-root', str(refs), '--output-root', str(output)]), \
                    contextlib.redirect_stdout(io.StringIO()):
                main()
            report = json.loads((output / 'READY.json').read_text())
            self.assertEqual(report['counts'], counts)
            self.assertEqual(report['action_dimensions'], {'continuous': 15, 'discrete': 5})
            self.assertFalse(report['actual_loader_checked'])
            self.assertEqual(len(report['reference_manifest_sha256']), 64)


if __name__ == '__main__':
    unittest.main()
