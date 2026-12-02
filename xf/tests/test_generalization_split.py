"""Meaningful split tests: duplicated trajectories, phases, schema, and sources."""
import tempfile
import unittest
import contextlib
import io
import json
from unittest.mock import patch
from pathlib import Path

import h5py
import numpy as np

from nav_lewm.build_generalization import main, split_records
from nav_lewm.build_waypoint5_hdf5 import build


class GeneralizationSplitTest(unittest.TestCase):
    def test_singleton_scene_is_train_only_without_duplicate_leakage(self):
        records = [dict(index=i, scene='multi', pose_fingerprint=str(i // 3))
                   for i in range(15)]
        records += [dict(index=i, scene='singleton', pose_fingerprint='only')
                    for i in range(15, 18)]
        with self.assertRaises(ValueError):
            split_records(records)
        train, seen = split_records(records, singleton_policy='train-only')
        self.assertEqual((train, seen), split_records(records, singleton_policy='train-only'))
        self.assertTrue({15, 16, 17}.issubset(train))
        self.assertFalse({15, 16, 17} & set(seen))
        self.assertEqual(len(seen), 3)
        self.assertFalse({(r['scene'], r['pose_fingerprint']) for r in records if r['index'] in train}
                         & {(r['scene'], r['pose_fingerprint']) for r in records if r['index'] in seen})

    def test_singleton_policy_end_to_end_scene_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, scenes in [('train', ['a'] * 15 + ['b'] * 15 + ['c'] * 15 + ['d'] * 15 + ['e'] * 3),
                                   ('val', ['f'] * 3 + ['g'] * 3)]:
                total = len(scenes) * 50
                positions = np.column_stack([np.arange(total) * .25, np.zeros(total)]).astype(np.float32)
                if split == 'train':
                    # Three distinct source episodes, but the same complete pose stream.
                    for index in (61, 62):
                        positions[index * 50:(index + 1) * 50] = positions[3000:3050]
                with h5py.File(root / f'nav_continuous_{split}.h5', 'w') as h:
                    h.attrs['action_representation'] = 'continuous'
                    h['ep_len'] = np.full(len(scenes), 50)
                    h['ep_offset'] = np.arange(len(scenes)) * 50
                    h['pixels'] = np.zeros((total, 1, 1, 3), dtype=np.uint8)
                    h['action'] = np.tile(np.array([.25, 0, 0], dtype=np.float32), (total, 1))
                    h['position_world'] = positions
                    h['yaw_world'] = np.zeros((total, 1), dtype=np.float32)
                    h.create_dataset('scene_id', data=np.array(np.repeat(scenes, 50), dtype=h5py.string_dtype()))
            output = root / 'output'
            argv = ['build', '--source-root', str(root), '--output-root', str(output),
                    '--singleton-policy', 'train-only']
            with patch('sys.argv', argv), contextlib.redirect_stdout(io.StringIO()):
                main()
            manifest = json.loads((output / 'split_manifest.json').read_text())
            self.assertEqual(manifest['protocol'], 'generalization_waypoint5_v2')
            self.assertEqual(manifest['scene_coverage'], {
                'train': ['a', 'b', 'c', 'd', 'e'], 'seen_val': ['a', 'b', 'c', 'd'],
                'unseen_val': ['f', 'g'], 'train_only_singleton': ['e']})
            self.assertTrue({60, 61, 62}.issubset(manifest['train_ids']))
            ready = json.loads((output / 'READY.json').read_text())
            self.assertEqual(ready['train']['four_frame_windows'], 1785)
            self.assertEqual(ready['seen_val']['four_frame_windows'], 420)

    def test_end_to_end_three_way_split_and_ready_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, scenes, per_scene in [('train', ['a', 'b', 'c', 'd', 'e'], 15),
                                              ('val', ['f', 'g'], 5)]:
                total_episodes = len(scenes) * per_scene
                total = total_episodes * 50
                with h5py.File(root / f'nav_continuous_{split}.h5', 'w') as h:
                    h.attrs['action_representation'] = 'continuous'
                    h['ep_len'] = np.full(total_episodes, 50)
                    h['ep_offset'] = np.arange(total_episodes) * 50
                    h['pixels'] = np.zeros((total, 1, 1, 3), dtype=np.uint8)
                    h['action'] = np.tile(np.array([.25, 0, 0], dtype=np.float32), (total, 1))
                    h['position_world'] = np.column_stack([np.arange(total) * .25, np.zeros(total)]).astype(np.float32)
                    h['yaw_world'] = np.zeros((total, 1), dtype=np.float32)
                    ids = np.repeat(np.repeat(scenes, per_scene), 50)
                    h.create_dataset('scene_id', data=np.array(ids, dtype=h5py.string_dtype()))
            output = root / 'output'
            with patch('sys.argv', ['build', '--source-root', str(root), '--output-root', str(output)]):
                with contextlib.redirect_stdout(io.StringIO()):
                    main()
            ready = json.loads((output / 'READY.json').read_text())
            self.assertEqual(ready['train']['four_frame_windows'], 2100)
            self.assertEqual(ready['seen_val']['four_frame_windows'], 525)
            manifest = json.loads((output / 'split_manifest.json').read_text())
            self.assertFalse(set(manifest['train_ids']) & set(manifest['seen_val_ids']))
            self.assertEqual(len(manifest['train_ids']), 60)
            self.assertEqual(len(manifest['seen_val_ids']), 15)

    def test_grouped_deterministic_split(self):
        records = [dict(index=i, scene='scene', pose_fingerprint=key)
                   for i, key in enumerate(['duplicate', 'duplicate', 'b', 'c', 'd', 'e'])]
        train, seen = split_records(records)
        self.assertEqual((train, seen), split_records(records))
        self.assertFalse(set(train) & set(seen))
        self.assertEqual(set(train) | set(seen), set(range(6)))
        self.assertEqual(0 in train, 1 in train)
        self.assertTrue(train and seen)

    def test_selected_episode_phases_do_not_cross_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source.h5'
            with h5py.File(source, 'w') as h:
                h.attrs['action_representation'] = 'continuous'
                h['ep_len'] = [25, 25]
                h['ep_offset'] = [0, 25]
                h['pixels'] = np.arange(50, dtype=np.uint8)[:, None, None, None].repeat(3, 3)
                h['action'] = np.tile(np.array([.25, 0, 0], dtype=np.float32), (50, 1))
                h['position_world'] = np.zeros((50, 2), dtype=np.float32)
                h['yaw_world'] = np.zeros((50, 1), dtype=np.float32)
                h.create_dataset('scene_id', data=np.array(['scene'] * 50, dtype=h5py.string_dtype()))
            counts = []
            for index in (0, 1):
                dest = root / f'part{index}.h5'
                counts.append(build(source, dest, episode_indices=[index]))
                with h5py.File(dest, 'r') as h:
                    self.assertEqual(set(h['source_episode_index'][:]), {index})
                    self.assertEqual(set(h['source_phase'][:]), set(range(5)))
                    self.assertEqual(len(h['ep_len']), 5)
                    np.testing.assert_allclose(h['action'][0], [1.25, 0, 0])
                    self.assertEqual(int(h['pixels'][0, 0, 0, 0]), 25 * index)
                with self.assertRaises(FileExistsError):
                    build(source, dest, episode_indices=[index])
            self.assertEqual(counts[0]['four_frame_windows'], 10)
            with h5py.File(source, 'r') as h:
                self.assertEqual(len(h['pixels']), 50)


if __name__ == '__main__':
    unittest.main()
