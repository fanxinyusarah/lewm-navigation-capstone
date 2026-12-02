"""CPU-only checks for the locked Nav-LeWM data contract."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nav_lewm.action_representation import DiscreteAction, derive_relative_actions, discretize_relative_actions
from nav_lewm.build_hdf5 import build_datasets
from nav_lewm.interndata_n1 import (
    _pose_matrices,
    vln_ce_discrete_transition_tokens,
    vln_ce_transition_actions,
)
from nav_lewm.lewm_extension import TokenEmbedder
from nav_lewm.validate_hdf5 import validate_matched_pair


class TestActionRepresentation(unittest.TestCase):
    def test_world_motion_is_rotated_into_current_robot_frame(self) -> None:
        position = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float32)
        yaw = np.array([0.0, np.pi / 2.0, np.pi / 2.0], dtype=np.float32)
        action = derive_relative_actions(position, yaw)
        np.testing.assert_allclose(action[0], [1.0, 0.0, np.pi / 2.0], atol=1e-6)
        np.testing.assert_allclose(action[1], [1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_equal(action[2], np.zeros(3, dtype=np.float32))

    def test_discrete_vocabulary(self) -> None:
        actions = np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.2], [0.2, 0.0, 0.0], [0.2, 0.0, -0.2], [-0.2, 0.0, 0.2]],
            dtype=np.float32,
        )
        tokens = discretize_relative_actions(actions, translation_threshold_m=0.05, turn_threshold_rad=0.1)
        self.assertEqual(tokens[:, 0].tolist(), [
            DiscreteAction.STOP,
            DiscreteAction.TURN_LEFT,
            DiscreteAction.FORWARD,
            DiscreteAction.FORWARD_RIGHT,
            DiscreteAction.REVERSE_LEFT,
        ])

    def test_vln_ce_pose_actions_use_camera_local_axes(self) -> None:
        transforms = np.repeat(np.eye(4, dtype=np.float64)[None], 3, axis=0)
        # VLN-CE's horizontal camera-forward axis is +z; +x is right.
        transforms[1, 2, 3] = 1.0
        transforms[2, 2, 3] = 2.0
        actions = vln_ce_transition_actions(transforms)
        np.testing.assert_allclose(actions, [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    def test_vln_ce_pose_parser_and_discrete_alignment(self) -> None:
        import pandas as pd

        matrices = np.repeat(np.eye(4)[None], 2, axis=0)
        flat = _pose_matrices(pd.Series([row.reshape(-1) for row in matrices]), Path("flat.parquet"))
        nested = _pose_matrices(pd.Series([row for row in matrices]), Path("nested.parquet"))
        object_rows = []
        for matrix in matrices:
            object_row = np.empty(4, dtype=object)
            for index, row in enumerate(matrix):
                object_row[index] = row
            object_rows.append(object_row)
        pyarrow_style = _pose_matrices(pd.Series(object_rows), Path("pyarrow.parquet"))
        np.testing.assert_equal(flat, matrices)
        np.testing.assert_equal(nested, matrices)
        np.testing.assert_equal(pyarrow_style, matrices)
        tokens = vln_ce_discrete_transition_tokens(pd.Series([-1, 1, 3, 2]), Path("actions.parquet"))
        self.assertEqual(tokens[:, 0].tolist(), [
            DiscreteAction.FORWARD,
            DiscreteAction.TURN_LEFT,
            DiscreteAction.TURN_RIGHT,
            DiscreteAction.STOP,
        ])


class TestHDF5Builder(unittest.TestCase):
    def test_matched_scene_split_and_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            for scene, offset in (("scene_train", 0), ("scene_val", 10)):
                pixels = np.full((4, 8, 8, 3), offset, dtype=np.uint8)
                position = np.stack([np.arange(4, dtype=np.float32), np.zeros(4)], axis=1)
                np.savez(raw / f"{scene}.npz", pixels=pixels, position_world=position, yaw_world=np.zeros(4), scene_id=np.array(scene))
            split = root / "split.json"
            split.write_text(json.dumps({"train": ["scene_train"], "val": ["scene_val"]}))
            out = root / "out"
            build_datasets(raw, split, out)
            for representation in ("continuous", "discrete"):
                validate_matched_pair(
                    out / f"nav_{representation}_train.h5",
                    out / f"nav_{representation}_val.h5",
                    representation,
                )


class TestTokenEmbedder(unittest.TestCase):
    def test_token_embedding_shape_and_integer_input(self) -> None:
        import torch

        encoder = TokenEmbedder(input_dim=1, emb_dim=7, num_tokens=9)
        encoded = encoder(torch.tensor([[[0], [8]], [[1], [2]]], dtype=torch.int64))
        self.assertEqual(tuple(encoded.shape), (2, 2, 7))

    def test_ordered_token_chunk_embedding_shape(self) -> None:
        import torch

        encoder = TokenEmbedder(input_dim=5, emb_dim=7, num_tokens=9)
        encoded = encoder(
            torch.tensor(
                [[[0, 1, 2, 3, 4], [4, 3, 2, 1, 0]], [[1, 1, 1, 1, 1], [8, 7, 6, 5, 4]]],
                dtype=torch.int64,
            )
        )
        self.assertEqual(tuple(encoded.shape), (2, 2, 7))


if __name__ == "__main__":
    unittest.main()
