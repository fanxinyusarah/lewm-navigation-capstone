"""Validate Nav-LeWM HDF5 files before a training job is submitted."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from .action_representation import NUM_ACTION_TOKENS


def _scene_ids(handle: h5py.File) -> set[str]:
    raw = handle["scene_id"][:]
    return {
        item.decode("utf-8") if isinstance(item, bytes) else str(item)
        for item in raw
    }


def validate_file(path: Path, representation: str) -> dict[str, int]:
    """Raise a clear error unless an HDF5 file is a valid experiment input."""

    with h5py.File(path, "r") as handle:
        required = {"pixels", "action", "position_world", "yaw_world", "scene_id", "ep_len", "ep_offset"}
        missing = required.difference(handle.keys())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        if handle.attrs.get("action_representation", "") != representation:
            raise ValueError(f"{path}: expected {representation!r} representation")

        lengths = handle["ep_len"][:]
        offsets = handle["ep_offset"][:]
        if len(lengths) == 0 or len(lengths) != len(offsets):
            raise ValueError(f"{path}: invalid episode metadata")
        expected_offsets = np.concatenate(([0], np.cumsum(lengths[:-1])))
        if not np.array_equal(offsets, expected_offsets):
            raise ValueError(f"{path}: ep_offset is not cumulative")
        total = int(lengths.sum())
        if any(handle[name].shape[0] != total for name in required - {"ep_len", "ep_offset"}):
            raise ValueError(f"{path}: columns do not share the declared total length")
        pixels = handle["pixels"]
        if pixels.ndim != 4 or pixels.shape[-1] != 3 or pixels.dtype != np.uint8:
            raise ValueError(f"{path}: pixels must be uint8 THWC RGB")
        action = handle["action"]
        if representation == "continuous":
            if action.shape[1:] != (3,) or not np.issubdtype(action.dtype, np.floating):
                raise ValueError(f"{path}: continuous actions must be float (T, 3)")
        elif representation == "discrete":
            if action.shape[1:] != (1,) or not np.issubdtype(action.dtype, np.integer):
                raise ValueError(f"{path}: discrete actions must be integer (T, 1)")
            ids = action[:]
            if ids.min() < 0 or ids.max() >= NUM_ACTION_TOKENS:
                raise ValueError(f"{path}: token IDs must lie in [0, {NUM_ACTION_TOKENS})")
        else:
            raise ValueError(f"unknown representation: {representation}")
        return {"episodes": len(lengths), "frames": total, "scenes": len(_scene_ids(handle))}


def validate_matched_pair(train_path: Path, val_path: Path, representation: str) -> None:
    train = validate_file(train_path, representation)
    val = validate_file(val_path, representation)
    with h5py.File(train_path, "r") as train_h5, h5py.File(val_path, "r") as val_h5:
        overlap = _scene_ids(train_h5).intersection(_scene_ids(val_h5))
    if overlap:
        raise ValueError(f"scene leakage between train and val: {sorted(overlap)}")
    print(f"{representation}: train={train}, val={val}; scene split is disjoint")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--representation", choices=("continuous", "discrete"), required=True)
    args = parser.parse_args()
    validate_matched_pair(args.train, args.val, args.representation)


if __name__ == "__main__":
    main()
