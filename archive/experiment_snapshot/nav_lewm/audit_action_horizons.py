"""Audit whether navigation action labels match the future-latent horizon.

LeWM's supervised target is shifted by ``num_preds`` positions.  A navigation
action used at position ``t`` must therefore describe a waypoint that can
cause the transition from its source image to that shifted target.  This tool
does not train a model or alter data.  It reports the physical displacement
and heading change available at several frame horizons in an existing HDF5
file, and checks that the stored one-step action is consistent with the audit
pose metadata.

Use the output to pre-register a meaningful waypoint horizon before creating
another action-conditioned training condition.  Do not choose a horizon after
looking at model loss.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np

from .action_representation import DiscreteAction


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _quantiles(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        raise ValueError("cannot summarize an empty array")
    return {
        "count": int(values.size),
        "p10": float(np.quantile(values, 0.10)),
        "median": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "mean": float(np.mean(values)),
    }


def _transition_statistics(
    positions: np.ndarray, yaw: np.ndarray, offsets: np.ndarray, lengths: np.ndarray, horizon: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return world displacement and absolute heading change at a fixed horizon."""

    if horizon < 1:
        raise ValueError("horizon must be positive")
    distances: list[np.ndarray] = []
    turns: list[np.ndarray] = []
    for offset, length in zip(offsets, lengths, strict=True):
        start, end = int(offset), int(offset + length)
        if length <= horizon:
            continue
        delta = positions[start + horizon : end] - positions[start : end - horizon]
        distances.append(np.linalg.norm(delta, axis=1))
        turns.append(np.abs(_wrap_angle(yaw[start + horizon : end] - yaw[start : end - horizon])))
    if not distances:
        raise ValueError(f"no episode has more than {horizon} frames")
    return np.concatenate(distances), np.concatenate(turns)


def audit_file(path: Path, horizons: Iterable[int]) -> dict[str, object]:
    """Read one continuous HDF5 file and return a JSON-serializable audit."""

    with h5py.File(path, "r") as handle:
        required = {"action", "position_world", "yaw_world", "ep_offset", "ep_len"}
        missing = required.difference(handle.keys())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")

        action = np.asarray(handle["action"])
        positions = np.asarray(handle["position_world"], dtype=np.float64)
        yaw = np.asarray(handle["yaw_world"], dtype=np.float64).reshape(-1)
        offsets = np.asarray(handle["ep_offset"], dtype=np.int64)
        lengths = np.asarray(handle["ep_len"], dtype=np.int64)
        if positions.ndim != 2 or positions.shape[1] < 2:
            raise ValueError(f"{path}: expected position_world shaped (T, >=2)")
        if len(action) != len(positions) or len(yaw) != len(positions):
            raise ValueError(f"{path}: action/pose lengths do not match")

        result: dict[str, object] = {
            "path": str(path),
            "episodes": int(len(lengths)),
            "frames": int(len(positions)),
            "action_representation": str(handle.attrs.get("action_representation", "")),
            "horizons": {},
        }
        for horizon in horizons:
            distance, turn = _transition_statistics(positions[:, :2], yaw, offsets, lengths, horizon)
            result["horizons"][str(horizon)] = {
                "world_displacement_m": _quantiles(distance),
                "absolute_heading_change_rad": _quantiles(turn),
                "moving_fraction_gt_5cm": float(np.mean(distance > 0.05)),
                "turning_fraction_gt_5deg": float(np.mean(turn > np.deg2rad(5.0))),
            }

        # The stored A0 is a local 1-step transform.  Its translation magnitude
        # must equal the metadata's 1-step world displacement in this planar
        # source, while yaw should equal the wrapped yaw change.  This catches
        # off-by-one action shifts without treating pose metadata as an input.
        if action.ndim == 2 and action.shape[1] == 3:
            expected_distance, expected_turn = _transition_statistics(
                positions[:, :2], yaw, offsets, lengths, 1
            )
            stored_translation: list[np.ndarray] = []
            stored_turn: list[np.ndarray] = []
            for offset, length in zip(offsets, lengths, strict=True):
                start, end = int(offset), int(offset + length)
                if length > 1:
                    stored_translation.append(np.linalg.norm(action[start : end - 1, :2], axis=1))
                    stored_turn.append(np.abs(action[start : end - 1, 2]))
            stored_translation_flat = np.concatenate(stored_translation)
            stored_turn_flat = np.concatenate(stored_turn)
            result["one_step_alignment"] = {
                "translation_abs_error_m": _quantiles(
                    np.abs(stored_translation_flat - expected_distance)
                ),
                "heading_abs_error_rad": _quantiles(
                    np.abs(stored_turn_flat - expected_turn)
                ),
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", type=Path, required=True, help="continuous-action HDF5 file")
    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5, 8, 10, 16],
        help="positive source-frame offsets to audit",
    )
    args = parser.parse_args()
    if any(value < 1 for value in args.horizons):
        parser.error("--horizons accepts only positive integers")
    print(json.dumps(audit_file(args.hdf5, args.horizons), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
