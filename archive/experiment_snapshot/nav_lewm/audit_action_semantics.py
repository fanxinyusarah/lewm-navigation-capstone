"""Read-only audit of navigation action meaning, timing, and F5 chunking.

This compares the matched continuous-pose and discrete-command HDF5 files.
It does not choose a representation from model loss and never changes either
file.  The token/transition summaries make an off-by-one shift visible: for a
causal action stream, a FORWARD/turn token's expected signed motion should be
strongest at lag zero, not the adjacent transition.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from .action_representation import ACTION_TOKEN_NAMES, DiscreteAction


def _summary(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {"count": 0}
    return {
        "count": int(len(values)),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p10": float(np.quantile(values, 0.10)),
        "p90": float(np.quantile(values, 0.90)),
    }


def _transition_indices(offsets: np.ndarray, lengths: np.ndarray, lag: int) -> np.ndarray:
    """Indices t where both causal token[t] and continuous[t + lag] exist."""

    result = []
    for offset, length in zip(offsets, lengths, strict=True):
        start, end = int(offset), int(offset + length)
        low = max(start, start - lag)
        # Token t must have a following image; transition t + lag must too.
        high = min(end - 1, end - 1 - lag)
        if low < high:
            result.append(np.arange(low, high, dtype=np.int64))
    return np.concatenate(result) if result else np.empty(0, dtype=np.int64)


def _expected_signal(token: int, action: np.ndarray) -> np.ndarray:
    """Signed physical signal expected for one source-navigation token."""

    if token == int(DiscreteAction.FORWARD):
        return action[:, 0]
    if token == int(DiscreteAction.TURN_LEFT):
        return action[:, 2]
    if token == int(DiscreteAction.TURN_RIGHT):
        return -action[:, 2]
    return np.linalg.norm(action[:, :2], axis=1)


def audit_pair(continuous_path: Path, discrete_path: Path, frameskip: int = 5) -> dict[str, object]:
    """Return schema, timing, and F5-window evidence for one matched split."""

    if frameskip < 1:
        raise ValueError("frameskip must be positive")
    with h5py.File(continuous_path, "r") as con, h5py.File(discrete_path, "r") as disc:
        for handle, expected in ((con, "continuous"), (disc, "discrete")):
            if handle.attrs.get("action_representation", "") != expected:
                raise ValueError(f"{handle.filename} is not a {expected} file")
        required = ("ep_len", "ep_offset", "position_world", "yaw_world", "scene_id")
        pair_match = {
            key: bool(np.array_equal(con[key][:], disc[key][:])) for key in required
        }
        if not all(pair_match.values()):
            raise ValueError(f"matched HDF5 metadata differs: {pair_match}")

        continuous = np.asarray(con["action"][:], dtype=np.float64)
        tokens = np.asarray(disc["action"][:], dtype=np.int64).reshape(-1)
        offsets = np.asarray(con["ep_offset"][:], dtype=np.int64)
        lengths = np.asarray(con["ep_len"][:], dtype=np.int64)
        if continuous.shape != (len(tokens), 3):
            raise ValueError("continuous/discrete action rows do not share a timeline")

        result: dict[str, object] = {
            "continuous_path": str(continuous_path),
            "discrete_path": str(discrete_path),
            "metadata_exact_match": pair_match,
            "episodes": int(len(lengths)),
            "frames": int(len(tokens)),
            "frameskip": frameskip,
            "token_counts": {
                ACTION_TOKEN_NAMES[token]: int(np.sum(tokens == token))
                for token in sorted(ACTION_TOKEN_NAMES)
            },
            "timing_by_token": {},
        }

        for token, name in ACTION_TOKEN_NAMES.items():
            record: dict[str, object] = {}
            for lag in (-1, 0, 1):
                indices = _transition_indices(offsets, lengths, lag)
                selected = indices[tokens[indices] == token]
                action = continuous[selected + lag]
                record[str(lag)] = {
                    "count": int(len(selected)),
                    "forward_m": _summary(action[:, 0]),
                    "left_m": _summary(action[:, 1]),
                    "yaw_rad": _summary(action[:, 2]),
                    "expected_signed_signal": _summary(_expected_signal(token, action)),
                }
            result["timing_by_token"][name] = record

        # Exact F5 contract used by the current training config. A sample has
        # images at s, s+5, s+10, s+15. Predictor positions use raw action
        # chunks [s:s+5], [s+5:s+10], [s+10:s+15]; the fourth chunk is loaded
        # by the generic reader but unused by a history_size=3 prediction.
        span = 4 * frameskip
        windows = sum(max(0, int(length) - span + 1) for length in lengths)
        input_token_count = 0
        stop_in_input = 0
        for offset, length in zip(offsets, lengths, strict=True):
            for start in range(int(offset), int(offset + length - span + 1)):
                input_tokens = tokens[start : start + 3 * frameskip]
                input_token_count += len(input_tokens)
                stop_in_input += int(np.sum(input_tokens == int(DiscreteAction.STOP)))
        result["f5_contract"] = {
            "image_offsets": [0, frameskip, 2 * frameskip, 3 * frameskip],
            "predictor_action_raw_ranges": [
                [0, frameskip], [frameskip, 2 * frameskip], [2 * frameskip, 3 * frameskip]
            ],
            "windows": int(windows),
            "input_action_tokens": int(input_token_count),
            "stop_tokens_in_predictor_input": int(stop_in_input),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continuous", type=Path, required=True)
    parser.add_argument("--discrete", type=Path, required=True)
    parser.add_argument("--frameskip", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(audit_pair(args.continuous, args.discrete, args.frameskip), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
