"""Build matched LeWM HDF5 datasets from recorded simulation episodes.

Raw episode contract (one ``.npz`` per episode):

    pixels          uint8, (T, H, W, 3), RGB observations
    position_world  float, (T, >=2), robot/camera world position in metres
    yaw_world       float, (T,), robot/camera yaw in radians
    scene_id        optional scalar string; otherwise derived from filename

The writer emits four files with an identical episode membership per split:
``nav_continuous_{train,val}.h5`` and ``nav_discrete_{train,val}.h5``.  The
only difference is the representation in their ``action`` column.  It never
performs a frame-level random split: scenes must be supplied explicitly.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np

from .action_representation import (
    ACTION_TOKEN_NAMES,
    NUM_ACTION_TOKENS,
    derive_relative_actions,
    discretize_relative_actions,
)

SCHEMA_VERSION = "nav-lewm-v1"


@dataclass(frozen=True)
class Episode:
    scene_id: str
    source_path: Path
    pixels: np.ndarray
    position_world: np.ndarray
    yaw_world: np.ndarray
    # When supplied, this is the authoritative transition action rather than
    # an action inferred from position/yaw.  It is used for InternData-N1's
    # NavDP 4x4 trajectory matrices, whose camera-axis convention should not
    # be silently replaced by a guessed world-yaw convention.
    continuous_action: np.ndarray | None = None
    # Some released navigation datasets already provide a causal discrete
    # command stream.  Retaining it avoids re-binning the same actions with a
    # second, arbitrary thresholding rule.  It is always `(T, 1)` token ids.
    discrete_action: np.ndarray | None = None


def _as_scene_id(value: np.ndarray | str | bytes | None, fallback: str) -> str:
    if value is None:
        return fallback
    scalar = np.asarray(value)
    if scalar.size != 1:
        raise ValueError("scene_id must be a scalar")
    item = scalar.reshape(-1)[0]
    if isinstance(item, bytes):
        item = item.decode("utf-8")
    return str(item)


def load_episode(path: Path) -> Episode:
    """Read and validate one raw collector episode without modifying it."""

    with np.load(path, allow_pickle=False) as raw:
        required = {"pixels", "position_world", "yaw_world"}
        missing = required.difference(raw.files)
        if missing:
            raise ValueError(f"{path}: missing required arrays {sorted(missing)}")
        pixels = np.asarray(raw["pixels"])
        positions = np.asarray(raw["position_world"], dtype=np.float32)
        yaw = np.asarray(raw["yaw_world"], dtype=np.float32).reshape(-1)
        scene_id = _as_scene_id(raw["scene_id"] if "scene_id" in raw.files else None, path.stem)

    if pixels.ndim != 4 or pixels.shape[-1] != 3:
        raise ValueError(f"{path}: pixels must have shape (T, H, W, 3)")
    if pixels.dtype != np.uint8:
        raise ValueError(f"{path}: pixels must be uint8 RGB, got {pixels.dtype}")
    if pixels.shape[0] != positions.shape[0] or pixels.shape[0] != yaw.shape[0]:
        raise ValueError(f"{path}: pixels, position_world, and yaw_world need equal T")
    if pixels.shape[0] < 2:
        raise ValueError(f"{path}: an episode needs at least two observations")

    # Validates pose values and alignment before any file is written.
    derive_relative_actions(positions, yaw)
    return Episode(scene_id, path, pixels, positions, yaw)


def discover_episodes(input_dir: Path) -> list[Episode]:
    paths = sorted(input_dir.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"no .npz episode archives found in {input_dir}")
    return [load_episode(path) for path in paths]


def load_split_spec(path: Path) -> dict[str, set[str]]:
    """Load ``{"train": [...], "val": [...]}`` and reject scene overlap."""

    with path.open() as handle:
        value = json.load(handle)
    if set(value) != {"train", "val"}:
        raise ValueError("split JSON must contain exactly the keys 'train' and 'val'")
    split = {name: {str(item) for item in scenes} for name, scenes in value.items()}
    if not split["train"] or not split["val"]:
        raise ValueError("train and val must each contain at least one scene")
    overlap = split["train"].intersection(split["val"])
    if overlap:
        raise ValueError(f"scene split overlap: {sorted(overlap)}")
    return split


def _episode_payload(
    episode: Episode,
    representation: str,
    translation_threshold_m: float,
    turn_threshold_rad: float,
) -> dict[str, np.ndarray]:
    continuous = (
        np.asarray(episode.continuous_action, dtype=np.float32)
        if episode.continuous_action is not None
        else derive_relative_actions(episode.position_world, episode.yaw_world)
    )
    if continuous.shape != (episode.pixels.shape[0], 3):
        raise ValueError(
            f"{episode.source_path}: continuous action must have shape "
            f"(T, 3), got {continuous.shape}"
        )
    if not np.isfinite(continuous).all():
        raise ValueError(f"{episode.source_path}: continuous action must be finite")
    if representation == "continuous":
        action = continuous
    elif representation == "discrete":
        if episode.discrete_action is None:
            action = discretize_relative_actions(
                continuous,
                translation_threshold_m=translation_threshold_m,
                turn_threshold_rad=turn_threshold_rad,
            )
        else:
            action = np.asarray(episode.discrete_action)
            if action.shape == (episode.pixels.shape[0],):
                action = action.reshape(-1, 1)
            if action.shape != (episode.pixels.shape[0], 1):
                raise ValueError(
                    f"{episode.source_path}: discrete action must have shape "
                    f"(T, 1), got {action.shape}"
                )
            if not np.issubdtype(action.dtype, np.integer):
                raise ValueError(f"{episode.source_path}: discrete action must be integer token ids")
            action = action.astype(np.int64, copy=False)
            if action.min() < 0 or action.max() >= NUM_ACTION_TOKENS:
                raise ValueError(
                    f"{episode.source_path}: discrete token ids must be in "
                    f"[0, {NUM_ACTION_TOKENS - 1}]"
                )
    else:
        raise ValueError(f"unknown representation: {representation}")

    t = episode.pixels.shape[0]
    return {
        "pixels": episode.pixels,
        "action": action,
        # Stored only for auditing/visualisation; excluded from LeWM inputs.
        "position_world": episode.position_world.astype(np.float32),
        "yaw_world": episode.yaw_world.astype(np.float32).reshape(t, 1),
        "scene_id": np.asarray([episode.scene_id] * t, dtype=h5py.string_dtype("utf-8")),
    }


def _write_dataset(
    output_path: Path,
    episodes: Iterable[Episode],
    *,
    representation: str,
    translation_threshold_m: float,
    turn_threshold_rad: float,
) -> tuple[int, int]:
    """Write an HDF5 file compatible with stable-worldmodel's HDF5Dataset."""

    episodes = list(episodes)
    if not episodes:
        raise ValueError(f"refusing to create empty dataset: {output_path}")
    payloads = [
        _episode_payload(ep, representation, translation_threshold_m, turn_threshold_rad)
        for ep in episodes
    ]
    sample = payloads[0]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(output_path, "w", libver="latest") as handle:
        for name, values in sample.items():
            per_step_shape = values.shape[1:]
            dtype = h5py.string_dtype("utf-8") if name == "scene_id" else values.dtype
            handle.create_dataset(
                name,
                shape=(0, *per_step_shape),
                maxshape=(None, *per_step_shape),
                dtype=dtype,
                chunks=(1, *per_step_shape),
            )
        handle.create_dataset("ep_len", shape=(0,), maxshape=(None,), dtype=np.int32)
        handle.create_dataset("ep_offset", shape=(0,), maxshape=(None,), dtype=np.int64)

        offset = 0
        for payload in payloads:
            length = payload["pixels"].shape[0]
            if any(value.shape[0] != length for value in payload.values()):
                raise ValueError(f"misaligned payload for {output_path}")
            for name, values in payload.items():
                ds = handle[name]
                ds.resize(offset + length, axis=0)
                ds[offset : offset + length] = values
            episode_idx = handle["ep_len"].shape[0]
            handle["ep_len"].resize(episode_idx + 1, axis=0)
            handle["ep_offset"].resize(episode_idx + 1, axis=0)
            handle["ep_len"][episode_idx] = length
            handle["ep_offset"][episode_idx] = offset
            offset += length

        handle.attrs["schema_version"] = SCHEMA_VERSION
        handle.attrs["action_representation"] = representation
        handle.attrs["coordinate_convention"] = "[forward_m, left_m, delta_yaw_rad] in pose_t frame"
        handle.attrs["terminal_action"] = "zero"
        handle.attrs["source_episode_count"] = len(payloads)
        if representation == "discrete":
            handle.attrs["num_action_tokens"] = NUM_ACTION_TOKENS
            handle.attrs["action_token_names_json"] = json.dumps(ACTION_TOKEN_NAMES)
            handle.attrs["translation_threshold_m"] = translation_threshold_m
            handle.attrs["turn_threshold_rad"] = turn_threshold_rad
    return len(payloads), offset


def build_datasets(
    input_dir: Path,
    split_json: Path,
    output_dir: Path,
    *,
    translation_threshold_m: float = 0.05,
    turn_threshold_rad: float = float(np.deg2rad(5.0)),
) -> dict[str, tuple[int, int]]:
    """Build the two matched representations and return split counts."""

    split = load_split_spec(split_json)
    episodes = discover_episodes(input_dir)
    seen = {episode.scene_id for episode in episodes}
    unknown = seen.difference(split["train"].union(split["val"]))
    missing = split["train"].union(split["val"]).difference(seen)
    if unknown:
        raise ValueError(f"episodes use scenes absent from split JSON: {sorted(unknown)}")
    if missing:
        raise ValueError(f"split JSON mentions scenes with no episodes: {sorted(missing)}")

    return build_datasets_from_episodes(
        episodes,
        split,
        output_dir,
        translation_threshold_m=translation_threshold_m,
        turn_threshold_rad=turn_threshold_rad,
    )


def build_datasets_from_episodes(
    episodes: Iterable[Episode],
    split: dict[str, set[str]],
    output_dir: Path,
    *,
    translation_threshold_m: float = 0.05,
    turn_threshold_rad: float = float(np.deg2rad(5.0)),
) -> dict[str, tuple[int, int]]:
    """Build matched files from validated in-memory episodes.

    This is used by the generic NPZ collector as well as the direct
    InternData-N1 adapter.  ``split`` has already been checked for train/val
    overlap by :func:`load_split_spec` or an equivalent caller.
    """

    episodes = list(episodes)
    overlap = set(split["train"]).intersection(split["val"])
    if overlap:
        raise ValueError(f"scene split overlap: {sorted(overlap)}")
    result = {}
    for split_name in ("train", "val"):
        selected = [episode for episode in episodes if episode.scene_id in split[split_name]]
        if not selected:
            raise ValueError(f"no episodes selected for {split_name} split")
        unexpected = {episode.scene_id for episode in episodes}.difference(split["train"].union(split["val"]))
        if unexpected:
            raise ValueError(f"episodes use scenes absent from split JSON: {sorted(unexpected)}")
        for representation in ("continuous", "discrete"):
            target = output_dir / f"nav_{representation}_{split_name}.h5"
            result[f"{representation}_{split_name}"] = _write_dataset(
                target,
                selected,
                representation=representation,
                translation_threshold_m=translation_threshold_m,
                turn_threshold_rad=turn_threshold_rad,
            )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--split-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--translation-threshold-m", type=float, default=0.05)
    parser.add_argument("--turn-threshold-deg", type=float, default=5.0)
    args = parser.parse_args()

    counts = build_datasets(
        args.input_dir,
        args.split_json,
        args.output_dir,
        translation_threshold_m=args.translation_threshold_m,
        turn_threshold_rad=float(np.deg2rad(args.turn_threshold_deg)),
    )
    for name, (episodes, frames) in counts.items():
        print(f"{name}: {episodes} episodes, {frames} frames")


if __name__ == "__main__":
    main()
