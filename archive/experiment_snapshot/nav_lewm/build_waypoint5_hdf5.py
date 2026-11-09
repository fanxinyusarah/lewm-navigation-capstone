"""Build a scene-disjoint, pre-strided 5-frame waypoint dataset for LeWM.

The existing F5 condition gives each predictor position five primitive
transitions (15 values).  This builder creates the supervisor-requested
alternative: one composed relative waypoint ``[forward, left, heading]``
from an image to the next image five source frames later.  It uses five phase
offsets per source episode, preserving nearly all usable navigation windows
without crossing an episode boundary.

Source HDF5 files are read-only. New files use the normal LeWM HDF5 schema,
but their rows are already spaced by ``--stride``; training must therefore use
``frameskip=1``.  This is a new A3 representation, not a replacement for A0
or A1.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


def _compose_waypoint(actions: np.ndarray) -> np.ndarray:
    """Compose causal local `[forward, left, yaw]` steps in the first frame."""

    transform = np.eye(4, dtype=np.float64)
    for forward, left, yaw in np.asarray(actions, dtype=np.float64):
        cos, sin = np.cos(yaw), np.sin(yaw)
        step = np.array(
            [[cos, 0.0, sin, -left], [0.0, 1.0, 0.0, 0.0], [-sin, 0.0, cos, forward], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        transform = transform @ step
    return np.array(
        [transform[2, 3], -transform[0, 3], np.arctan2(transform[0, 2], transform[2, 2])],
        dtype=np.float32,
    )


def _create_columns(dst: h5py.File, src: h5py.File) -> None:
    pixels = src["pixels"]
    dst.create_dataset("pixels", shape=(0, *pixels.shape[1:]), maxshape=(None, *pixels.shape[1:]), dtype=pixels.dtype,
                       chunks=(1, *pixels.shape[1:]))
    dst.create_dataset("action", shape=(0, 3), maxshape=(None, 3), dtype=np.float32, chunks=(1, 3))
    for name in ("position_world", "yaw_world"):
        source = src[name]
        dst.create_dataset(name, shape=(0, *source.shape[1:]), maxshape=(None, *source.shape[1:]), dtype=source.dtype,
                           chunks=(1, *source.shape[1:]))
    dst.create_dataset("scene_id", shape=(0,), maxshape=(None,), dtype=h5py.string_dtype("utf-8"), chunks=(1,))
    dst.create_dataset("ep_len", shape=(0,), maxshape=(None,), dtype=np.int32)
    dst.create_dataset("ep_offset", shape=(0,), maxshape=(None,), dtype=np.int64)


def build(source_path: Path, output_path: Path, stride: int = 5, episode_indices=None) -> dict[str, int]:
    """Create one destination split atomically, refusing to overwrite it."""

    if stride < 2:
        raise ValueError("stride must be at least two source frames")
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"temporary output already exists: {temporary}")

    rows = episodes = windows = 0
    try:
        with h5py.File(source_path, "r") as src, h5py.File(temporary, "w", libver="latest") as dst:
            if src.attrs.get("action_representation", "") != "continuous":
                raise ValueError("source must be a continuous-action HDF5 file")
            required = {"pixels", "action", "position_world", "yaw_world", "scene_id", "ep_len", "ep_offset"}
            missing = required.difference(src.keys())
            if missing:
                raise ValueError(f"source missing columns {sorted(missing)}")
            _create_columns(dst, src)
            lengths = src['ep_len'][:]
            offsets = src['ep_offset'][:]
            selected = list(range(len(lengths))) if episode_indices is None else list(episode_indices)
            if not selected or len(set(selected)) != len(selected):
                raise ValueError('episode selection must be nonempty and unique')
            if any(not isinstance(i, (int, np.integer)) or i < 0 or i >= len(lengths) for i in selected):
                raise ValueError('invalid source episode index')
            dst.create_dataset('source_episode_index', shape=(0,), maxshape=(None,), dtype=np.int64)
            dst.create_dataset('source_phase', shape=(0,), maxshape=(None,), dtype=np.int32)
            source_actions = src["action"]
            for source_index in selected:
                offset, length = offsets[source_index], lengths[source_index]
                start, end = int(offset), int(offset + length)
                for phase in range(stride):
                    indices = np.arange(start + phase, end, stride, dtype=np.int64)
                    # Four rows are needed for history_size=3 plus one target.
                    if len(indices) < 4:
                        continue
                    action = np.zeros((len(indices), 3), dtype=np.float32)
                    for i, raw_index in enumerate(indices[:-1]):
                        action[i] = _compose_waypoint(source_actions[raw_index : raw_index + stride])
                    destination = slice(rows, rows + len(indices))
                    dst["pixels"].resize(rows + len(indices), axis=0)
                    dst["action"].resize(rows + len(indices), axis=0)
                    dst["position_world"].resize(rows + len(indices), axis=0)
                    dst["yaw_world"].resize(rows + len(indices), axis=0)
                    dst["scene_id"].resize(rows + len(indices), axis=0)
                    dst["pixels"][destination] = src["pixels"][indices]
                    dst["action"][destination] = action
                    dst["position_world"][destination] = src["position_world"][indices]
                    dst["yaw_world"][destination] = src["yaw_world"][indices]
                    dst["scene_id"][destination] = src["scene_id"][indices]
                    dst["ep_len"].resize(episodes + 1, axis=0)
                    dst["ep_offset"].resize(episodes + 1, axis=0)
                    dst["ep_len"][episodes] = len(indices)
                    dst["ep_offset"][episodes] = rows
                    dst['source_episode_index'].resize(episodes + 1, axis=0)
                    dst['source_phase'].resize(episodes + 1, axis=0)
                    dst['source_episode_index'][episodes] = source_index
                    dst['source_phase'][episodes] = phase
                    rows += len(indices)
                    episodes += 1
                    windows += len(indices) - 3
            dst.attrs["schema_version"] = "nav-lewm-v1"
            dst.attrs["action_representation"] = "continuous"
            dst.attrs["action_semantics"] = "composed_relative_waypoint"
            dst.attrs["source_frame_stride"] = stride
            dst.attrs["source_hdf5"] = str(source_path)
            dst.attrs["coordinate_convention"] = "[forward_m, left_m, delta_yaw_rad] in source image frame"
            dst.attrs["terminal_action"] = "zero"
            if not rows:
                raise ValueError("no four-frame waypoint trajectories were constructed")
        temporary.rename(output_path)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    return {"episodes": episodes, "frames": rows, "four_frame_windows": windows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=5)
    args = parser.parse_args()
    print(build(args.source, args.output, args.stride))


if __name__ == "__main__":
    main()
