"""Build matched LeWM HDF5 files from released InternData-N1 VLN-CE scenes.

InternData-N1 stores each scene in a ``.tar.gz`` archive. An extracted VLN-CE
scene has episode parquets plus multi-view RGB folders::

    SCENE/
      data/chunk-000/episode_000000.parquet
      videos/chunk-000/observation.images.rgb.125cm_0deg/
          episode_000000_0.jpg

For a chosen camera view, ``pose.<view>`` is a 4x4 camera-to-world pose. The
released ``action`` is attached to the arrived-at frame: the action at row
``t+1`` causes the pose/image transition from ``t`` to ``t+1``. We therefore
shift it one position left for a causal LeWM input and set the terminal token
to STOP. This was checked against the released pose/action stream: labels 1,
2, and 3 align with forward, negative-yaw turn, and positive-yaw turn.

The continuous condition is derived from those same consecutive poses. In this
camera convention, local forward is relative +z, local left is relative -x,
and heading rotates about the local y axis. The adapter reads pixels only; it
never uses instruction, goal, or future-pose columns as model input.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .action_representation import DiscreteAction, wrap_angle
from .build_hdf5 import Episode, build_datasets_from_episodes, load_split_spec


FRAME_RE = re.compile(r"^episode_(\d+)_(\d+)\.jpg$")

# InternData-N1 VLN-CE uses Habitat-style codes, with -1 for its terminal
# sentinel. Token ids deliberately reuse the frozen project vocabulary.
VLN_CE_ACTION_TO_TOKEN = {
    -1: int(DiscreteAction.STOP),
    1: int(DiscreteAction.FORWARD),
    2: int(DiscreteAction.TURN_RIGHT),
    3: int(DiscreteAction.TURN_LEFT),
}


def _pose_matrices(frame_poses: pd.Series, source: Path) -> np.ndarray:
    """Parse a VLN-CE pose column into finite homogeneous 4x4 matrices."""

    matrices = []
    for row_index, value in enumerate(frame_poses):
        # Pandas/pyarrow returns a VLN-CE 4x4 pose either as a normal numeric
        # matrix or as a length-four object array whose entries are row arrays.
        # `np.asarray(..., dtype=float)` rejects the latter as ragged unless
        # we explicitly stack its rows first.
        raw = np.asarray(value)
        if raw.shape == (4,):
            matrix = np.vstack([np.asarray(row, dtype=np.float64) for row in raw])
        else:
            matrix = np.asarray(raw, dtype=np.float64)
        if matrix.shape != (4, 4):
            if matrix.size != 16:
                raise ValueError(
                    f"{source}: pose row {row_index} must contain 16 values, got {matrix.shape}"
                )
            matrix = matrix.reshape(4, 4)
        matrices.append(matrix)
    output = np.stack(matrices)
    if not np.isfinite(output).all():
        raise ValueError(f"{source}: pose stream contains non-finite values")
    if not np.allclose(output[:, 3, :], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-4):
        raise ValueError(f"{source}: pose stream is not homogeneous 4x4 geometry")
    return output


def vln_ce_transition_actions(poses: np.ndarray) -> np.ndarray:
    """Return causal `[forward_m, left_m, delta_yaw_rad]` transitions.

    VLN-CE camera poses use local z as the horizontal forward axis and local y
    as vertical. A relative camera transform therefore maps to the project-wide
    local action convention as `[rel_z, -rel_x, yaw_about_y]`. The last row is
    zero because no following RGB observation exists.
    """

    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError("poses must have shape (T, 4, 4)")
    if len(poses) < 2:
        raise ValueError("an episode needs at least two poses")

    relative = np.linalg.solve(poses[:-1], poses[1:])
    output = np.zeros((len(poses), 3), dtype=np.float32)
    output[:-1, 0] = relative[:, 2, 3]  # camera +z is forward
    output[:-1, 1] = -relative[:, 0, 3]  # camera +x is right
    output[:-1, 2] = wrap_angle(np.arctan2(relative[:, 0, 2], relative[:, 2, 2]))
    return output


def vln_ce_discrete_transition_tokens(frame_actions: pd.Series, source: Path) -> np.ndarray:
    """Align released arrived-at-frame action labels to LeWM transitions."""

    raw = np.asarray(frame_actions)
    if raw.ndim != 1 or len(raw) < 2:
        raise ValueError(f"{source}: action column must be a 1-D stream with at least two rows")
    if not np.issubdtype(raw.dtype, np.integer):
        if not np.all(np.equal(raw, np.round(raw))):
            raise ValueError(f"{source}: expected integer VLN-CE action labels")
        raw = raw.astype(np.int64)
    unknown = set(int(value) for value in np.unique(raw)).difference(VLN_CE_ACTION_TO_TOKEN)
    if unknown:
        raise ValueError(f"{source}: unsupported VLN-CE action labels {sorted(unknown)}")
    if int(raw[0]) != -1:
        raise ValueError(
            f"{source}: expected first arrived-at-frame action to be terminal sentinel -1, got {raw[0]}"
        )

    tokens = np.full((len(raw), 1), int(DiscreteAction.STOP), dtype=np.int64)
    tokens[:-1, 0] = [VLN_CE_ACTION_TO_TOKEN[int(value)] for value in raw[1:]]
    return tokens


def _audit_pose_metadata(poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep ground-plane position/heading for audit only, never model input."""

    position = poses[:, (0, 2), 3].astype(np.float32)
    yaw = np.arctan2(poses[:, 0, 2], poses[:, 2, 2]).astype(np.float32)
    return position, yaw


def _rgb_paths_by_episode(rgb_dir: Path) -> dict[int, list[Path]]:
    if not rgb_dir.is_dir():
        raise FileNotFoundError(f"missing RGB camera folder: {rgb_dir}")
    grouped: dict[int, list[tuple[int, Path]]] = {}
    for path in rgb_dir.glob("*.jpg"):
        match = FRAME_RE.match(path.name)
        if match:
            grouped.setdefault(int(match.group(1)), []).append((int(match.group(2)), path))
    return {episode: [path for _, path in sorted(frames)] for episode, frames in grouped.items()}


def load_vln_ce_scene(scene_dir: Path, source_group: str, camera_view: str) -> list[Episode]:
    """Read every episode in one extracted VLN-CE scene archive."""

    data_dir = scene_dir / "data" / "chunk-000"
    parquet_paths = sorted(data_dir.glob("episode_*.parquet"))
    if not parquet_paths:
        raise FileNotFoundError(f"{scene_dir}: no episode parquet files")
    rgb_by_episode = _rgb_paths_by_episode(
        scene_dir / "videos" / "chunk-000" / f"observation.images.rgb.{camera_view}"
    )
    pose_column = f"pose.{camera_view}"
    episodes: list[Episode] = []
    for parquet_path in parquet_paths:
        match = re.match(r"^episode_(\d+)\.parquet$", parquet_path.name)
        if match is None:
            raise ValueError(f"unexpected parquet name: {parquet_path.name}")
        episode_number = int(match.group(1))
        rgb_paths = rgb_by_episode.get(episode_number, [])
        if not rgb_paths:
            raise ValueError(f"{parquet_path}: no RGB frames for episode {episode_number}")
        dataframe = pd.read_parquet(parquet_path)
        missing = {"action", pose_column}.difference(dataframe.columns)
        if missing:
            raise ValueError(f"{parquet_path}: missing columns {sorted(missing)}")
        poses = _pose_matrices(dataframe[pose_column], parquet_path)
        if len(rgb_paths) != len(poses):
            raise ValueError(
                f"{parquet_path}: RGB frame count {len(rgb_paths)} does not match pose rows {len(poses)}"
            )
        pixels = np.stack([np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8) for path in rgb_paths])
        position, yaw = _audit_pose_metadata(poses)
        episodes.append(
            Episode(
                scene_id=f"{source_group}/{scene_dir.name}",
                source_path=parquet_path,
                pixels=pixels,
                position_world=position,
                yaw_world=yaw,
                continuous_action=vln_ce_transition_actions(poses),
                discrete_action=vln_ce_discrete_transition_tokens(dataframe["action"], parquet_path),
            )
        )
    return episodes


def discover_vln_ce(input_root: Path, source_group: str, camera_view: str) -> list[Episode]:
    """Discover extracted scene folders and require one common RGB resolution."""

    scene_dirs = sorted(
        path for path in input_root.iterdir() if path.is_dir() and (path / "data" / "chunk-000").is_dir()
    )
    if not scene_dirs:
        raise FileNotFoundError(f"no extracted VLN-CE scene folders found under {input_root}")
    episodes = [episode for scene in scene_dirs for episode in load_vln_ce_scene(scene, source_group, camera_view)]
    resolutions = {tuple(episode.pixels.shape[1:]) for episode in episodes}
    if len(resolutions) != 1:
        raise ValueError(
            "all selected episodes must have one RGB resolution; use one fixed "
            f"camera view, found {sorted(resolutions)}"
        )
    return episodes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True, help="directory containing extracted scene folders")
    parser.add_argument("--source-group", default="vln_ce/r2r")
    parser.add_argument("--camera-view", default="125cm_0deg")
    parser.add_argument("--split-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    split = load_split_spec(args.split_json)
    episodes = discover_vln_ce(args.input_root, args.source_group, args.camera_view)
    result = build_datasets_from_episodes(episodes, split, args.output_dir)
    for name, (episode_count, frame_count) in result.items():
        print(f"{name}: {episode_count} episodes, {frame_count} frames")


if __name__ == "__main__":
    main()
