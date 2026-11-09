"""Build a small, diagnostic-only continuous MP3D dataset from two scenes.

The frozen full-data split is separate. Pose-derived waypoints are not velocity
commands. Camera/extrinsic interpretation remains provisional until audited.
"""
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import h5py
import pyarrow.parquet as pq
from PIL import Image

from nav_lewm.build_hdf5 import Episode, _write_dataset

SRC = Path('/scratch/xf810/data/InternData-N1-v0.1-apartment1/vln_n1/traj_data/matterport3d_d435i')
OUT = Path('/scratch/xf810/lewm_data/navdp_mp3d_v01_smoke')


def make_episode(scene, name, images, parquet):
    table = pq.read_table(io.BytesIO(parquet))
    frames = sorted(images)
    if frames != list(range(table.num_rows)) or len(frames) < 20:
        raise ValueError(f'{scene}/{name}: mismatched or insufficient frames')
    if 'index' not in table.column_names or table['index'].to_pylist() != frames:
        raise ValueError(f'{scene}/{name}: parquet index and RGB frame numbers differ')
    cam = np.asarray(table['action'].to_pylist(), dtype=np.float64)
    extr = np.asarray(table['observation.camera_extrinsic'].to_pylist(), dtype=np.float64)
    if cam.shape != (len(frames), 4, 4) or extr.shape != cam.shape:
        raise ValueError('Unexpected pose shape')
    if not np.isfinite(cam).all() or not np.isfinite(extr).all():
        raise ValueError('Pose contains nonfinite values')
    base = cam @ np.linalg.inv(extr)
    rel = np.linalg.solve(base[:-1], base[1:])
    action = np.zeros((len(frames), 3), dtype=np.float32)
    action[:-1] = np.column_stack((rel[:, 0, 3], rel[:, 1, 3], np.arctan2(rel[:, 1, 0], rel[:, 0, 0])))
    pos = base[:, :2, 3].astype(np.float32)
    yaw = np.arctan2(base[:, 1, 0], base[:, 0, 0]).astype(np.float32)
    pixels = np.stack([np.asarray(Image.open(io.BytesIO(images[i])).convert('RGB').resize((224, 224)), dtype=np.uint8) for i in frames])
    return Episode(scene, Path(f'{scene}/{name}'), pixels, pos, yaw, continuous_action=action)


def read_first(scene, maximum=2):
    episodes = []
    current = None
    images = {}
    parquet = None

    def finish():
        if current is not None:
            if parquet is None or not images:
                raise ValueError(f'{scene}/{current}: missing images or parquet')
            episodes.append(make_episode(scene, current, images, parquet))

    with tarfile.open(SRC / f'{scene}.tar.gz', 'r|gz') as tar:
        for member in tar:
            parts = member.name.split('/')
            if len(parts) < 3 or not parts[1].startswith('trajectory_'):
                continue
            name = parts[1]
            if name != current:
                finish()
                if len(episodes) == maximum:
                    break
                current, images, parquet = name, {}, None
            if not member.isfile():
                continue
            if '/observation.images.rgb/' in member.name and member.name.endswith('.jpg'):
                index = int(Path(member.name).stem)
                if index in images:
                    raise ValueError(f'Duplicate image index {index}')
                images[index] = tar.extractfile(member).read()
            elif member.name.endswith('.parquet'):
                if parquet is not None:
                    raise ValueError('More than one parquet in trajectory')
                parquet = tar.extractfile(member).read()
        else:
            finish()
    if len(episodes) != maximum:
        raise ValueError(f'{scene}: expected {maximum} trajectories, got {len(episodes)}')
    return episodes


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f'Refusing to overwrite {OUT}')
    OUT.mkdir(parents=True, exist_ok=True)
    result = {}
    for split, scene in [('train', '17DRP5sb8fy'), ('val', '1LXtFkjw3qL')]:
        episodes = read_first(scene)
        path = OUT / f'nav_continuous_{split}.h5'
        count, frames = _write_dataset(path, episodes, representation='continuous', translation_threshold_m=0.05, turn_threshold_rad=0.08726646)
        with h5py.File(path, 'a') as handle:
            handle.attrs['coordinate_convention'] = '[base_x_m, base_y_m, delta_yaw_rad]; axis semantics provisional'
        result[split] = {'scene': scene, 'episodes': count, 'frames': frames, 'file': str(path)}
    (OUT / 'SMOKE_ONLY.json').write_text(json.dumps({'description': 'Diagnostic only; does not use frozen 54/7/7 split; pose-derived actions.', 'splits': result}, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
