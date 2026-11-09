"""Audit existing MP3D archives and pre-register a scene-disjoint split.

This only reads source archives; action values are pose-derived, not commands.
"""
import io
import json
import random
import tarfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path('/scratch/xf810/data/InternData-N1-v0.1-apartment1/vln_n1/traj_data/matterport3d_d435i')
OUT = Path('/scratch/xf810/lewm_data/navdp_mp3d_v01_audit')
SEED = 3072


def inspect(path):
    # Process one intact trajectory directly from the compressed archive.
    chosen = None
    images = {}
    parquet = None
    with tarfile.open(path, 'r|gz') as tar:
        for member in tar:
            parts = member.name.split('/')
            if len(parts) < 3 or not parts[1].startswith('trajectory_'):
                continue
            if chosen is None:
                chosen = parts[1]
            if parts[1] != chosen:
                if parquet is not None and images:
                    break
                continue
            if not member.isfile():
                continue
            if '/observation.images.rgb/' in member.name and member.name.endswith('.jpg'):
                try:
                    index = int(Path(member.name).stem)
                except ValueError:
                    raise ValueError(f'Unexpected RGB filename: {member.name}')
                images[index] = tar.extractfile(member).read()
            elif member.name.endswith('.parquet'):
                parquet = tar.extractfile(member).read()
    if not images or parquet is None:
        raise ValueError(f'Incomplete first trajectory in {path}')
    table = pq.read_table(io.BytesIO(parquet))
    numbers = sorted(images)
    if numbers != list(range(table.num_rows)):
        raise ValueError(f'{path}/{chosen}: image IDs do not match {table.num_rows} parquet rows')
    if 'index' not in table.column_names or table['index'].to_pylist() != numbers:
        raise ValueError(f'{path}/{chosen}: parquet index does not match RGB image IDs')
    if not {'action', 'observation.camera_extrinsic'}.issubset(table.column_names):
        raise ValueError(f'Missing expected pose columns: {table.column_names}')
    camera = np.asarray(table['action'].to_pylist(), dtype=np.float64)
    extr = np.asarray(table['observation.camera_extrinsic'].to_pylist(), dtype=np.float64)
    if camera.shape != (len(numbers), 4, 4) or extr.shape != camera.shape:
        raise ValueError('Invalid camera or extrinsic matrix dimensions')
    if not np.isfinite(camera).all() or not np.isfinite(extr).all():
        raise ValueError('Nonfinite camera or extrinsic matrices')
    bottom = np.array([0., 0., 0., 1.])
    if not np.allclose(camera[:, 3, :], bottom, atol=1e-4) or not np.allclose(extr[:, 3, :], bottom, atol=1e-4):
        raise ValueError('Non-homogeneous pose matrix')
    # Provisional conventional interpretation, needs visual/semantic validation.
    base = camera @ np.linalg.inv(extr)
    rel = np.linalg.solve(base[:-1], base[1:])
    if not np.allclose(base[:-1] @ rel, base[1:], atol=1e-7):
        raise ValueError('Relative transforms do not reconstruct the trajectory')
    delta = np.column_stack((rel[:, 0, 3], rel[:, 1, 3], np.arctan2(rel[:, 1, 0], rel[:, 0, 0])))
    yaw = np.arctan2(base[:, 1, 0], base[:, 0, 0])
    displacement = np.linalg.norm(delta[:, :2], axis=1)
    image = Image.open(io.BytesIO(images[0])).convert('RGB')
    OUT.mkdir(parents=True, exist_ok=True)
    image.thumbnail((480, 270))
    image.save(OUT / f'{path.name[:-7]}_{chosen}_frame0.jpg')
    return {'archive': path.name, 'trajectory': chosen, 'frames': len(numbers),
            'columns': table.column_names, 'image_size': list(Image.open(io.BytesIO(images[0])).size),
            'median_step_m': float(np.median(displacement)), 'max_step_m': float(np.max(displacement)),
            'heading_range_rad': [float(yaw.min()), float(yaw.max())],
            'sample_actions_base_x_base_y_yaw': delta[:10].tolist(),
            'base_transform_interpretation': 'camera_to_world @ inverse(camera_to_base), provisional'}


def main():
    scenes = sorted(p.name[:-7] for p in ROOT.glob('*.tar.gz'))
    if len(scenes) != 68 or len(set(scenes)) != 68:
        raise ValueError(f'Expected 68 unique scene identifiers, found {len(scenes)}')
    random.Random(SEED).shuffle(scenes)
    split = {'seed': SEED, 'train': scenes[:54], 'val': scenes[54:61], 'test': scenes[61:]}
    OUT.mkdir(parents=True, exist_ok=True)
    splitpath = OUT / 'scene_split_54_7_7.json'
    if splitpath.exists() and json.loads(splitpath.read_text()) != split:
        raise RuntimeError('Existing split differs; refusing to overwrite')
    splitpath.write_text(json.dumps(split, indent=2) + '\n')
    names = ['17DRP5sb8fy.tar.gz', '1LXtFkjw3qL.tar.gz']
    results = [inspect(ROOT / name) for name in names]
    (OUT / 'audit.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
