"""Stream MP3D scenes into scene-disjoint waypoint HDF5 files.

Images are letterboxed; actions are relative base-frame (x,y,yaw), derived
from observed poses. The base-frame physical axis names remain unverified.
This does not imply availability of commanded velocities or timestamps.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import tarfile
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps

SOURCE = Path('/scratch/xf810/lewm_data/navdp_mp3d_v01full_d435i/vln_n1/traj_data/matterport3d_d435i')
SPLIT = Path('/scratch/xf810/lewm_data/navdp_mp3d_v01_audit/scene_split_54_7_7.json')


def waypoint(base, stride=5):
    """For t -> t+stride compute the transform in the base frame at t."""
    base = np.asarray(base, dtype=np.float64)
    if base.ndim != 3 or base.shape[1:] != (4, 4) or not np.isfinite(base).all():
        raise ValueError('invalid pose matrices')
    if not np.allclose(base[:, 3, :], [0, 0, 0, 1], atol=1e-4):
        raise ValueError('invalid homogeneous pose matrices')
    rel = np.linalg.solve(base[:-stride], base[stride:])
    if not np.allclose(base[:-stride] @ rel, base[stride:], atol=1e-6):
        raise ValueError('relative transforms cannot reconstruct poses')
    a = np.zeros((len(base), 3), dtype=np.float32)
    a[:-stride] = np.column_stack((rel[:, 0, 3], rel[:, 1, 3], np.arctan2(rel[:, 1, 0], rel[:, 0, 0])))
    return a


def stream_episodes(path):
    """Yield one archive trajectory at a time without extracting to disk."""
    current, images, parquet = None, {}, None
    finished = set()
    with tarfile.open(path, 'r|gz') as tar:
        for m in tar:
            parts = m.name.split('/')
            if len(parts) < 3 or not parts[1].startswith('trajectory_'):
                continue
            name = parts[1]
            if name != current:
                if current is not None:
                    finished.add(current)
                    yield current, images, parquet
                if name in finished:
                    raise ValueError(f'noncontiguous trajectory {name} in {path}')
                current, images, parquet = name, {}, None
            if not m.isfile():
                continue
            if '/observation.images.rgb/' in m.name and m.name.endswith('.jpg'):
                idx = int(Path(m.name).stem)
                if idx in images:
                    raise ValueError(f'duplicate image {idx} in {path}/{name}')
                images[idx] = tar.extractfile(m).read()
            elif m.name.endswith('.parquet'):
                if parquet is not None:
                    raise ValueError(f'multiple parquets in {path}/{name}')
                parquet = tar.extractfile(m).read()
    if current is not None:
        yield current, images, parquet


def create(path, stride):
    h = h5py.File(path, 'x', libver='latest')
    h.create_dataset('pixels', shape=(0, 224, 224, 3), maxshape=(None, 224, 224, 3), dtype='u1', chunks=(1, 224, 224, 3), compression='lzf')
    h.create_dataset('action', shape=(0, 3), maxshape=(None, 3), dtype='f4', chunks=(1024, 3))
    h.create_dataset('position_world', shape=(0, 2), maxshape=(None, 2), dtype='f4', chunks=(1024, 2))
    h.create_dataset('yaw_world', shape=(0, 1), maxshape=(None, 1), dtype='f4', chunks=(1024, 1))
    h.create_dataset('scene_id', shape=(0,), maxshape=(None,), dtype=h5py.string_dtype('utf-8'), chunks=(1024,))
    for name, dtype in [('ep_len', 'i4'), ('ep_offset', 'i8'), ('source_phase', 'i4')]:
        h.create_dataset(name, shape=(0,), maxshape=(None,), dtype=dtype, chunks=(1024,))
    h.create_dataset('source_trajectory', shape=(0,), maxshape=(None,), dtype=h5py.string_dtype('utf-8'), chunks=(1024,))
    h.attrs['schema_version'] = 'nav-lewm-v1'
    h.attrs['action_representation'] = 'continuous'
    h.attrs['coordinate_convention'] = 'provisional local base x,y,yaw; relative observed pose, not control'
    h.attrs['source_frame_stride'] = stride
    h.attrs['terminal_action'] = 'zero; no next observation'
    h.attrs['image_preprocess'] = 'RGB letterbox 224x224 with black padding'
    return h


def append(h, scene, name, images, parquet, stride):
    if not images or parquet is None:
        raise ValueError(f'{scene}/{name}: missing images or parquet')
    table = pq.read_table(io.BytesIO(parquet))
    frameids = sorted(images)
    if frameids != list(range(table.num_rows)) or table['index'].to_pylist() != frameids:
        raise ValueError(f'{scene}/{name}: image and parquet indices differ')
    if table.num_rows < 4 * stride:
        return 0, 0
    cam = np.asarray(table['action'].to_pylist(), dtype=np.float64)
    ext = np.asarray(table['observation.camera_extrinsic'].to_pylist(), dtype=np.float64)
    if cam.shape != (len(frameids), 4, 4) or ext.shape != cam.shape:
        raise ValueError(f'{scene}/{name}: invalid pose shapes')
    base = cam @ np.linalg.inv(ext)
    actions = waypoint(base, stride)
    pos = base[:, :2, 3].astype(np.float32)
    yaw = np.arctan2(base[:, 1, 0], base[:, 0, 0]).astype(np.float32)
    count, total = 0, 0
    for phase in range(stride):
        idx = np.arange(phase, len(frameids), stride)
        if len(idx) < 4:
            continue
        # Decode only when this phase is written, bounded by one episode.
        pixels = np.stack([np.asarray(ImageOps.pad(Image.open(io.BytesIO(images[int(i)])).convert('RGB'), (224, 224), color='black'), dtype=np.uint8) for i in idx])
        acts = actions[idx].copy()
        acts[-1] = 0
        offset = len(h['action']); length = len(idx)
        values = {'pixels': pixels, 'action': acts, 'position_world': pos[idx], 'yaw_world': yaw[idx, None], 'scene_id': [scene] * length}
        for key, value in values.items():
            ds = h[key]; ds.resize(offset + length, axis=0); ds[offset:] = value
        episode = len(h['ep_len'])
        for key, value in {'ep_len': length, 'ep_offset': offset, 'source_phase': phase, 'source_trajectory': name}.items():
            ds = h[key]; ds.resize(episode + 1, axis=0); ds[episode] = value
        count += 1; total += length
    return count, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--limit-scenes', type=int, default=0)
    ap.add_argument('--stride', type=int, default=5)
    args = ap.parse_args()
    if args.stride < 1 or args.limit_scenes < 0:
        ap.error('stride must be positive and limit-scenes nonnegative')
    if args.output.exists():
        raise FileExistsError(f'refusing to overwrite {args.output}')
    split = json.loads(SPLIT.read_text())
    groups = [set(split[k]) for k in ('train', 'val', 'test')]
    if len(groups[0]) != 54 or len(groups[1]) != 7 or len(groups[2]) != 7 or sum(map(len, groups)) != len(set.union(*groups)):
        raise ValueError('invalid or overlapping frozen scene split')
    args.output.mkdir(parents=True)
    summary = {'revision': 'c331fef87e8a4d1a0dfd6dddd83f0417610f0768', 'source_frame_stride': args.stride, 'limit_scenes': args.limit_scenes, 'split': {}}
    for group in ('train', 'val'):
        scenes = split[group][:args.limit_scenes] if args.limit_scenes else split[group]
        tmp = args.output / f'nav_waypoint{args.stride}_{group}.partial.h5'
        final = args.output / f'nav_waypoint{args.stride}_{group}.h5'
        traj = phases = rows = short = 0
        with create(tmp, args.stride) as h:
            for scene in scenes:
                path = SOURCE / f'{scene}.tar.gz'
                for name, images, parquet in stream_episodes(path):
                    n, r = append(h, scene, name, images, parquet, args.stride)
                    traj += 1; phases += n; rows += r; short += int(n == 0)
                h.flush()
                print(f'{group} {scene}: source trajectories={traj}, phases={phases}, rows={rows}, skipped_short={short}', flush=True)
            if not rows:
                raise ValueError(f'no usable {group} rows')
        os.replace(tmp, final)
        summary['split'][group] = {'scenes': scenes, 'trajectories': traj, 'phases': phases, 'rows': rows, 'short_trajectories': short}
    (args.output / 'manifest.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('conversion complete', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
