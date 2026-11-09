"""Build six action encodings using shared MP3D frames and scene split.

The 24-D concat representation requires original per-frame pose sequences;
stride-8 displacements alone cannot reconstruct it. Read raw archives and
align using scene, source trajectory, and phase, checking every episode.
"""
import argparse
import io
import json
import tarfile
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq

from teammate_action_reps import canonical, encode, fit_edges

BASE = Path('/scratch/xf810/lewm_data/navdp_mp3d_stride_study')
SOURCE = Path('/scratch/xf810/lewm_data/navdp_mp3d_v01full_d435i/vln_n1/traj_data/matterport3d_d435i')
OUTPUT = BASE / 'own_b1_aligned_f8'
REPS = ('xy', 'xyt', 'xysc', 'disc', 'dbin', 'concat')


def text(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def parquet_trajectories(path):
    with tarfile.open(path, 'r|gz') as tar:
        for entry in tar:
            parts = entry.name.split('/')
            if entry.isfile() and len(parts) >= 3 and parts[1].startswith('trajectory_') and entry.name.endswith('.parquet'):
                yield parts[1], tar.extractfile(entry).read()


def per_frame(data):
    t = pq.read_table(io.BytesIO(data), columns=['action', 'observation.camera_extrinsic'])
    cam = np.asarray(t['action'].to_pylist(), dtype=np.float64)
    ext = np.asarray(t['observation.camera_extrinsic'].to_pylist(), dtype=np.float64)
    if cam.ndim != 3 or cam.shape[1:] != (4, 4) or ext.shape != cam.shape:
        raise ValueError('invalid raw pose matrix shape')
    base = cam @ np.linalg.inv(ext)
    rel = np.linalg.solve(base[:-1], base[1:])
    own = np.column_stack((rel[:, 0, 3], rel[:, 1, 3], np.arctan2(rel[:, 1, 0], rel[:, 0, 0])))
    return canonical(own.astype('f4'))


def concat_actions(src):
    offsets, lengths = src['ep_offset'][:], src['ep_len'][:]
    phases = src['source_phase'][:]
    names = [text(v) for v in src['source_trajectory'][:]]
    scenes = [text(src['scene_id'][int(o)]) for o in offsets]
    mapping = {}
    for offset, length, phase, name, scene in zip(offsets, lengths, phases, names, scenes):
        mapping.setdefault(scene, {}).setdefault(name, []).append((int(offset), int(length), int(phase)))
    out = np.zeros((len(src['action']), 24), dtype='f4')
    processed = set()
    for scene, expected in sorted(mapping.items()):
        seen_in_scene = set()
        for name, parquet in parquet_trajectories(SOURCE / f'{scene}.tar.gz'):
            if name not in expected:
                continue
            if name in seen_in_scene:
                raise ValueError(f'duplicate raw parquet: {scene}/{name}')
            frame_action = per_frame(parquet)
            for offset, length, phase in expected[name]:
                # The last stored observation has no successor and is zero padded.
                for j in range(length - 1):
                    start = phase + j * 8
                    chunk = frame_action[start:start + 8]
                    if chunk.shape != (8, 3):
                        raise ValueError(f'bad concat alignment {scene}/{name}/{phase}/{j}')
                    out[offset + j] = chunk.reshape(-1)
            processed.add((scene, name))
            seen_in_scene.add(name)
            if len(seen_in_scene) == len(expected):
                break
        print('concat scene', scene, 'processed', len(processed), flush=True)
    expected_keys = {(scene, name) for scene, trajectories in mapping.items() for name in trajectories}
    if processed != expected_keys:
        raise ValueError(f'missing or extra trajectory mappings: {len(expected_keys - processed)} missing')
    return out


def preflight():
    for split in ('train', 'val'):
        with h5py.File(BASE / f'full_f8/nav_waypoint8_{split}.h5', 'r') as src:
            off, length = int(src['ep_offset'][0]), int(src['ep_len'][0])
            name, scene = text(src['source_trajectory'][0]), text(src['scene_id'][off])
            dummy = {'action': src['action'][off:off+length], 'ep_offset': np.array([0]),
                     'ep_len': np.array([length]), 'source_phase': np.array([src['source_phase'][0]]),
                     'source_trajectory': np.array([name]), 'scene_id': np.array([scene] * length)}
            out = concat_actions(dummy)
            if out.shape != (length, 24) or not np.isfinite(out).all() or not np.allclose(out[-1], 0):
                raise ValueError('preflight concat shape or terminal invalid')
            print('preflight', split, scene, name, 'rows', length, 'passed', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if args.preflight:
        preflight()
        return
    if OUTPUT.exists():
        raise FileExistsError(f'refusing to overwrite {OUTPUT}')
    OUTPUT.mkdir(parents=True)
    train_path = (BASE / 'full_f8/nav_waypoint8_train.h5').resolve()
    with h5py.File(train_path, 'r') as h:
        train = canonical(h['action'][:])
        valid = np.ones(len(train), dtype=bool)
        valid[h['ep_offset'][:] + h['ep_len'][:] - 1] = False
        edges = fit_edges(train, valid)
    manifest = {'source': str(BASE / 'full_f8'), 'stride': 8,
                'frame': '[forward,left,CCW yaw] from project base axes; sampled cross-check only',
                'terminal': 'zero padded and excluded from bin fitting',
                'bin_counts': [3, 5, 7], 'bin_edges_train_only': [e.tolist() for e in edges], 'splits': {}}
    for split in ('train', 'val'):
        source = (BASE / f'full_f8/nav_waypoint8_{split}.h5').resolve()
        with h5py.File(source, 'r') as src:
            xyt = canonical(src['action'][:])
            terminal = src['ep_offset'][:] + src['ep_len'][:] - 1
            concat = concat_actions(src)
            for rep in REPS:
                directory = OUTPUT / rep
                directory.mkdir(exist_ok=True)
                path = directory / f'nav_waypoint8_{split}.h5'
                action = concat if rep == 'concat' else encode(xyt, rep, edges=edges)
                action[terminal] = 0.
                if not np.isfinite(action).all():
                    raise ValueError(f'{split}/{rep}: nonfinite action')
                with h5py.File(path, 'x', libver='latest') as dst:
                    for key in src.keys():
                        if key != 'action':
                            dst[key] = h5py.ExternalLink(str(source), '/' + key)
                    dst.create_dataset('action', data=action, dtype='f4')
                    for key, val in src.attrs.items():
                        dst.attrs[key] = val
                    dst.attrs['representation'] = rep
                    dst.attrs['reference_hdf5'] = str(source)
                    dst.attrs['terminal_action'] = 'zero padded'
                print(split, rep, action.shape, flush=True)
            manifest['splits'][split] = {'rows': len(xyt), 'episodes': len(terminal)}
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('completed', OUTPUT, flush=True)


if __name__ == '__main__':
    main()
