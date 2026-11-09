"""Compare own actions with teammate's published camera-pose convention.

Comparison covers selected training trajectories only and does not establish
the physical simulator controller mapping or complete data-version equality.
"""
import io
import json
import tarfile
from pathlib import Path
import h5py
import numpy as np
import pyarrow.parquet as pq

BASE = Path('/scratch/xf810/lewm_data/navdp_mp3d_stride_study')
RAW = Path('/scratch/xf810/lewm_data/navdp_mp3d_v01full_d435i/vln_n1/traj_data/matterport3d_d435i')
OUT = Path('/scratch/xf810/lewm_runs/diagnostics/teammate_coordinate_check.json')
SPLIT = Path('/scratch/xf810/lewm_data/navdp_mp3d_v01_audit/scene_split_54_7_7.json')


def parquet_for(scene, trajectory):
    with tarfile.open(RAW / f'{scene}.tar.gz', 'r|gz') as tar:
        for member in tar:
            pieces = member.name.split('/')
            if len(pieces) > 2 and pieces[1] == trajectory and member.name.endswith('.parquet'):
                return pq.read_table(io.BytesIO(tar.extractfile(member).read()))
    raise FileNotFoundError(f'{scene}/{trajectory}')


def teammate_action(table, stride):
    cam = np.asarray(table['action'].to_pylist(), dtype=np.float64)
    ext = np.asarray(table['observation.camera_extrinsic'].to_pylist(), dtype=np.float64)
    rotation = cam[:, :3, :3] @ np.linalg.inv(ext[0, :3, :3])
    xyz = cam[:, :3, 3]
    local = np.einsum('nji,nj->ni', rotation[:-stride], xyz[stride:] - xyz[:-stride])
    heading = np.arctan2(rotation[:, 1, 1], rotation[:, 0, 1])
    dtheta = (heading[stride:] - heading[:-stride] + np.pi) % (2 * np.pi) - np.pi
    return np.column_stack((local[:, 1], -local[:, 0], dtheta))


def main():
    if OUT.exists(): raise FileExistsError(OUT)
    scenes = json.loads(SPLIT.read_text())['train'][:8]
    result = {'teammate_source': 'https://github.com/yf2685-beep/le-wm/blob/nav/nav/navdp_geometry.py',
              'note': 'Sampled trajectories only; data and split not proven identical; not a physical controller validation.', 'strides': {}}
    for stride in (4, 8):
        records = []
        with h5py.File(BASE / f'full_f{stride}' / f'nav_waypoint{stride}_train.h5', 'r') as h:
            offsets, lengths, phases, names = (h[k][:] for k in ('ep_offset','ep_len','source_phase','source_trajectory'))
            selected = {}
            for off, length, phase, name in zip(offsets, lengths, phases, names):
                if phase != 0: continue
                scene = h['scene_id'][off]
                scene = scene.decode() if isinstance(scene, bytes) else str(scene)
                if scene not in scenes or scene in selected: continue
                name = name.decode() if isinstance(name, bytes) else str(name)
                selected[scene] = (int(off), int(length), name)
                if len(selected) == len(scenes): break
            if set(selected) != set(scenes): raise ValueError('not all selected scenes found')
            for scene in scenes:
                offset, length, name = selected[scene]
                table = parquet_for(scene, name)
                theirs = teammate_action(table, stride)
                indices = np.arange(0, len(table), stride)[:length-1]
                ours = h['action'][offset:offset+length-1].astype(np.float64)
                mapped = np.column_stack((ours[:, 1], -ours[:, 0], ours[:, 2]))
                if len(indices) != len(mapped) or (len(indices) and indices[-1] >= len(theirs)):
                    raise ValueError('invalid frame alignment')
                diff = np.abs(mapped - theirs[indices])
                records.append({'scene': scene, 'trajectory': name, 'transitions': len(mapped),
                                'max_abs_error_by_dim': diff.max(axis=0).tolist(),
                                'mean_abs_error_by_dim': diff.mean(axis=0).tolist()})
        result['strides'][str(stride)] = records
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__': main()
