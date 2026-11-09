"""Read-only action distribution audit; preserve held-out test scenes."""
import json
from pathlib import Path
import h5py
import numpy as np

ROOT = Path('/scratch/xf810/lewm_data/navdp_mp3d_v01_waypoint_full')
OUT = Path('/scratch/xf810/lewm_runs/diagnostics/mp3d_waypoint_action_distribution.json')


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    result = {'action': 'pose-derived local base x/y displacement in m and yaw in radians', 'splits': {}}
    for split in ('train', 'val'):
        with h5py.File(ROOT / f'nav_waypoint5_{split}.h5', 'r') as h:
            act = h['action'][:].astype(np.float64)
            offsets, lengths = h['ep_offset'][:], h['ep_len'][:]
            keep = np.ones(len(act), dtype=bool)
            keep[offsets + lengths - 1] = False
            act = act[keep]
            if not np.isfinite(act).all() or not len(act):
                raise ValueError('empty or nonfinite actions')
            displacement = np.linalg.norm(act[:, :2], axis=1)
            result['splits'][split] = {'nonterminal_steps': len(act),
                                       'axis_mean': np.mean(act, axis=0).tolist(),
                                       'axis_std': np.std(act, axis=0).tolist(),
                                       'axis_p05': np.percentile(act, 5, axis=0).tolist(),
                                       'axis_p50': np.percentile(act, 50, axis=0).tolist(),
                                       'axis_p95': np.percentile(act, 95, axis=0).tolist(),
                                       'displacement_m_p05_p50_p95': np.percentile(displacement, [5, 50, 95]).tolist(),
                                       'abs_yaw_deg_p05_p50_p95': np.percentile(np.abs(act[:, 2]) * 180 / np.pi, [5, 50, 95]).tolist()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
