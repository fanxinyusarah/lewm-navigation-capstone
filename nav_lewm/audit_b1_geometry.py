"""Audit stride-8 actions against composition of original per-frame actions."""
import json
import os
from pathlib import Path

import h5py
import numpy as np

ROOT = Path('/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1_aligned_f8')
out = Path(os.environ['AUDIT_OUTPUT'])
if out.exists():
    raise FileExistsError(out)
report = {}
scene_sets = {}
for split in ('train', 'val'):
    with h5py.File(ROOT / 'xyt' / f'nav_waypoint8_{split}.h5', 'r') as h, \
         h5py.File(ROOT / 'concat' / f'nav_waypoint8_{split}.h5', 'r') as c:
        offsets, lengths = h['ep_offset'][:], h['ep_len'][:]
        valid = np.ones(len(h['action']), dtype=bool)
        valid[offsets + lengths - 1] = False
        candidates = np.flatnonzero(valid)
        ids = np.sort(np.random.default_rng(42).choice(candidates, min(20000, len(candidates)), replace=False))
        target = h['action'][ids].astype(np.float64)
        chunks = c['action'][ids].reshape(-1, 8, 3).astype(np.float64)
        xy = np.zeros((len(ids), 2)); yaw = np.zeros(len(ids))
        for k in range(8):
            dx, dy = chunks[:, k, 0], chunks[:, k, 1]
            xy[:, 0] += np.cos(yaw)*dx - np.sin(yaw)*dy
            xy[:, 1] += np.sin(yaw)*dx + np.cos(yaw)*dy
            yaw += chunks[:, k, 2]
        diff = xy - target[:, :2]
        angle = np.arctan2(np.sin(yaw-target[:, 2]), np.cos(yaw-target[:, 2]))
        err = np.linalg.norm(diff, axis=1)
        scene_sets[split] = {s.decode() if isinstance(s, bytes) else str(s) for s in h['scene_id'][offsets]}
        report[split] = {'sample_count': len(ids), 'scene_count': len(scene_sets[split]),
            'xy_error_m_p50': float(np.quantile(err, .5)), 'xy_error_m_p99': float(np.quantile(err, .99)),
            'xy_error_m_max': float(err.max()), 'yaw_error_rad_max': float(np.abs(angle).max()),
            'nonfinite': int((~np.isfinite(chunks)).sum() + (~np.isfinite(target)).sum())}
report['shared_train_validation_scenes'] = sorted(scene_sets['train'] & scene_sets['val'])
report['note'] = 'Checks internal action geometry and scene disjointness only; does not verify camera timing or causal action use.'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2), flush=True)
if report['shared_train_validation_scenes'] or any(report[s]['nonfinite'] or report[s]['xy_error_m_p99'] > 1e-3 or report[s]['yaw_error_rad_max'] > 1e-3 for s in ('train','val')):
    raise SystemExit('geometry audit failed; inspect report')
