"""Verify matched raw-time anchors against pixels on preflight datasets."""
from pathlib import Path
import h5py
import numpy as np
from evaluate_stride_aligned import anchors

base = Path('/scratch/xf810/lewm_data/navdp_mp3d_stride_study')
roots = {4: base / 'preflight_f4', 5: Path('/scratch/xf810/lewm_data/navdp_mp3d_v01_waypoint_full'), 8: base / 'preflight_f8'}
maps = {s: anchors(roots[s] / f'nav_waypoint{s}_val.h5', s, 3 + 40 // s) for s in roots}
common = sorted(set(maps[4]).intersection(maps[5], maps[8]))
assert len(common) >= 8, f'only {len(common)} common anchors'
handles = {s: h5py.File(roots[s] / f'nav_waypoint{s}_val.h5', 'r') for s in roots}
try:
    for key in common[::max(len(common)//8, 1)][:8]:
        for index in (1, 2):
            ref = handles[4]['pixels'][maps[4][key][index]]
            for s in (5, 8):
                assert np.array_equal(ref, handles[s]['pixels'][maps[s][key][index]]), (key, index, s)
finally:
    for h in handles.values():
        h.close()
print(f'aligned {len(common)} common anchors; start and +40 RGB checked at eight anchors')
