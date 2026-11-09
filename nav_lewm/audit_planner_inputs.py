"""Compare candidate physical increments with training action statistics."""
import json
import math
import os
from pathlib import Path
import h5py
import numpy as np

source = Path('/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1_aligned_f8/xyt/nav_waypoint8_train.h5')
output = Path(os.environ['INPUT_AUDIT_OUTPUT'])
if output.exists():
    raise FileExistsError(output)
with h5py.File(source, 'r') as h:
    actions = h['action'][:].astype(np.float64)
    valid = np.ones(len(actions), dtype=bool)
    valid[h['ep_offset'][:] + h['ep_len'][:] - 1] = False
    actions = actions[valid]
if not np.isfinite(actions).all():
    raise ValueError('nonfinite training actions')
mu, sd = actions.mean(0), actions.std(0)
distance = np.linalg.norm(actions[:, :2], axis=1)
angles = np.abs(actions[:, 2])
candidates = []
for d in (.15, .25):
    for degrees in (-10., 0., 10.):
        a = math.radians(degrees)
        x = np.array([d*math.cos(a), d*math.sin(a), a])
        candidates.append({'distance': d, 'turn_degrees': degrees,
                           'components': x.tolist(), 'zscore': ((x-mu)/sd).tolist(),
                           'fraction_training_with_at_least_yaw_magnitude': float(np.mean(angles >= abs(a))),
                           'fraction_training_farther': float(np.mean(distance >= d))})
result = {'data':str(source), 'samples':len(actions), 'mean':mu.tolist(), 'std':sd.tolist(),
          'distance_quantiles_m':np.quantile(distance,[.05,.5,.95,.99]).tolist(),
          'absolute_yaw_quantiles_deg':np.degrees(np.quantile(angles,[.05,.5,.95,.99])).tolist(),
          'candidates':candidates,
          'note':'Distribution check only; does not establish camera convention, simulator timing, or causality.'}
output.parent.mkdir(parents=True,exist_ok=True)
output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2),flush=True)
