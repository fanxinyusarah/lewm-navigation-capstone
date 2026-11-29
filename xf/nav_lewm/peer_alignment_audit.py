"""Read-only audit of peer validation scenes in our stride-8 training HDF5."""
import json
from pathlib import Path

import h5py
import numpy as np


def main():
    peer = Path('/scratch/yf2685/share_xf810')
    path = Path('/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1_aligned_f8/xyt/nav_waypoint8_train.h5')
    val = set(json.loads((peer / 'splits.json').read_text())['val'])
    stats = json.loads((peer / 'action_norm.json').read_text())['xyt_fs8']
    with h5py.File(path, 'r') as h:
        offsets, lengths = h['ep_offset'][:], h['ep_len'][:]
        scene = h['scene_id']
        def text(v): return v.decode() if isinstance(v, bytes) else str(v)
        selected = [(int(o), int(n), text(scene[int(o)])) for o, n in zip(offsets, lengths)
                    if text(scene[int(o)]) in val and n >= 11]
        counts = {s: sum(x[2] == s for x in selected) for s in sorted(val)}
        print(json.dumps({'hdf5': str(path), 'purpose': 'peer-model validation; seen by own model',
                          'episodes_with_11_frames': counts,
                          'peer_normalization': {'mean': stats['mean'], 'std': stats['std']},
                          'note': 'format, action geometry and image preprocessing still require validation'}), flush=True)


if __name__ == '__main__':
    main()
