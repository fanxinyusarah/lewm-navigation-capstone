"""Build an XY-only stride-8 ablation sharing the frozen RGB and split."""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np

BASE = Path('/scratch/xf810/lewm_data/navdp_mp3d_stride_study')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stride', type=int, choices=(4, 8), required=True)
    args = parser.parse_args()
    source, out = BASE / f'full_f{args.stride}', BASE / f'xy_f{args.stride}'
    if out.exists():
        raise FileExistsError(f'refusing to overwrite {out}')
    out.mkdir(parents=True)
    summary = {'source': str(source), 'action': 'local base x,y pose-derived, heading removed',
               'dependencies': 'RGB and metadata are external links to source HDF5', 'splits': {}}
    for split in ('train', 'val'):
        src = (source / f'nav_waypoint{args.stride}_{split}.h5').resolve()
        tmp = out / f'nav_waypoint{args.stride}_{split}.partial.h5'
        final = out / f'nav_waypoint{args.stride}_{split}.h5'
        with h5py.File(src, 'r') as h, h5py.File(tmp, 'x', libver='latest') as dst:
            if int(h.attrs['source_frame_stride']) != args.stride or h['action'].shape[1:] != (3,):
                raise ValueError('source is not the expected 3D stride data')
            acts = h['action'][:, :2]
            if not np.isfinite(acts).all():
                raise ValueError('nonfinite actions')
            for k in h.keys():
                if k != 'action':
                    dst[k] = h5py.ExternalLink(str(src), '/' + k)
            dst.create_dataset('action', data=acts, dtype='f4')
            for k,v in h.attrs.items():
                dst.attrs[k] = v
            dst.attrs['coordinate_convention'] = 'provisional local base x,y; heading excluded'
            dst.attrs['reference_hdf5'] = str(src)
            summary['splits'][split] = {'rows': len(acts), 'episodes': len(h['ep_len']), 'action_dim': 2}
        tmp.rename(final)
    (out / 'manifest.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
