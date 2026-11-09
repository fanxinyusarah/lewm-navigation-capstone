"""Compare XY vs XY+heading with identical validation windows per stride.

The two models learn different latent spaces. Only within-model matched vs
shuffled and copy-normalized errors are comparable across models. This is
offline validation using pose-derived future actions, not online planning.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from torch.utils.data import DataLoader, Subset
from utils import get_column_normalizer, get_img_preprocessor

BASE = Path('/scratch/xf810/lewm_data/navdp_mp3d_stride_study')


def dataset(path, keys):
    return swm.data.load_dataset(str(path), format='hdf5', num_steps=6, frameskip=1,
                                 keys_to_load=keys, keys_to_cache=['action'], transform=None)


def check_parity(xy, xyt):
    with h5py.File(xy, 'r') as a, h5py.File(xyt, 'r') as b:
        for k in ('ep_len', 'ep_offset', 'source_phase', 'source_trajectory'):
            if not np.array_equal(a[k][:], b[k][:]):
                raise ValueError(f'data mismatch in {k}')
        if a['action'].shape != (b['action'].shape[0], 2):
            raise ValueError('incorrect XY action shape')
        if not np.allclose(a['action'][:], b['action'][:, :2]):
            raise ValueError('XY actions do not match XY components of XYT')
        if a.get('pixels', getlink=True).__class__ != h5py.ExternalLink:
            raise ValueError('XY images must link to original XYT images')


def run(root, stride, model_path, indices):
    train = dataset(root / f'nav_waypoint{stride}_train.h5', ['action'])
    val = dataset(root / f'nav_waypoint{stride}_val.h5', ['pixels', 'action'])
    val.transform = spt.data.transforms.Compose(get_img_preprocessor(source='pixels', target='pixels', img_size=224),
                                                get_column_normalizer(train, 'action', 'action'))
    loader = DataLoader(Subset(val, indices), batch_size=32, num_workers=4, pin_memory=True)
    model = swm.wm.utils.load_pretrained(model_path).cuda().eval()
    sums = {name: torch.zeros(3, dtype=torch.float64) for name in ('matched', 'shuffled', 'copy_last')}
    count = dim = 0
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            batch['action'] = torch.nan_to_num(batch['action'], 0.)
            if len(batch['action']) < 2:
                continue
            with torch.autocast('cuda', dtype=torch.bfloat16):
                enc = model.encode(batch)
                z, actions = enc['emb'], enc['act_emb']
                alt = model.action_encoder(batch['action'].roll(1, 0))
                hist, hist_alt = z[:, :3], z[:, :3]
                for step in range(3):
                    pred = model.predict(hist[:, -3:], actions[:, step:step+3])[:, -1:]
                    shuffled = model.predict(hist_alt[:, -3:], alt[:, step:step+3])[:, -1:]
                    target = z[:, 3+step:4+step].float()
                    for name, value in [('matched', pred), ('shuffled', shuffled), ('copy_last', z[:, 2:3])]:
                        error = (value.float() - target).square()
                        if not torch.isfinite(error).all():
                            raise ValueError('nonfinite prediction error')
                        sums[name][step] += error.sum().item()
                    hist = torch.cat((hist, pred), dim=1)
                    hist_alt = torch.cat((hist_alt, shuffled), dim=1)
            count += len(batch['action']); dim = z.shape[-1]
    if count < 2:
        raise ValueError('insufficient samples')
    mse = {k: (v / (count * dim)).tolist() for k,v in sums.items()}
    ratios = [mse['matched'][i]/mse['copy_last'][i] if mse['copy_last'][i] else None for i in range(3)]
    result = {'model': model_path, 'samples': count, 'mse': mse, 'matched_over_copy': ratios}
    del model
    torch.cuda.empty_cache()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stride', type=int, choices=(4,8), required=True)
    p.add_argument('--xy-model', required=True)
    p.add_argument('--xyt-model', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-samples', type=int, default=3200)
    a = p.parse_args()
    if a.output.exists() or a.max_samples < 2:
        raise ValueError('invalid output or sample count')
    xy, xyt = BASE / f'xy_f{a.stride}', BASE / f'full_f{a.stride}'
    for split in ('train', 'val'):
        check_parity(xy / f'nav_waypoint{a.stride}_{split}.h5', xyt / f'nav_waypoint{a.stride}_{split}.h5')
    d0 = dataset(xy / f'nav_waypoint{a.stride}_val.h5', ['action'])
    d1 = dataset(xyt / f'nav_waypoint{a.stride}_val.h5', ['action'])
    if len(d0) != len(d1) or d0.clip_indices != d1.clip_indices:
        raise ValueError('clip indices are not identical')
    selected = torch.randperm(len(d0), generator=torch.Generator().manual_seed(42))[:min(len(d0), a.max_samples)].tolist()
    result = {'stride': a.stride, 'seed': 42, 'raw_frame_horizons': [a.stride * i for i in (1,2,3)],
              'available_windows': len(d0), 'selected': len(selected),
              'note': 'identical validation clips; future actions are pose-derived proxies; raw cross-model MSE is not comparable',
              'xy': run(xy, a.stride, a.xy_model, selected), 'xyt': run(xyt, a.stride, a.xyt_model, selected)}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
