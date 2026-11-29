"""Action-conditioned latent prediction metrics for one B1 representation."""
import argparse
import json
from pathlib import Path

import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from torch.utils.data import DataLoader, Subset
from utils import get_column_normalizer, get_img_preprocessor

ROOT = Path('/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1_aligned_f8')


def load(path, keys):
    return swm.data.load_dataset(str(path), format='hdf5', num_steps=11, frameskip=1,
        keys_to_load=keys, keys_to_cache=['action'], transform=None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rep', choices=('xy','xyt','xysc','disc','dbin','concat'), required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-samples', type=int, default=3200)
    args = p.parse_args()
    if args.output.exists() or args.max_samples < 32:
        raise ValueError('existing output or too few samples')
    root = ROOT / args.rep
    train = load(root / 'nav_waypoint8_train.h5', ['action'])
    val = load(root / 'nav_waypoint8_val.h5', ['pixels', 'action'])
    transforms = [get_img_preprocessor(source='pixels', target='pixels', img_size=224)]
    if args.rep not in ('disc', 'dbin'):
        transforms.append(get_column_normalizer(train, 'action', 'action'))
    val.transform = spt.data.transforms.Compose(*transforms)
    selected = torch.randperm(len(val), generator=torch.Generator().manual_seed(42))[:args.max_samples].tolist()
    loader = DataLoader(Subset(val, selected), batch_size=32, num_workers=4, pin_memory=True, drop_last=True)
    model = swm.wm.utils.load_pretrained(args.model).cuda().eval()
    names = ('matched_mse', 'shuffled_mse', 'copy_mse', 'matched_l1')
    totals = {k: torch.zeros(8, dtype=torch.float64) for k in names}
    z_sum = z_sq_sum = None
    n = dim = distinct = 0
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            batch['action'] = torch.nan_to_num(batch['action'], 0.)
            alt = batch['action'].clone()
            alt[:, 2:] = batch['action'].roll(1, 0)[:, 2:]
            distinct += (alt[:, 2:10] - batch['action'][:, 2:10]).abs().flatten(1).amax(1).gt(1e-6).sum().item()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                enc = model.encode(batch)
                z, actions = enc['emb'], enc['act_emb']
                shuffled_actions = model.action_encoder(alt)
                ha, hb = z[:, :3], z[:, :3]
                for step in range(8):
                    pa = model.predict(ha[:, -3:], actions[:, step:step+3])[:, -1:]
                    pb = model.predict(hb[:, -3:], shuffled_actions[:, step:step+3])[:, -1:]
                    target = z[:, 3+step:4+step].float()
                    if z_sum is None:
                        z_sum = torch.zeros((8, target.shape[-1]), dtype=torch.float64)
                        z_sq_sum = torch.zeros_like(z_sum)
                    t = target.detach().double().cpu().reshape(target.shape[0], -1)
                    z_sum[step] += t.sum(0)
                    z_sq_sum[step] += t.square().sum(0)
                    da, db, dc = pa.float()-target, pb.float()-target, z[:, 2:3].float()-target
                    for key, val in (('matched_mse', da.square()), ('shuffled_mse', db.square()),
                                     ('copy_mse', dc.square()), ('matched_l1', da.abs())):
                        if not torch.isfinite(val).all():
                            raise ValueError('nonfinite result')
                        totals[key][step] += val.sum().item()
                    ha, hb = torch.cat((ha, pa), 1), torch.cat((hb, pb), 1)
            n += len(z); dim = z.shape[-1]
    if not n:
        raise ValueError('empty evaluation')
    metrics = {k: (v / (n * dim)).tolist() for k, v in totals.items()}
    variance = (z_sq_sum / n - (z_sum / n).square()).mean(dim=1)
    if (variance <= 0).any():
        raise ValueError('nonpositive target variance')
    metrics['target_variance_per_dimension'] = variance.tolist()
    metrics['normalized_mse'] = [m / v for m, v in zip(metrics['matched_mse'], variance.tolist())]
    metrics['matched_over_copy'] = [x/y for x,y in zip(metrics['matched_mse'], metrics['copy_mse'])]
    metrics['shuffle_relative_increase'] = [s/m-1 for s,m in zip(metrics['shuffled_mse'], metrics['matched_mse'])]
    result = {'rep': args.rep, 'model': args.model, 'samples': n, 'split': 'own validation scenes',
              'frame_horizons': [8,16,24,32,40,48,56,64], 'future_shuffle_distinct_fraction': distinct/n,
              'metrics': metrics, 'note': 'Same sampled windows, seed 42; future actions shuffled within batch; '
              'Normalized MSE uses mean per-dimension target variance over the fixed sample, separately per horizon. Not a navigation success test.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
