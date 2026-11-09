"""Compare baseline and independent B1 on identical held-out windows.

Future actions are recorded pose-derived proxies. History actions stay fixed
when future actions are shuffled. This is not closed-loop navigation.
"""
import argparse
import json
from pathlib import Path

import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from torch.utils.data import DataLoader, Subset
from utils import get_column_normalizer, get_img_preprocessor

ROOT = Path('/scratch/xf810/lewm_data/navdp_mp3d_stride_study/full_f8')
BASELINE = 'mp3d_f8_s3072_21577055/weights_epoch_10.pt'


def data(split, keys):
    return swm.data.load_dataset(str(ROOT / f'nav_waypoint8_{split}.h5'), format='hdf5',
        num_steps=6, frameskip=1, keys_to_load=keys, keys_to_cache=['action'], transform=None)


def evaluate(model_path, selected):
    train, val = data('train', ['action']), data('val', ['pixels', 'action'])
    val.transform = spt.data.transforms.Compose(get_img_preprocessor(source='pixels', target='pixels', img_size=224),
                                                get_column_normalizer(train, 'action', 'action'))
    loader = DataLoader(Subset(val, selected), batch_size=32, num_workers=4, pin_memory=True, drop_last=True)
    model = swm.wm.utils.load_pretrained(model_path).cuda().eval()
    totals = {k: torch.zeros(3, dtype=torch.float64) for k in ('matched_mse', 'shuffled_mse', 'copy_mse', 'matched_l1')}
    n = dim = 0
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            batch['action'] = torch.nan_to_num(batch['action'], 0.)
            alt = batch['action'].clone()
            alt[:, 2:] = batch['action'].roll(1, dims=0)[:, 2:]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                enc = model.encode(batch)
                z, aa = enc['emb'], enc['act_emb']
                ab = model.action_encoder(alt)
                ha, hb = z[:, :3], z[:, :3]
                for step in range(3):
                    pa = model.predict(ha[:, -3:], aa[:, step:step+3])[:, -1:]
                    pb = model.predict(hb[:, -3:], ab[:, step:step+3])[:, -1:]
                    target = z[:, 3+step:4+step].float()
                    ea, eb, ec = pa.float()-target, pb.float()-target, z[:, 2:3].float()-target
                    for key, v in (('matched_mse', ea.square()), ('shuffled_mse', eb.square()),
                                   ('copy_mse', ec.square()), ('matched_l1', ea.abs())):
                        if not torch.isfinite(v).all():
                            raise ValueError('nonfinite evaluation output')
                        totals[key][step] += v.sum().item()
                    ha, hb = torch.cat((ha, pa), 1), torch.cat((hb, pb), 1)
            n += len(z)
            dim = z.shape[-1]
    if not n:
        raise ValueError('no evaluation samples')
    metrics = {k: (v / (n * dim)).tolist() for k, v in totals.items()}
    metrics['matched_over_copy'] = [x/y for x, y in zip(metrics['matched_mse'], metrics['copy_mse'])]
    metrics['shuffle_relative_increase'] = [(s/m)-1 for s, m in zip(metrics['shuffled_mse'], metrics['matched_mse'])]
    del model
    torch.cuda.empty_cache()
    return {'model': model_path, 'samples': n, 'metrics': metrics}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--b1-model', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-samples', type=int, default=3200)
    args = p.parse_args()
    if args.output.exists() or args.max_samples < 32:
        raise ValueError('existing output or insufficient sample count')
    val = data('val', ['action'])
    selected = torch.randperm(len(val), generator=torch.Generator().manual_seed(42))[:args.max_samples].tolist()
    result = {'split': 'own scene-disjoint validation', 'stride': 8, 'frame_horizons': [8, 16, 24],
              'selection_seed': 42, 'baseline': evaluate(BASELINE, selected),
              'own_b1': evaluate(args.b1_model, selected),
              'notes': 'Matched windows; history actions fixed; future actions shuffled across batch. '
                       'Pose-derived actions; model-specific latent scales. Not closed-loop navigation.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
