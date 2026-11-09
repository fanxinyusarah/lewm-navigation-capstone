"""Evaluate 1-3 open-loop latent steps and latent dispersion on validation.

Future pose-derived actions are ground-truth proxies, not commands issued by a
controller. Held-out test scenes are not read. This is not navigation success.
"""
import argparse
import json
from pathlib import Path

import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from torch.utils.data import DataLoader, Subset
from utils import get_column_normalizer, get_img_preprocessor

ROOT = Path('/scratch/xf810/lewm_data/navdp_mp3d_v01_waypoint_full')


def dataset(path, keys):
    return swm.data.load_dataset(str(path), format='hdf5', num_steps=6, frameskip=1,
                                 keys_to_load=keys, keys_to_cache=['action'], transform=None)


def rollout(model, initial, actions):
    history = initial
    outputs = []
    for k in range(3):
        prediction = model.predict(history[:, -3:], actions[:, k:k + 3])[:, -1:]
        outputs.append(prediction)
        history = torch.cat([history, prediction], dim=1)
    return torch.cat(outputs, dim=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-samples', type=int, default=3200)
    a = p.parse_args()
    if a.max_samples < 2 or a.output.exists():
        raise ValueError('invalid sample count or existing output')
    fit = dataset(ROOT / 'nav_waypoint5_train.h5', ['action'])
    val = dataset(ROOT / 'nav_waypoint5_val.h5', ['pixels', 'action'])
    val.transform = spt.data.transforms.Compose(get_img_preprocessor(source='pixels', target='pixels', img_size=224),
                                                get_column_normalizer(fit, 'action', 'action'))
    take = min(len(val), a.max_samples)
    indices = torch.randperm(len(val), generator=torch.Generator().manual_seed(42))[:take].tolist()
    loader = DataLoader(Subset(val, indices), batch_size=32, num_workers=4, pin_memory=True)
    model = swm.wm.utils.load_pretrained(a.model).cuda().eval()
    names = ('matched', 'shuffled', 'zero_embedding', 'copy_last')
    sums = {n: torch.zeros(3, dtype=torch.float64) for n in names}
    features = []
    n = dim = 0
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            batch['action'] = torch.nan_to_num(batch['action'], 0.0)
            if len(batch['action']) < 2:
                continue
            with torch.autocast('cuda', dtype=torch.bfloat16):
                enc = model.encode(batch)
                latent, actions = enc['emb'], enc['act_emb']
                initial, target = latent[:, :3], latent[:, 3:6].float()
                shuffled = model.action_encoder(batch['action'].roll(1, dims=0))
                predictions = {'matched': rollout(model, initial, actions),
                               'shuffled': rollout(model, initial, shuffled),
                               'zero_embedding': rollout(model, initial, torch.zeros_like(actions)),
                               'copy_last': initial[:, -1:].expand(-1, 3, -1)}
            for name, pred in predictions.items():
                error = (pred.float() - target).square()
                if not torch.isfinite(error).all():
                    raise ValueError(f'nonfinite error for {name}')
                sums[name] += error.sum((0, 2)).double().cpu()
            features.append(target[:, 0].double().cpu())
            n += len(target); dim = target.shape[-1]
    if n < 2:
        raise ValueError('insufficient validation samples')
    x = torch.cat(features)
    centered = x - x.mean(0)
    cov = centered.T @ centered / len(x)
    eig = torch.linalg.eigvalsh(cov).clamp_min(0)
    if eig.sum() > 0:
        weights = eig / eig.sum()
        pos = weights[weights > 0]
        rank = float((-pos * pos.log()).sum().exp())
    else:
        rank = 0.0
    stdev = cov.diag().clamp_min(0).sqrt()
    result = {'model': a.model, 'split': 'held-out validation scenes', 'sampling_seed': 42,
              'total_windows': len(val), 'samples': n,
              'raw_frame_offsets': [5, 10, 15], 'known_future_actions': 'pose-derived proxies',
              'mse': {k: (v / (n * dim)).tolist() for k, v in sums.items()},
              'target_latent': {'dimension': dim, 'effective_rank': rank,
                                'std_mean': float(stdev.mean()), 'std_min': float(stdev.min()),
                                'std_max': float(stdev.max())}}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
