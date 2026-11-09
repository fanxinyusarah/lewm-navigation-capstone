"""Collapse and 16-candidate action discrimination on held-out scenes.

Candidates come from other validation windows; coarse actions may duplicate.
The historical actions stay fixed and ties split credit equally. This is an
offline diagnostic, not proof of counterfactual outcomes or navigation success.
"""
import argparse
import json
from pathlib import Path

import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from torch.utils.data import DataLoader, Subset
from utils import get_column_normalizer, get_img_preprocessor
from evaluate_b1_rep import ROOT, load


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rep', choices=('xy','xyt','xysc','disc','dbin','concat'), required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-samples', type=int, default=1024)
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
    indices = torch.randperm(len(val), generator=torch.Generator().manual_seed(42))[:args.max_samples].tolist()
    loader = DataLoader(Subset(val, indices), batch_size=32, num_workers=4, pin_memory=True, drop_last=True)
    model = swm.wm.utils.load_pretrained(args.model).cuda().eval()
    latent_rows, score_sum, distinct_sum, n = [], 0., 0., 0
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            batch['action'] = torch.nan_to_num(batch['action'], 0.)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z = model.encode(batch)['emb']
                z_history, target = z[:, :3], z[:, 3].float()
                actions = batch['action'][:, :3]
                options = actions[:, None].expand(-1, 16, -1, -1).clone()
                for shift in range(1, 16):
                    options[:, shift, 2] = actions[:, 2].roll(shift, 0)
                distinct_sum += (options[:, 1:, 2] - options[:, :1, 2]).abs().amax(-1).gt(1e-6).sum().item()
                aa = model.action_encoder(options.reshape(-1, 3, actions.shape[-1]))
                histories = z_history[:, None].expand(-1, 16, -1, -1).reshape(-1, 3, z.shape[-1])
                pred = model.predict(histories, aa)[:, -1].reshape(len(z), 16, -1).float()
                scores = (pred - target[:, None]).square().mean(-1)
            if not torch.isfinite(scores).all():
                raise ValueError('nonfinite action discrimination scores')
            ties = torch.isclose(scores, scores.min(1, keepdim=True).values, rtol=1e-5, atol=1e-8)
            score_sum += (ties[:, 0].float() / ties.sum(1)).sum().item()
            latent_rows.append(target.double().cpu())
            n += len(z)
    if n < 2:
        raise ValueError('not enough samples')
    features = torch.cat(latent_rows)
    centered = features - features.mean(0)
    cov = centered.T @ centered / len(features)
    eigenvalues = torch.linalg.eigvalsh(cov).clamp_min(0)
    if eigenvalues.sum() > 0:
        weights = eigenvalues / eigenvalues.sum()
        weights = weights[weights > 0]
        rank = float((-weights * weights.log()).sum().exp())
    else:
        rank = 0.
    std = cov.diag().clamp_min(0).sqrt()
    result = {'rep': args.rep, 'model': args.model, 'samples': n,
              'action_discrimination': {'candidates': 16, 'chance_tie_adjusted': 1/16,
                  'tie_adjusted_top1': score_sum/n, 'alternative_different_fraction': distinct_sum/(n*15)},
              'latent': {'dimension': int(features.shape[1]), 'effective_rank': rank,
                         'std_min': float(std.min()), 'std_mean': float(std.mean())},
              'notes': 'Validation windows overlap; correlated candidates may duplicate. '
                       'Not a test of action causality, statistical significance or navigation success.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
