"""Fit candidate ranking and precision/stop heads on scene-disjoint labels."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from navigation_controls import BASE_CHECKPOINT, SEEDS, STOP_RADIUS, make_head


def fit_kind(kind, records, epochs):
    x = torch.cat([r['features'] for r in records]).cuda()
    distances = torch.cat([r['distances'] for r in records]).cuda()
    remaining = torch.cat([r['remaining'] for r in records]).cuda()
    is_dev = torch.cat([r['episode'] % 5 == 0 for r in records]).cuda()
    train_indices, dev_indices = (~is_dev).nonzero().flatten(), is_dev.nonzero().flatten()
    if min(len(train_indices), len(dev_indices)) < 1:
        raise ValueError('Need separate training and development episodes')
    if not all(torch.isfinite(tensor).all() for tensor in (x, distances, remaining)):
        raise ValueError('Nonfinite collection data')
    inside = remaining < STOP_RADIUS
    has_stop = kind == 'precision'
    if has_stop and (inside[train_indices].all() or (~inside[train_indices]).all()):
        raise ValueError('Stop training requires in-radius and out-of-radius images')
    temperature = .04 if has_stop else .08
    targets = (-distances / temperature).softmax(-1)
    heads, metrics = {}, {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        order = torch.Generator().manual_seed(seed)
        model = make_head(kind, x.shape[-1]).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4)
        for _ in range(epochs):
            for sample in torch.randperm(len(train_indices), generator=order).split(64):
                i = train_indices[sample.cuda()]
                scores, stop_logit = model(x[i])
                action_losses = -(targets[i] * scores.log_softmax(-1)).sum(-1)
                if has_stop:
                    moving = ~inside[i]
                    objective = ((action_losses * moving).sum() / moving.sum().clamp_min(1)
                                 + F.binary_cross_entropy_with_logits(stop_logit, inside[i].float()))
                else:
                    objective = action_losses.mean()
                if not torch.isfinite(objective):
                    raise ValueError('Nonfinite fit loss')
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                optimizer.step()
        with torch.no_grad():
            model.eval()
            scores, stop_logit = model(x[dev_indices])
            cost = distances[dev_indices]
            chosen = cost.gather(1, scores.argmax(1, keepdim=True)).squeeze(1)
            metrics[str(seed)] = {'selected_distance_m': chosen.mean().item(),
                                  'best_candidate_distance_m': cost.min(1).values.mean().item()}
            if has_stop:
                metrics[str(seed)]['stop_accuracy'] = ((stop_logit >= 0) == inside[dev_indices]).float().mean().item()
        heads[str(seed)] = {name: value.cpu() for name, value in model.state_dict().items()}
        print(kind, seed, metrics[str(seed)], flush=True)
    counts = {'train': len(train_indices), 'dev': len(dev_indices)}
    if has_stop:
        counts['train_positive_stop'] = int(inside[train_indices].sum().item())
        counts['dev_positive_stop'] = int(inside[dev_indices].sum().item())
    return x.shape[-1], heads, {'counts': counts, 'metrics': metrics}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', nargs='+', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=35)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1 or args.output.exists() or args.output.with_suffix('.pt').exists():
        parser.error('Expected a positive epoch count and unused output paths')
    datasets = [torch.load(path, map_location='cpu', weights_only=True) for path in args.inputs]
    scenes = sorted(row['scene'] for row in datasets)
    if len(scenes) != len(set(scenes)) or any(row['base_checkpoint'] != BASE_CHECKPOINT for row in datasets):
        raise ValueError('Repeated scene or incompatible encoder')
    bundle = {'training_scenes': scenes, 'base_checkpoint': BASE_CHECKPOINT, 'heads': {}, 'input_dims': {}}
    summary = {'training_scenes': scenes, 'epochs': args.epochs, 'base_checkpoint': BASE_CHECKPOINT}
    for kind in ('rank', 'precision'):
        bundle['input_dims'][kind], bundle['heads'][kind], summary[kind] = fit_kind(
            kind, [item[kind] for item in datasets], args.epochs)
    torch.save(bundle, args.output.with_suffix('.pt'))
    with args.output.open('x') as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write('\n')
