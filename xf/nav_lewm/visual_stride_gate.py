"""Calibrate image-only stride switches using training-scene simulator states."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from navigation_controls import BASE_CHECKPOINT, ENTRY_RADIUS, SEEDS


def make_gate(input_dim):
    return nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, 128), nn.GELU(), nn.Linear(128, 1))


def similarity(features):
    _, _, difference, _ = features.chunk(4, dim=-1)
    return -difference.square().mean(dim=-1)


def calibrate(scores, labels):
    positive = int(labels.sum())
    negative = len(labels) - positive
    if min(positive, negative) == 0 or not torch.isfinite(scores).all():
        raise ValueError('Calibration requires finite examples of both classes')
    candidates = torch.cat((scores.unique().sort().values, scores.max().reshape(1) + 1.))
    predicts = scores[None, :] >= candidates[:, None]
    recall = (predicts & labels).sum(1) / positive
    early = (predicts & ~labels).sum(1) / negative
    balanced = (recall + 1 - early) / 2
    best = max(range(len(candidates)), key=lambda i: (balanced[i].item(), -early[i].item()))
    return {'threshold': candidates[best].item(), 'balanced_accuracy': balanced[best].item(),
            'recall': recall[best].item(), 'false_positive_rate': early[best].item(),
            'positive': positive, 'negative': negative}


def collect_arrays(paths):
    datasets = [torch.load(path, map_location='cpu', weights_only=True) for path in paths]
    scenes = sorted(bundle['scene'] for bundle in datasets)
    if len(scenes) != len(set(scenes)) or any(b['base_checkpoint'] != BASE_CHECKPOINT for b in datasets):
        raise ValueError('Incompatible training datasets')
    train_x, train_y, dev_x, dev_y = [], [], [], []
    for bundle in datasets:
        for kind in ('rank', 'precision'):
            data = bundle[kind]
            features, distance = data['features'], data['remaining']
            if not torch.isfinite(features).all() or not torch.isfinite(distance).all():
                raise ValueError('Nonfinite features or distances')
            if kind == 'rank':
                # Rank states include two additional earlier frames.
                features = torch.cat(features.chunk(6, dim=-1)[2:], dim=-1)
            y = distance < ENTRY_RADIUS
            dev = data['episode'] % 5 == 0
            train_x.append(features[~dev])
            train_y.append(y[~dev])
            # Use the approach trajectories for calibration to avoid counting
            # the oversampled close perturbations twice in the threshold fit.
            if kind == 'rank':
                dev_x.append(features[dev])
                dev_y.append(y[dev])
    return scenes, *(torch.cat(values) for values in (train_x, train_y, dev_x, dev_y))


def fit(inputs, epochs, output):
    scenes, x, y, dev_x, dev_y = collect_arrays(inputs)
    positive, negative = int(y.sum()), int((~y).sum())
    if min(positive, negative) < 1:
        raise ValueError('Fit requires near and far training observations')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x, y, dev_x = x.to(device), y.to(device), dev_x.to(device)
    weights, probabilities = {}, []
    for seed in SEEDS:
        torch.manual_seed(seed)
        order = torch.Generator().manual_seed(seed)
        model = make_gate(x.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
        positive_weight = torch.tensor(negative / positive, device=device)
        for _ in range(epochs):
            for batch in torch.randperm(len(x), generator=order).split(64):
                scores = model(x[batch]).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(scores, y[batch].float(), pos_weight=positive_weight)
                if not math.isfinite(loss.item()):
                    raise ValueError('Nonfinite gate loss')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.no_grad():
            probabilities.append(model(dev_x).squeeze(-1).sigmoid().cpu())
        weights[str(seed)] = {name: value.cpu() for name, value in model.state_dict().items()}
    dev = {'latent': calibrate(similarity(dev_x).cpu(), dev_y),
           'learned': calibrate(torch.stack(probabilities).mean(0), dev_y)}
    result = {'training_scenes': scenes, 'base_checkpoint': BASE_CHECKPOINT, 'train_samples': len(x),
              'dev_samples': len(dev_x), 'train_positive': positive, 'calibration': dev, 'epochs': epochs}
    torch.save({**result, 'input_dim': x.shape[1], 'weights': weights}, output.with_suffix('.pt'))
    with output.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps(result), flush=True)


def load_gate(path, scene):
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    if bundle['base_checkpoint'] != BASE_CHECKPOINT or scene in bundle['training_scenes']:
        raise ValueError('Invalid held-out evaluation scene or encoder')
    models = []
    for seed in SEEDS:
        model = make_gate(bundle['input_dim'])
        model.load_state_dict(bundle['weights'][str(seed)])
        models.append(model.cuda().eval())
    return bundle['calibration'], models


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, nargs='+', required=True)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix('.pt').exists() or args.epochs < 1:
        parser.error('Expected unused output and positive epoch count')
    fit(args.inputs, args.epochs, args.output)
