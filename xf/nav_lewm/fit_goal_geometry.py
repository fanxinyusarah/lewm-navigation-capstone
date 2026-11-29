"""Fit RGB STOP scores and calibrate geometry thresholds on train-scene routes."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from fit_visual_stop import calibrate
from local_goal_geometry import SCORE_NAMES
from navigation_controls import BASE_CHECKPOINT, SEEDS, STOP_RADIUS


def observed_values(episodes, key, sign=1):
    entries = [[item[key] for item in row['signals']] for row in episodes]
    valid = torch.tensor([[value is not None for value in row] for row in entries])
    return torch.tensor([[sign * value if value is not None else 0.
                          for value in row] for row in entries]), valid


def arrays(episodes):
    rgb = torch.tensor([[item['rgb'] for item in row['signals']] for row in episodes])
    valid = (rgb[..., 1] > 0.) | (rgb[..., 10] > 0.)
    if rgb.shape[1:] != (21, 18) or not torch.isfinite(rgb).all():
        raise ValueError('Invalid RGB geometry features')
    prev = F.pad(rgb[:, :-1], (0, 0, 1, 0))
    prev_two = F.pad(rgb[:, :-2], (0, 0, 2, 0))
    inputs = {'rgb_geometry': rgb, 'rgb_temporal': torch.cat((rgb, prev, prev_two), dim=-1)}
    depth = observed_values(episodes, 'pnp_m', sign=-1)
    baselines = {name: observed_values(episodes, name) for name in ('sift_displacement', 'orb_displacement')}
    baselines['depth_pnp_12cm'] = baselines['depth_pnp_calibrated'] = depth
    distance = torch.tensor([row['distances'] for row in episodes], dtype=torch.float64)
    return inputs, valid, baselines, distance


def head(width):
    return nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 1))


def fit_rgb(x, distance, epochs):
    inside = distance < STOP_RADIUS
    if not inside.any() or inside.all():
        raise ValueError('RGB fit requires both in-range and out-of-range labeled matches')
    center = x.mean(0)
    scale = x.std(0).clamp_min(1e-3)
    x = ((x - center) / scale).clamp(-8, 8).cuda()
    sample_weight = torch.where((distance >= STOP_RADIUS) & (distance < .20), 3., 1.)
    ratio = (sample_weight[~inside].sum() / sample_weight[inside].sum()).cuda()
    y, sample_weight = inside.float().cuda(), sample_weight.cuda()
    states = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        order = torch.Generator().manual_seed(seed)
        model = head(x.shape[-1]).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
        for _ in range(epochs):
            for index in torch.randperm(len(x), generator=order).split(128):
                logit = model(x[index]).squeeze(-1)
                objective = F.binary_cross_entropy_with_logits(logit, y[index], weight=sample_weight[index],
                                                               pos_weight=ratio)
                if not torch.isfinite(objective):
                    raise ValueError('Geometry head loss is nonfinite')
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                optimizer.step()
        states[str(seed)] = {key: value.cpu() for key, value in model.state_dict().items()}
    return {'center': center, 'scale': scale, 'weights': states}


@torch.inference_mode()
def score_rgb(x, fitted):
    x = ((x - fitted['center']) / fitted['scale']).clamp(-8, 8)
    predictions = []
    for state in fitted['weights'].values():
        model = head(x.shape[-1]).eval()
        model.load_state_dict(state)
        predictions.append(model(x).squeeze(-1).sigmoid())
    return torch.stack(predictions).mean(0)


def score_episodes(episodes, weights):
    inputs, valid, results, distances = arrays(episodes)
    results.update({kind: (score_rgb(x, weights[kind]), valid) for kind, x in inputs.items()})
    if set(results) != set(SCORE_NAMES):
        raise ValueError('Missing geometry method')
    return results, distances


def fit(paths, epochs, output):
    runs = [json.loads(path.read_text()) for path in paths]
    scenes = sorted(run['scene'] for run in runs)
    gates = {run['stride_gate'] for run in runs}
    if (len(set(scenes)) != len(runs) or len(gates) != 1
            or any(run['base_checkpoint'] != BASE_CHECKPOINT for run in runs)):
        raise ValueError('Training collection metadata mismatch')
    train, dev = [], []
    for run in runs:
        train.extend(row for row in run['episodes'] if row['episode'] % 5 != 0)
        dev.extend(row for row in run['episodes'] if row['episode'] % 5 == 0)
    inputs, valid, _, distances = arrays(train)
    weights = {kind: fit_rgb(x[valid], distances[valid], epochs) for kind, x in inputs.items()}
    scores, truth = score_episodes(dev, weights)
    thresholds = {name: calibrate(values, truth, valid_mask) for name, (values, valid_mask) in scores.items()
                  if name != 'depth_pnp_12cm'}
    thresholds['depth_pnp_12cm'] = {'threshold': -.12}
    depth, depth_valid = scores['depth_pnp_12cm']
    near = (truth < .5) & depth_valid
    summary = {'base_checkpoint': BASE_CHECKPOINT, 'stride_gate': gates.pop(), 'training_scenes': scenes,
               'train_episodes': len(train), 'dev_episodes': len(dev), 'epochs': epochs,
               'rgb_valid_train_frames': int(valid.sum()),
               'valid_depth_dev_near_frames': int(near.sum()),
               'depth_dev_near_mae_m': (-depth[near] - truth[near]).abs().mean().item() if near.any() else None,
               'calibration': thresholds}
    torch.save({**summary, 'weights': weights}, output.with_suffix('.pt'))
    with output.open('x') as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', nargs='+', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1 or args.output.exists() or args.output.with_suffix('.pt').exists():
        parser.error('Expected positive epochs and unused output files')
    fit(args.inputs, args.epochs, args.output)
