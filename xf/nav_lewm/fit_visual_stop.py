"""Fit visual stopping and calibrate first-STOP decisions on development routes."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from navigation_controls import BASE_CHECKPOINT, SEEDS, STEP_LIMIT, STOP_RADIUS
from visual_stride_gate import make_gate, similarity


FALSE_STOP_BUDGET = .10


def calibrate(scores, distances, valid=None):
    if scores.shape != distances.shape or not torch.isfinite(scores).all():
        raise ValueError('Invalid calibration scores')
    episodes, decisions = scores.shape
    labels = distances < STOP_RADIUS
    if valid is None:
        valid = torch.ones_like(scores, dtype=torch.bool)
    usable = scores[valid]
    thresholds = (torch.cat((usable.unique(), usable.max().reshape(1) + 1.))
                  if usable.numel() else scores.new_tensor([1.]))
    time = torch.arange(decisions)
    crosses = valid[None] & (scores[None] >= thresholds[:, None, None])
    first = torch.where(crosses, time, decisions).amin(-1)
    fired = first != decisions
    inside = labels[torch.arange(episodes), first.clamp_max(decisions - 1)]
    correct, false = (fired & inside).sum(1), (fired & ~inside).sum(1)
    budget = int(episodes * FALSE_STOP_BUDGET)
    allowed = (false <= budget).nonzero().flatten().tolist()
    i = max(allowed, key=lambda j: (int(correct[j]), -int(false[j]), float(thresholds[j])))
    return {'threshold': float(thresholds[i]), 'correct_stops': int(correct[i]), 'false_stops': int(false[i]),
            'no_stop': episodes - int(correct[i]) - int(false[i]), 'episodes': episodes,
            'oracle_reaches': int(labels.any(dim=-1).sum()), 'max_false_stops': budget}


def load_examples(collections, supplemental):
    train_x, train_distance, val_x, val_distance = [], [], [], []
    scenes = set()
    for path, extra_path in zip(collections, supplemental):
        data, extra = [torch.load(p, weights_only=True, map_location='cpu') for p in (path, extra_path)]
        scene = data['scene']
        x, d = data['features'], data['distances']
        if (scene in scenes or scene != extra['scene'] or data['base_checkpoint'] != BASE_CHECKPOINT
                or extra['base_checkpoint'] != BASE_CHECKPOINT or x.ndim != 3 or x.shape[:2] != d.shape
                or x.shape[1] != STEP_LIMIT + 1 or not torch.isfinite(x).all() or not torch.isfinite(d).all()):
            raise ValueError('Incompatible collection and supplemental labels')
        scenes.add(scene)
        dev = torch.arange(len(x)) % 5 == 0
        train_x.append(x[~dev].flatten(0, 1))
        train_distance.append(d[~dev].flatten())
        val_x.append(x[dev])
        val_distance.append(d[dev])
        active = extra['precision']
        keep = (active['episode'] < len(x)) & (active['episode'] % 5 != 0)
        train_x.append(active['features'][keep])
        train_distance.append(active['remaining'][keep].double())
    return sorted(scenes), *(torch.cat(group) for group in (train_x, train_distance, val_x, val_distance))


def train(collections, supplemental, epochs, output):
    scenes, x, distance, dev_x, dev_distance = load_examples(collections, supplemental)
    inside = distance < STOP_RADIUS
    hard = (distance >= STOP_RADIUS) & (distance < .20)
    if int(hard.sum()) == 0 or int(inside.sum()) == 0:
        raise ValueError('Stop fit requires close positives and hard negatives')
    sample_weight = torch.where(hard, 3., 1.)
    positive_weight = (sample_weight[~inside].sum() / sample_weight[inside].sum()).cuda()
    x, target, dev_x, sample_weight = x.cuda(), inside.float().cuda(), dev_x.cuda(), sample_weight.cuda()
    weights, scores = {}, []
    for seed in SEEDS:
        torch.manual_seed(seed)
        order = torch.Generator().manual_seed(seed)
        model = make_gate(x.shape[-1]).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
        for _ in range(epochs):
            for indices in torch.randperm(len(x), generator=order).split(128):
                logits = model(x[indices]).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits, target[indices], weight=sample_weight[indices],
                                                          pos_weight=positive_weight)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite stop loss')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.no_grad():
            scores.append(model(dev_x).squeeze(-1).sigmoid().cpu())
        weights[str(seed)] = {name: value.cpu() for name, value in model.state_dict().items()}
    modes = {'latent': similarity(dev_x).cpu(), 'learned': torch.stack(scores).mean(0)}
    summary = {'training_scenes': scenes, 'base_checkpoint': BASE_CHECKPOINT, 'epochs': epochs,
               'train_frames': len(x), 'train_inside': int(inside.sum()), 'train_hard_negatives': int(hard.sum()),
               'false_stop_budget': FALSE_STOP_BUDGET,
               'calibration': {key: calibrate(values, dev_distance) for key, values in modes.items()}}
    torch.save({**summary, 'weights': weights, 'input_dim': x.shape[-1]}, output.with_suffix('.pt'))
    with output.open('x') as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collections', type=Path, nargs='+', required=True)
    parser.add_argument('--supplemental', type=Path, nargs='+', required=True)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if (len(args.collections) != len(args.supplemental) or args.epochs < 1
            or args.output.exists() or args.output.with_suffix('.pt').exists()):
        parser.error('Expected matched inputs, positive epochs, and unused outputs')
    train(args.collections, args.supplemental, args.epochs, args.output)
