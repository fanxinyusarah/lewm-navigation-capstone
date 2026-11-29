"""Fit matched direct and recursive terminal predictors with a frozen LeWM encoder."""

import argparse
import copy
import json
from pathlib import Path

import h5py
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from utils import get_column_normalizer, get_img_preprocessor

from endpoint_prediction import EndpointHead, FITTED_POLICIES, predict_endpoint
from planning_scores import score_candidates


ROOT = Path('/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1_aligned_f8/xyt')


@torch.no_grad()
def cache_windows(dataset, count, model, seed):
    if len(dataset) < count:
        raise ValueError(f'Requested {count} windows but found {len(dataset)}')
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:count].tolist()
    loader = DataLoader(Subset(dataset, indices), batch_size=32, num_workers=4, pin_memory=True)
    latents, controls = [], []
    for batch in loader:
        actions = batch['action'][:, :6].float().cuda(non_blocking=True)
        if actions.shape[1:] != (6, 3) or not torch.isfinite(actions).all():
            raise ValueError('Invalid six-action xyt window')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            frames = batch['pixels'].cuda(non_blocking=True)
            encoded = model.encode({'pixels': frames})['emb'].float()
        if encoded.shape[1] != 7 or not torch.isfinite(encoded).all():
            raise ValueError('Invalid frozen observation features')
        latents.append(encoded)
        controls.append(actions)
    return torch.cat(latents), torch.cat(controls)


def fit_heads(train, validation, base, seed, epochs):
    z, actions = train
    val_z, val_actions = validation
    torch.manual_seed(seed)
    template = EndpointHead(z.shape[-1]).cuda()
    heads = {policy: copy.deepcopy(template) for policy in FITTED_POLICIES}
    optimizers = {policy: torch.optim.AdamW(head.parameters(), lr=8e-4) for policy, head in heads.items()}
    permutation = torch.Generator().manual_seed(seed + 42)
    curves = []
    for epoch in range(epochs):
        totals = dict.fromkeys(FITTED_POLICIES, 0.)
        for indices in torch.randperm(len(z), generator=permutation).split(128):
            history = z[indices, :3]
            target = z[indices, 6]
            action_batch = actions[indices]
            for policy, head in heads.items():
                optimizer = optimizers[policy]
                prediction = predict_endpoint(head, history, action_batch, policy)
                loss = F.mse_loss(prediction, target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                totals[policy] += loss.detach().item() * len(indices)
        if not all(np.isfinite(loss) for loss in totals.values()):
            raise ValueError('Nonfinite training loss')
        curves.append({policy: loss / len(z) for policy, loss in totals.items()})
        print(f'Epoch {epoch + 1}/{epochs}: {curves[-1]}', flush=True)

    for head in heads.values():
        head.eval()
    val_target = val_z[:, 6]
    with torch.no_grad():
        predictions = {policy: predict_endpoint(head, val_z[:, :3], val_actions, policy)
                       for policy, head in heads.items()}
        shuffled_actions = torch.cat((val_actions[:, :2], val_actions[:, 2:].roll(1, dims=0)), dim=1)
        shuffled = {policy: predict_endpoint(head, val_z[:, :3], shuffled_actions, policy)
                    for policy, head in heads.items()}
        old_rollout = []
        for zb, ab in zip(val_z.split(128), val_actions.split(128)):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                _, predicted = score_candidates(base, zb[:, :3], ab[:, :2], ab[:, None, 2:], zb[:, 6])
            old_rollout.append(predicted[:, 0].float())
        predictions['pretrained_ar'] = torch.cat(old_rollout)
        predictions['copy'] = val_z[:, 2]
        mse = {policy: F.mse_loss(prediction, val_target).item() for policy, prediction in predictions.items()}
        shuffled_mse = {policy: F.mse_loss(prediction, val_target).item() for policy, prediction in shuffled.items()}
        variance = val_target.var(dim=0, unbiased=False).mean().item()
        if variance <= 0 or not all(np.isfinite(value) for value in [variance, *mse.values(), *shuffled_mse.values()]):
            raise ValueError('Invalid validation metrics')
    metrics = {'mse': mse, 'normalized_mse': {policy: value / variance for policy, value in mse.items()},
               'shuffled_future_action_mse': shuffled_mse,
               'shuffled_future_actions_differ': float((val_actions[:, 2:] != shuffled_actions[:, 2:]).any(dim=2).any(dim=1).float().mean())}
    return heads, curves, metrics


def train_heads(args):
    paths = {split: ROOT / f'nav_waypoint8_{split}.h5' for split in ('train', 'val')}
    scenes = {}
    for split, path in paths.items():
        with h5py.File(path) as file:
            scenes[split] = set(file['scene_id'].asstr()[:])
    if not scenes['train'] or not scenes['val'] or scenes['train'] & scenes['val']:
        raise ValueError('Training and validation scenes must be disjoint')
    datasets = {split: swm.data.load_dataset(str(path), format='hdf5', num_steps=7, frameskip=1,
                  keys_to_load=['pixels', 'action'], keys_to_cache=['action'], transform=None)
                for split, path in paths.items()}
    transform = spt.data.transforms.Compose(
        get_img_preprocessor(source='pixels', target='pixels', img_size=224),
        get_column_normalizer(datasets['train'], 'action', 'action'),
    )
    for dataset in datasets.values():
        dataset.transform = transform
    base = swm.wm.utils.load_pretrained(args.model).cuda().eval().requires_grad_(False)
    train = cache_windows(datasets['train'], args.train_count, base, 42)
    print(f'Cached {args.train_count} training windows', flush=True)
    validation = cache_windows(datasets['val'], args.val_count, base, 43)
    print(f'Cached {args.val_count} validation windows', flush=True)
    heads, curves, metrics = fit_heads(train, validation, base, args.seed, args.epochs)
    bundle = {'base_checkpoint': args.model, 'latent_dim': train[0].shape[-1], 'seed': args.seed,
              'heads': {name: {k: v.cpu() for k, v in head.state_dict().items()} for name, head in heads.items()}}
    torch.save(bundle, args.output.with_suffix('.pt'))
    with args.output.open('x') as handle:
        json.dump({'base_checkpoint': args.model, 'seed': args.seed, 'epochs': args.epochs,
                   'windows': {'train': args.train_count, 'validation': args.val_count},
                   'scenes': {name: sorted(values) for name, values in scenes.items()},
                   'training_curves': curves, 'validation': metrics,
                   'note': 'Same frozen encoder, sampled windows, head architecture, initialization, optimizer '
                           'and terminal-latent loss. Both fitted heads see all ordered actions; the recursive '
                           'head feeds its own states back and only the final state has supervision.'},
                  handle, indent=2, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--train-count', type=int, default=20000)
    parser.add_argument('--val-count', type=int, default=4000)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if (args.train_count < 32 or args.val_count < 32 or args.epochs < 1
            or args.output.exists() or args.output.with_suffix('.pt').exists()):
        parser.error('Expected positive sample and epoch counts and unused output paths')
    train_heads(args)
