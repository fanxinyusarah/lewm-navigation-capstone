"""Read-only checkpoint diagnostics in identical eval mode on train/val.

Tests action sensitivity, a persistence baseline, and latent dispersion.
No fitting or batch-normalization-statistics updates are performed.
"""
import argparse
import json
import os
from pathlib import Path

import stable_pretraining as spt
import stable_worldmodel as swm
import torch

from evaluate_f5 import dataset
from utils import get_column_normalizer, get_img_preprocessor


def run_protocol(protocol, seed, max_batches):
    waypoint = protocol == 'waypoint'
    representation = 'discrete' if protocol == 'discrete' else 'continuous'
    root = Path('/scratch/xf810/lewm_data') / (
        'interndata_v05mini_7scene_waypoint5_hdf5' if waypoint
        else 'interndata_v05mini_7scene_lewm_hdf5')
    stem = 'nav_waypoint5' if waypoint else f'nav_{representation}'
    prefix = 'lewm_vlnce7_waypoint5' if waypoint else 'lewm_vlnce7_f5'
    stride = 1 if waypoint else 5
    fit = dataset(str(root / f'{stem}_train.h5'), ['action'], stride)
    norm = get_column_normalizer(fit, 'action', 'action') if representation == 'continuous' else None
    transforms = [get_img_preprocessor(source='pixels', target='pixels', img_size=224)]
    if norm is not None:
        transforms.append(norm)
    checkpoint = f'{prefix}_{representation}_s{seed}/weights_epoch_10.pt'
    model = swm.wm.utils.load_pretrained(checkpoint).cuda().eval()
    results = {'protocol': protocol, 'seed': seed, 'checkpoint': checkpoint, 'splits': {}}
    for split in ('train', 'val'):
        data_path = str(root / f'{stem}_{split}.h5')
        clips = dataset(data_path, ['pixels', 'action'], stride)
        action_clips = dataset(data_path, ['action'], stride)
        clips.transform = spt.data.transforms.Compose(*transforms)
        action_clips.transform = norm
        if len(clips) != len(action_clips) or len(clips) < 2:
            raise ValueError('Invalid paired dataset')
        perm = torch.randperm(len(clips), generator=torch.Generator().manual_seed(42))
        alternative = torch.stack([action_clips[int(i)]['action'] for i in perm])
        loader = torch.utils.data.DataLoader(clips, batch_size=32, num_workers=4, pin_memory=True)
        names = ('matched', 'shuffled', 'zero_action', 'persistence')
        sums = {name: 0.0 for name in names}
        last_sums = {name: 0.0 for name in names}
        elements = samples = last_elements = 0
        features = []
        with torch.inference_mode():
            for batch_index, batch in enumerate(loader):
                if max_batches and batch_index >= max_batches:
                    break
                batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
                batch['action'] = torch.nan_to_num(batch['action'], 0.0)
                size = batch['pixels'].size(0)
                other = torch.nan_to_num(alternative[samples:samples + size].cuda(), 0.0)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    encoded = model.encode(batch)
                    emb, action = encoded['emb'], encoded['act_emb']
                    target = emb[:, 1:].float()
                    predictions = {
                        'matched': model.predict(emb[:, :3], action[:, :3]),
                        'shuffled': model.predict(emb[:, :3], model.action_encoder(other)[:, :3]),
                        'zero_action': model.predict(emb[:, :3], torch.zeros_like(action[:, :3])),
                        'persistence': emb[:, :3],
                    }
                for name, prediction in predictions.items():
                    error = (prediction.float() - target).square()
                    if not torch.isfinite(error).all():
                        raise ValueError('Nonfinite diagnostic error')
                    sums[name] += error.sum().item()
                    last_sums[name] += error[:, -1].sum().item()
                features.append(target[:, -1].detach().cpu())
                samples += size
                elements += target.numel()
                last_elements += target[:, -1].numel()
        if not max_batches and samples != len(clips):
            raise ValueError('Incomplete full-set diagnostic')
        if samples < 2:
            raise ValueError('Insufficient samples')
        feature = torch.cat(features).double()
        centered = feature - feature.mean(0)
        covariance = centered.T @ centered / samples
        eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
        trace = eigenvalues.sum()
        if trace > 0:
            weights = eigenvalues / trace
            positive = weights[weights > 0]
            effective_rank = (-positive.mul(positive.log()).sum()).exp().item()
        else:
            effective_rank = 0.0
        results['splits'][split] = {
            'dataset_clips': len(clips), 'samples': samples,
            'permutation_fixed_points': int((perm == torch.arange(len(clips))).sum()),
            'all_position_mse': {k: v / elements for k, v in sums.items()},
            'last_future_position_mse': {k: v / last_elements for k, v in last_sums.items()},
            'final_target_population_std_mean': covariance.diag().clamp_min(0).sqrt().mean().item(),
            'final_target_effective_rank': effective_rank,
            'latent_dim': feature.shape[-1],
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=3072)
    parser.add_argument('--max-batches', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(42)
    result = {'seed': args.seed, 'smoke': bool(args.max_batches),
              'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
              'notes': 'Frozen checkpoint in eval mode; train split is diagnostic, not held-out. Overlapping clips; rank is descriptive, not proof of collapse.',
              'protocols': []}
    for protocol in ('continuous', 'discrete', 'waypoint'):
        result['protocols'].append(run_protocol(protocol, args.seed, args.max_batches))
        torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
