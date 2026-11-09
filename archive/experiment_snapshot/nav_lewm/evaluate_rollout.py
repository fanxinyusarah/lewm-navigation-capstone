"""Conditional open-loop latent prediction with no future image feedback.

The same held-out clips are used at horizons 1/2/3 within each protocol.
Known future action histories are supplied; continuous actions are realized
motion proxies, so this is not a closed-loop command-execution experiment.
"""
import argparse
import json
import os
from pathlib import Path

import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from utils import get_column_normalizer, get_img_preprocessor


def load(path, stride, keys):
    return swm.data.load_dataset(str(path), format='hdf5', num_steps=6,
                                 frameskip=stride, keys_to_load=keys,
                                 keys_to_cache=['action'], transform=None)


def rollout(model, initial, actions):
    history = initial.clone()
    outputs = []
    for step in range(3):
        prediction = model.predict(history[:, -3:], actions[:, step:step + 3])[:, -1:]
        outputs.append(prediction)
        history = torch.cat([history, prediction], dim=1)
    return torch.cat(outputs, dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=3072)
    parser.add_argument('--max-batches', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = {'seed': args.seed, 'smoke': bool(args.max_batches),
              'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
              'source_frames_after_final_history': [5, 10, 15],
              'future_image_feedback': False, 'protocols': []}
    root = Path('/scratch/xf810/lewm_data')
    for protocol in ('continuous', 'discrete', 'waypoint'):
        is_waypoint = protocol == 'waypoint'
        representation = 'discrete' if protocol == 'discrete' else 'continuous'
        folder = root / ('interndata_v05mini_7scene_waypoint5_hdf5' if is_waypoint
                         else 'interndata_v05mini_7scene_lewm_hdf5')
        stem = 'nav_waypoint5' if is_waypoint else f'nav_{representation}'
        prefix = 'lewm_vlnce7_waypoint5' if is_waypoint else 'lewm_vlnce7_f5'
        stride = 1 if is_waypoint else 5
        fit = load(folder / f'{stem}_train.h5', stride, ['action'])
        val = load(folder / f'{stem}_val.h5', stride, ['pixels', 'action'])
        actions_only = load(folder / f'{stem}_val.h5', stride, ['action'])
        transforms = [get_img_preprocessor(source='pixels', target='pixels', img_size=224)]
        if representation == 'continuous':
            normalizer = get_column_normalizer(fit, 'action', 'action')
            transforms.append(normalizer)
            actions_only.transform = normalizer
        val.transform = spt.data.transforms.Compose(*transforms)
        if len(val) != len(actions_only) or len(val) < 2:
            raise ValueError('Invalid evaluation clip count')
        permutation = torch.randperm(len(val), generator=torch.Generator().manual_seed(42))
        shuffled_actions = torch.stack([actions_only[int(i)]['action'] for i in permutation])
        checkpoint = f'{prefix}_{representation}_s{args.seed}/weights_epoch_10.pt'
        model = swm.wm.utils.load_pretrained(checkpoint).cuda().eval()
        sums = {name: torch.zeros(3, dtype=torch.float64) for name in
                ('matched', 'shuffled', 'zero_action', 'persistence')}
        count = samples = 0
        loader = torch.utils.data.DataLoader(val, batch_size=32, num_workers=4, pin_memory=True)
        with torch.inference_mode():
            for batch_index, batch in enumerate(loader):
                if args.max_batches and batch_index >= args.max_batches:
                    break
                batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
                batch['action'] = torch.nan_to_num(batch['action'], 0.0)
                size = batch['pixels'].shape[0]
                other = torch.nan_to_num(shuffled_actions[samples:samples + size].cuda(), 0.0)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    encoded = model.encode(batch)
                    initial = encoded['emb'][:, :3]
                    target = encoded['emb'][:, 3:6].float()
                    action = encoded['act_emb']
                    predictions = {
                        'matched': rollout(model, initial, action),
                        'shuffled': rollout(model, initial, model.action_encoder(other)),
                        'zero_action': rollout(model, initial, torch.zeros_like(action)),
                        'persistence': initial[:, -1:].expand(-1, 3, -1),
                    }
                for name, prediction in predictions.items():
                    error = (prediction.float() - target).square()
                    if not torch.isfinite(error).all():
                        raise ValueError('Nonfinite rollout error')
                    sums[name] += error.sum((0, 2)).double().cpu()
                samples += size
                count += size * target.shape[-1]
        if count == 0 or (not args.max_batches and samples != len(val)):
            raise ValueError('Incomplete rollout evaluation')
        result['protocols'].append({'protocol': protocol, 'checkpoint': checkpoint,
                                     'dataset_clips': len(val), 'samples': samples,
                                     'mse_horizons_1_2_3': {k: (v / count).tolist() for k, v in sums.items()}})
        del model
        torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
