"""Evaluate frozen matched/no-action models on train, seen and unseen episodes."""
import argparse
import json
import os
from pathlib import Path

import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from evaluate_f5 import dataset
from utils import get_column_normalizer, get_img_preprocessor


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--data-root', type=Path, default=Path('/scratch/xf810/lewm_data/generalization_waypoint5_v2'))
    p.add_argument('--data-stem', default='', help='Optional filename prefix; {condition} is expanded per model')
    p.add_argument('--model-prefix', default='lewm_genv2_formal')
    p.add_argument('--conditions', nargs='+', choices=('continuous', 'discrete', 'no_action'),
                   default=['continuous', 'no_action'])
    p.add_argument('--epoch', type=int, default=10)
    p.add_argument('--max-batches', type=int, default=0)
    args = p.parse_args()
    if args.epoch < 1 or args.max_batches < 0:
        p.error('invalid epoch/batch limit')
    if args.output.exists():
        raise FileExistsError(f'refusing to overwrite {args.output}')
    root = args.data_root
    if not (root / 'READY.json').exists():
        raise ValueError('unvalidated generalization split')
    result = {'seed': args.seed, 'smoke': bool(args.max_batches), 'job_id': os.environ.get('SLURM_JOB_ID'),
              'data_root': str(root), 'reader_frameskip': 1,
              'split_manifest': str(root / 'split_manifest.json'), 'models': {}}
    if (root / 'manifest.json').exists():
        result['split_manifest'] = str(root / 'manifest.json')
    for condition in args.conditions:
        stem = args.data_stem.format(condition=condition)
        prefix = stem + '_' if stem else ''
        train = dataset(str(root / f'{prefix}train.h5'), ['action'], 1)
        transforms = [get_img_preprocessor(source='pixels', target='pixels', img_size=224)]
        normalizer = None
        if condition != 'discrete':
            normalizer = get_column_normalizer(train, 'action', 'action')
            transforms.append(normalizer)
        transforms = spt.data.transforms.Compose(*transforms)
        checkpoint = f'{args.model_prefix}_{condition}_s{args.seed}/weights_epoch_{args.epoch}.pt'
        model = swm.wm.utils.load_pretrained(checkpoint).cuda().eval()
        records = {}
        for split in ('train', 'seen_val', 'unseen_val'):
            clips = dataset(str(root / f'{prefix}{split}.h5'), ['pixels', 'action'], 1)
            other = dataset(str(root / f'{prefix}{split}.h5'), ['action'], 1)
            clips.transform = transforms
            other.transform = normalizer
            permutation = torch.randperm(len(clips), generator=torch.Generator().manual_seed(42))
            alternative = torch.stack([other[int(i)]['action'] for i in permutation])
            sums = {k: 0.0 for k in ('matched', 'shuffled', 'zero_action', 'persistence')}
            final_sums = dict(sums)
            count = final_count = samples = 0
            loader = torch.utils.data.DataLoader(clips, batch_size=32, num_workers=4, pin_memory=True)
            with torch.inference_mode():
                for index, batch in enumerate(loader):
                    if args.max_batches and index >= args.max_batches:
                        break
                    batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
                    if condition != 'discrete':
                        batch['action'] = torch.nan_to_num(batch['action'], 0.0)
                    size = batch['pixels'].shape[0]
                    alt = alternative[samples:samples + size].cuda()
                    if condition != 'discrete':
                        alt = torch.nan_to_num(alt, 0.0)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        output = model.encode(batch)
                        emb, action = output['emb'], output['act_emb']
                        if condition == 'no_action':
                            action = torch.zeros_like(action)
                        predicted = model.predict(emb[:, :3], action[:, :3])
                        if condition != 'no_action':
                            swapped = model.predict(emb[:, :3], model.action_encoder(alt)[:, :3])
                            removed = model.predict(emb[:, :3], torch.zeros_like(action[:, :3]))
                        else:
                            swapped = removed = predicted
                        predictions = {'matched': predicted, 'shuffled': swapped,
                                       'zero_action': removed, 'persistence': emb[:, :3]}
                    target = emb[:, 1:].float()
                    for name, prediction in predictions.items():
                        error = (prediction.float() - target).square()
                        if not torch.isfinite(error).all():
                            raise ValueError('nonfinite evaluation error')
                        sums[name] += error.sum().item()
                        final_sums[name] += error[:, -1].sum().item()
                    count += target.numel()
                    final_count += target[:, -1].numel()
                    samples += size
            expected = min(len(clips), args.max_batches * 32) if args.max_batches else len(clips)
            if samples != expected or not count:
                raise ValueError('incomplete evaluation')
            records[split] = {'samples': samples, 'all_position_mse': {k: v / count for k, v in sums.items()},
                              'last_future_position_mse': {k: v / final_count for k, v in final_sums.items()}}
        result['models'][condition] = {'checkpoint': checkpoint, 'data_stem': stem,
                                      'action_dim': train.get_dim('action'), 'splits': records}
        del model
        torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
