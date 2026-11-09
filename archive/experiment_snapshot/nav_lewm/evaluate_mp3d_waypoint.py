"""Compare true, shuffled, zero actions and copy-last in one frozen model."""
import argparse
import json
from pathlib import Path

import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from torch.utils.data import DataLoader, Subset
from utils import get_column_normalizer, get_img_preprocessor

ROOT = Path('/scratch/xf810/lewm_data/navdp_mp3d_v01_waypoint_full')
MODEL = 'mp3d_waypoint_continuous_s3072_21495786/weights_epoch_10.pt'
OUT = Path('/scratch/xf810/lewm_runs/diagnostics/mp3d_waypoint_21495786_controls.json')


def dataset(path, keys):
    return swm.data.load_dataset(str(path), format='hdf5', num_steps=4, frameskip=1,
                                 keys_to_load=keys, keys_to_cache=['action'], transform=None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--max-samples', type=int, default=3200)
    args = parser.parse_args()
    if args.max_samples < 2:
        parser.error('--max-samples must be at least 2')
    if args.output.exists():
        raise FileExistsError(f'refusing to overwrite {args.output}')
    train = dataset(args.root / 'nav_waypoint5_train.h5', ['action'])
    val = dataset(args.root / 'nav_waypoint5_val.h5', ['pixels', 'action'])
    val.transform = spt.data.transforms.Compose(get_img_preprocessor(source='pixels', target='pixels', img_size=224),
                                                get_column_normalizer(train, 'action', 'action'))
    seed = 42
    number = min(len(val), args.max_samples)
    indices = torch.randperm(len(val), generator=torch.Generator().manual_seed(seed))[:number].tolist()
    if number < 2:
        raise ValueError('Not enough validation windows')
    loader = DataLoader(Subset(val, indices), batch_size=32, num_workers=4, pin_memory=True)
    model = swm.wm.utils.load_pretrained(args.model).cuda().eval()
    names = ('matched', 'shuffled', 'zero_embedding', 'copy_last')
    sums_all = {name: 0.0 for name in names}
    sums_future = {name: 0.0 for name in names}
    n_all = n_future = samples = 0
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            batch['action'] = torch.nan_to_num(batch['action'], 0.0)
            if batch['action'].shape[0] < 2:
                continue
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model.encode(batch)
                emb, action = out['emb'], out['act_emb']
                true = model.predict(emb[:, :3], action[:, :3])
                wrong = model.action_encoder(batch['action'].roll(1, dims=0))
                predictions = {'matched': true,
                               'shuffled': model.predict(emb[:, :3], wrong[:, :3]),
                               'zero_embedding': model.predict(emb[:, :3], torch.zeros_like(action[:, :3])),
                               'copy_last': emb[:, :3]}
            target = emb[:, 1:].float()
            for name, pred in predictions.items():
                err = (pred.float() - target).square()
                if not torch.isfinite(err).all():
                    raise ValueError(f'non-finite {name} error')
                sums_all[name] += err.sum().item()
                sums_future[name] += err[:, -1].sum().item()
            n_all += target.numel()
            n_future += target[:, -1].numel()
            samples += len(batch['action'])
    if not samples:
        raise ValueError('No evaluation samples')
    result = {'model': args.model, 'split': 'scene-held-out validation', 'seed': seed,
              'dataset_windows': len(val), 'sampled_windows': samples,
              'shuffle': 'one-position rotation of randomly sampled validation batch',
              'all_shifted_positions_mse': {k: v / n_all for k, v in sums_all.items()},
              'last_future_position_mse': {k: v / n_future for k, v in sums_future.items()}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
