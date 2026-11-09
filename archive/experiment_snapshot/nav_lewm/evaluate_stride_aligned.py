"""Compare frame strides on identical validation trajectories and anchor frames.

MSE is compared only to copy-last within the same model. Each model receives
pose-derived observed future actions; this is not closed-loop navigation.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from torch.utils.data import DataLoader, Subset
from utils import get_column_normalizer, get_img_preprocessor


def dataset(path, keys, steps):
    return swm.data.load_dataset(str(path), format='hdf5', num_steps=steps, frameskip=1,
                                 keys_to_load=keys, keys_to_cache=['action'], transform=None)


def anchors(path, stride, steps):
    """Map (scene, source trajectory, raw anchor) to dataset clip index."""
    found = {}
    clip_index = 0
    with h5py.File(path, 'r') as h:
        lengths = h['ep_len'][:]
        offsets = h['ep_offset'][:]
        phases = h['source_phase'][:]
        trajectories = h['source_trajectory'][:]
        for length, offset, phase, name in zip(lengths, offsets, phases, trajectories):
            name = name.decode() if isinstance(name, bytes) else str(name)
            scene = h['scene_id'][offset]
            scene = scene.decode() if isinstance(scene, bytes) else str(scene)
            for start in range(max(int(length) - steps + 1, 0)):
                key = (scene, name, int(phase) + (start + 2) * stride)
                if key in found:
                    raise ValueError(f'duplicate anchor: {key}')
                found[key] = (clip_index, int(offset) + start + 2,
                              int(offset) + start + 2 + 40 // stride)
                clip_index += 1
    return found


def evaluate(root, stride, model_path, indices, output_horizons):
    stem = f'nav_waypoint{stride}'
    train_path = root / f'{stem}_train.h5'
    val_path = root / f'{stem}_val.h5'
    steps = 3 + 40 // stride
    fit = dataset(train_path, ['action'], steps)
    val = dataset(val_path, ['pixels', 'action'], steps)
    val.transform = spt.data.transforms.Compose(get_img_preprocessor(source='pixels', target='pixels', img_size=224),
                                                get_column_normalizer(fit, 'action', 'action'))
    loader = DataLoader(Subset(val, indices), batch_size=16, num_workers=4, pin_memory=True)
    model = swm.wm.utils.load_pretrained(model_path).cuda().eval()
    stats = {h: {name: 0.0 for name in ('matched', 'shuffled', 'copy_last')} for h in output_horizons}
    samples = dim = 0
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            batch['action'] = torch.nan_to_num(batch['action'], 0.0)
            if len(batch['action']) < 2:
                continue
            with torch.autocast('cuda', dtype=torch.bfloat16):
                encoded = model.encode(batch)
                emb, action = encoded['emb'], encoded['act_emb']
                alt = model.action_encoder(batch['action'].roll(1, 0))
                history, shuffled_history = emb[:, :3], emb[:, :3]
                for step in range(1, 40 // stride + 1):
                    pred = model.predict(history[:, -3:], action[:, step - 1:step + 2])[:, -1:]
                    shuffled = model.predict(shuffled_history[:, -3:], alt[:, step - 1:step + 2])[:, -1:]
                    history = torch.cat([history, pred], dim=1)
                    shuffled_history = torch.cat([shuffled_history, shuffled], dim=1)
                    horizon = step * stride
                    if horizon in stats:
                        target = emb[:, 2 + step:3 + step].float()
                        for name, value in [('matched', pred), ('shuffled', shuffled), ('copy_last', emb[:, 2:3])]:
                            error = (value.float() - target).square()
                            if not torch.isfinite(error).all():
                                raise ValueError(f'nonfinite {stride=} {horizon=} {name=}')
                            stats[horizon][name] += error.sum().item()
            samples += len(batch['action'])
            dim = emb.shape[-1]
    if samples < 2:
        raise ValueError('insufficient evaluation samples')
    result = {}
    for horizon, sums in stats.items():
        mse = {name: val / (samples * dim) for name, val in sums.items()}
        result[str(horizon)] = {'mse': mse, 'model_over_copy': mse['matched'] / mse['copy_last'] if mse['copy_last'] > 0 else None,
                                'matched_reduction_vs_shuffled': (mse['shuffled'] - mse['matched']) / mse['shuffled'] if mse['shuffled'] > 0 else None}
    del model
    torch.cuda.empty_cache()
    return {'model': model_path, 'samples': samples, 'raw_frame_horizons': result}


def main():
    p = argparse.ArgumentParser()
    for stride in (4, 5, 8):
        p.add_argument(f'--root{stride}', type=Path, required=True)
        p.add_argument(f'--model{stride}', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-samples', type=int, default=3200)
    args = p.parse_args()
    if args.output.exists() or args.max_samples < 2:
        raise ValueError('invalid sample count or existing output')
    sets = {}
    for stride in (4, 5, 8):
        root = getattr(args, f'root{stride}')
        sets[stride] = anchors(root / f'nav_waypoint{stride}_val.h5', stride, 3 + 40 // stride)
    common = sorted(set(sets[4]).intersection(sets[5], sets[8]))
    if len(common) < 2:
        raise ValueError('insufficient common source trajectory anchors')
    take = min(len(common), args.max_samples)
    order = torch.randperm(len(common), generator=torch.Generator().manual_seed(42))[:take].tolist()
    keys = [common[i] for i in order]
    # Assert the proposed anchors and the +40 target really are identical RGB
    # frames in all three datasets, not merely matching metadata strings.
    handles = {stride: h5py.File(getattr(args, f'root{stride}') / f'nav_waypoint{stride}_val.h5', 'r') for stride in (4, 5, 8)}
    try:
        for key in keys[:min(8, len(keys))]:
            for position in (1, 2):
                reference = handles[4]['pixels'][sets[4][key][position]]
                for stride in (5, 8):
                    if not np.array_equal(reference, handles[stride]['pixels'][sets[stride][key][position]]):
                        raise ValueError(f'RGB mismatch for {key}, frame position {position}, stride {stride}')
    finally:
        for handle in handles.values():
            handle.close()
    result = {'sampling_seed': 42, 'common_anchors': len(common), 'selected': take,
              'rgb_alignment_checks': min(8, len(keys)),
              'note': 'Identical trajectory/anchor, different history spacing; actions are pose-derived proxies. Compare per-model ratios, not raw cross-model MSE.',
              'results': {}}
    for stride in (4, 5, 8):
        horizons = [8, 16, 40] if stride in (4, 8) else [10, 15, 40]
        result['results'][str(stride)] = evaluate(getattr(args, f'root{stride}'), stride,
            getattr(args, f'model{stride}'), [sets[stride][key][0] for key in keys], horizons)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
