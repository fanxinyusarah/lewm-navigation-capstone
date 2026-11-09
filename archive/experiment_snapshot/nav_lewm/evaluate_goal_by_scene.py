"""Offline image-goal candidate ranking with identical stride-4/8 anchors.

Ground-truth pose-derived future actions and shuffled actions are candidates;
neither simulator execution nor collision feasibility is established.
"""
import argparse
import json
from pathlib import Path

import h5py
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from torch.utils.data import DataLoader, Subset
from utils import get_column_normalizer, get_img_preprocessor

BASE = Path('/scratch/xf810/lewm_data/navdp_mp3d_stride_study')


def dataset(path, keys, steps):
    return swm.data.load_dataset(str(path), format='hdf5', num_steps=steps, frameskip=1,
                                 keys_to_load=keys, keys_to_cache=['action'], transform=None)


def anchors(path, stride, steps):
    found = {}
    index = 0
    with h5py.File(path, 'r') as h:
        for length, offset, phase, name in zip(h['ep_len'][:], h['ep_offset'][:], h['source_phase'][:], h['source_trajectory'][:]):
            name = name.decode() if isinstance(name, bytes) else str(name)
            scene = h['scene_id'][offset]
            scene = scene.decode() if isinstance(scene, bytes) else str(scene)
            for start in range(max(int(length) - steps + 1, 0)):
                key = (scene, name, int(phase) + (start + 2) * stride)
                if key in found:
                    raise ValueError('duplicate source anchor')
                found[key] = index
                index += 1
    return found


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stride', type=int, choices=(4, 8), required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-samples', type=int, default=1024)
    a = p.parse_args()
    if a.max_samples < 16 or a.output.exists():
        raise ValueError('invalid sample count or existing output')
    maps = {s: anchors(BASE / f'full_f{s}' / f'nav_waypoint{s}_val.h5', s, 3 + 16 // s) for s in (4, 8)}
    common = sorted(set(maps[4]).intersection(maps[8]))
    if len(common) < 16:
        raise ValueError('not enough common validation anchors')
    order = torch.randperm(len(common), generator=torch.Generator().manual_seed(42))[:min(len(common), a.max_samples)].tolist()
    selected = [maps[a.stride][common[i]] for i in order]
    selected_scenes = [common[i][0] for i in order]
    steps = 3 + 16 // a.stride
    root = BASE / f'full_f{a.stride}'
    train = dataset(root / f'nav_waypoint{a.stride}_train.h5', ['action'], steps)
    val = dataset(root / f'nav_waypoint{a.stride}_val.h5', ['pixels', 'action'], steps)
    val.transform = spt.data.transforms.Compose(get_img_preprocessor(source='pixels', target='pixels', img_size=224),
                                                get_column_normalizer(train, 'action', 'action'))
    loader = DataLoader(Subset(val, selected), batch_size=32, num_workers=4, pin_memory=True, drop_last=True)
    model = swm.wm.utils.load_pretrained(a.model).cuda().eval()
    total = 0
    success = margin = nearest_mse = correct_mse = distinct = 0.0
    scene_totals = {}
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            batch['action'] = torch.nan_to_num(batch['action'], 0.)
            nsteps = 16 // a.stride
            with torch.autocast('cuda', dtype=torch.bfloat16):
                enc = model.encode(batch)
                z = enc['emb']
                goal = z[:, -1].float()
                scores = []
                for shift in range(9):
                    candidate = batch['action'].clone()
                    if shift:
                        candidate[:, 2:2+nsteps] = batch['action'].roll(shift, 0)[:, 2:2+nsteps]
                        distinct += (candidate[:, 2:2+nsteps] - batch['action'][:, 2:2+nsteps]).abs().flatten(1).amax(1).gt(1e-6).sum().item()
                    actions = model.action_encoder(candidate)
                    history = z[:, :3]
                    for k in range(nsteps):
                        pred = model.predict(history[:, -3:], actions[:, k:k+3])[:, -1:]
                        history = torch.cat((history, pred), dim=1)
                    scores.append((pred[:, 0].float() - goal).square().mean(-1))
            scores = torch.stack(scores, dim=1)
            if not torch.isfinite(scores).all():
                raise ValueError('nonfinite candidate score')
            minimum = scores.min(dim=1, keepdim=True).values
            tied = torch.isclose(scores, minimum, rtol=1e-5, atol=1e-8)
            wins = (tied[:, 0].float() / tied.sum(dim=1)).cpu().tolist()
            for scene, win in zip(selected_scenes[total:total + len(scores)], wins):
                row = scene_totals.setdefault(scene, {'n': 0, 'wins': 0.0})
                row['n'] += 1
                row['wins'] += win
            success += sum(wins)
            margin += (scores[:, 1:].mean(dim=1) - scores[:, 0]).sum().item()
            nearest_mse += scores.min(dim=1).values.sum().item()
            correct_mse += scores[:, 0].sum().item()
            total += len(scores)
    if not total:
        raise ValueError('no evaluation samples')
    result = {'stride': a.stride, 'model': a.model, 'common_anchors': len(common), 'samples': total,
              'raw_frame_horizon': 16, 'candidates': 9, 'chance_top1': 1/9,
              'tie_adjusted_gt_top1': success / total, 'gt_score_mse': correct_mse / total,
              'best_candidate_mse': nearest_mse / total, 'mean_shuffled_minus_gt_mse': margin / total,
              'distinct_shuffled_fraction': distinct / (total * 8),
              'per_scene': {k: {'samples': v['n'], 'tie_adjusted_top1': v['wins'] / v['n']}
                            for k, v in sorted(scene_totals.items())},
              'notes': 'Held-out validation; same anchor and goal for stride 4 and 8; historical action context fixed; alternative future actions from other trajectories, not guaranteed feasible; no simulator or closed-loop planning.'}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
