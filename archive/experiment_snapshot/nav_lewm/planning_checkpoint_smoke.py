"""Integration check on a frozen checkpoint; not a navigation evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from torch.utils.data import DataLoader
from utils import get_column_normalizer, get_img_preprocessor

from controller_candidates import constant_candidates, relative_waypoints, canonical_to_mp3d_training_axes
from planning_scores import score_candidates


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('output already exists')
    root = Path('/scratch/xf810/lewm_data/navdp_mp3d_stride_study/full_f8')
    def load(split, keys):
        return swm.data.load_dataset(str(root / f'nav_waypoint8_{split}.h5'), format='hdf5',
            num_steps=5, frameskip=1, keys_to_load=keys, keys_to_cache=['action'], transform=None)
    train = load('train', ['action'])
    val = load('val', ['pixels', 'action'])
    raw = torch.from_numpy(np.array(train.get_col_data('action')))
    raw = raw[~torch.isnan(raw).any(dim=1)]
    mean, std = raw.mean(0), raw.std(0)
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError('invalid training action statistics')
    val.transform = spt.data.transforms.Compose(get_img_preprocessor(source='pixels', target='pixels', img_size=224),
                                                get_column_normalizer(train, 'action', 'action'))
    batch = next(iter(DataLoader(val, batch_size=2, num_workers=0)))
    batch = {k: v.cuda() for k, v in batch.items()}
    if not torch.isfinite(batch['action']).all():
        raise ValueError('sampled action is not finite')
    model = swm.wm.utils.load_pretrained(args.model).cuda().eval()
    # Purely nominal test parameters; no dataset timestamps or robot limits inferred.
    controls = constant_candidates([0.1, 0.2], [-0.3, 0., 0.3], 2)
    waypoints = canonical_to_mp3d_training_axes(relative_waypoints(controls, dt=1.0))
    normalized = (torch.tensor(waypoints, dtype=torch.float32, device='cuda') - mean.cuda()) / std.cuda()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        z = model.encode(batch)['emb']
        gt = batch['action'][:, 2:4]
        candidates = torch.cat((gt[:, None], normalized[None].expand(len(z), -1, -1, -1)), dim=1)
        scores, final = score_candidates(model, z[:, :3], batch['action'][:, :2], candidates, z[:, 4])
        # Independent calculation for the recorded sequence checks temporal indexing.
        embedded = model.action_encoder(batch['action'])
        history = z[:, :3]
        for k in range(2):
            pred = model.predict(history[:, -3:], embedded[:, k:k+3])[:, -1:]
            history = torch.cat((history, pred), dim=1)
        max_error = (final[:, 0].float() - pred[:, 0].float()).abs().max().item()
    if max_error > 0.02:
        raise ValueError(f'candidate rollout does not match direct rollout: {max_error}')
    result = {'samples': len(z), 'candidate_count': int(candidates.shape[1]),
              'horizon_model_steps': 2, 'recorded_vs_direct_max_abs_difference': max_error,
              'scores': scores.float().cpu().tolist(),
              'notes': 'Integration check only. The six control candidates use arbitrary test dt and speeds; no collision checking or simulator execution.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
