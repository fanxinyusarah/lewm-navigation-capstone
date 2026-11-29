"""Peer B1 vs baseline on peer-held-out scenes in our independently converted H5.

Do not compare with our trained model on these scenes: it saw them in training.
The ViT key migration and data/image conversion have not yet been numerically
validated against the peer's original environment and H5, so results are pilot.
"""
import argparse
import json
from pathlib import Path

import h5py
import hydra
import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader, Dataset

from peer_checkpoint_interface import convert_vit_keys
from utils import get_img_preprocessor

SHARE = Path('/scratch/yf2685/share_xf810')
DATA = Path('/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1_aligned_f8/xyt/nav_waypoint8_train.h5')


class Windows(Dataset):
    def __init__(self, count, split):
        validation = set(json.loads((SHARE / 'splits.json').read_text())['val'])
        self.path = DATA if split == 'peer_val' else DATA.with_name('nav_waypoint8_val.h5')
        with h5py.File(self.path, 'r') as h:
            offsets, lengths = h['ep_offset'][:], h['ep_len'][:]
            def txt(x): return x.decode() if isinstance(x, bytes) else str(x)
            choices = [int(o) + i for o, n in zip(offsets, lengths)
                       if split == 'own_val' or txt(h['scene_id'][int(o)]) in validation
                       for i in range(max(0, int(n) - 10))]
        if len(choices) < count:
            raise ValueError(f'only {len(choices)} candidate windows')
        self.indices = np.random.default_rng(42).choice(choices, count, replace=False).tolist()
        self.handle = None
        self.preprocess = get_img_preprocessor(source='pixels', target='pixels', img_size=224)

    def __len__(self): return len(self.indices)

    def __getitem__(self, index):
        if self.handle is None:
            self.handle = h5py.File(self.path, 'r')
        i = self.indices[index]
        pixels = torch.from_numpy(self.handle['pixels'][i:i+11]).permute(0, 3, 1, 2)
        actions = torch.from_numpy(self.handle['action'][i:i+11])
        return self.preprocess({'pixels': pixels})['pixels'], actions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=1024)
    parser.add_argument('--split', choices=('peer_val', 'own_val'), default='peer_val')
    args = parser.parse_args()
    if args.output.exists() or args.samples % 16:
        raise ValueError('output exists or sample count not a multiple of 16')
    norm = json.loads((SHARE / 'action_norm.json').read_text())['xyt_fs8']
    mean = torch.tensor(norm['mean'], device='cuda')
    std = torch.tensor(norm['std'], device='cuda')
    directory = SHARE / 'checkpoints' / args.run
    cfg = OmegaConf.load(directory / 'config.yaml')
    model = hydra.utils.instantiate(cfg.model).cuda().eval()
    state = torch.load(directory / 'weights_epoch_10.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(convert_vit_keys(state), strict=True)
    loader = DataLoader(Windows(args.samples, args.split), batch_size=16, num_workers=2, shuffle=False)
    totals = {name: np.zeros(8) for name in ('matched', 'shuffled', 'copy')}
    n = d = 0
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for pixels, raw in loader:
            action = (raw.cuda() - mean) / std
            shuffled = action.clone()
            shuffled[:, 2:] = action.roll(1, 0)[:, 2:]
            z = model.encode({'pixels': pixels.cuda()})['emb']
            real_a, shuffle_a = model.action_encoder(action), model.action_encoder(shuffled)
            real_hist, shuffle_hist = z[:, :3], z[:, :3]
            for step in range(8):
                real = model.predict(real_hist[:, -3:], real_a[:, step:step+3])[:, -1:]
                shuf = model.predict(shuffle_hist[:, -3:], shuffle_a[:, step:step+3])[:, -1:]
                target = z[:, 3+step:4+step].float()
                for name, x in (('matched', real), ('shuffled', shuf), ('copy', z[:, 2:3])):
                    totals[name][step] += (x.float() - target).square().sum().item()
                real_hist = torch.cat((real_hist, real), dim=1)
                shuffle_hist = torch.cat((shuffle_hist, shuf), dim=1)
            n += len(z)
            d = z.shape[-1]
    metrics = {key: (value / (n*d)).tolist() for key, value in totals.items()}
    metrics['matched_over_copy'] = (totals['matched'] / totals['copy']).tolist()
    metrics['shuffle_relative_increase'] = (totals['shuffled'] / totals['matched'] - 1).tolist()
    result = {'run': args.run, 'n': n, 'seed': 42, 'data': str(loader.dataset.path),
              'split': 'peer validation, own training scenes' if args.split == 'peer_val' else 'own validation, peer training scenes',
              'horizons_source_frames': list(range(8, 65, 8)), 'metrics': metrics,
              'limitations': 'pilot only: original pipeline equivalence not established; scenes have opposite training exposure for the two models'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__': main()
