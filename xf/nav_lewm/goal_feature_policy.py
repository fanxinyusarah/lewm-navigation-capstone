"""Training and shared components for a matched DINOv2 / DINOv2+LeWM pilot."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DATA = Path('/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1_aligned_f8/xyt')
DINO = Path('/scratch/xf810/nav/models/dinov2/facebook-dinov2-small')
LEWM = 'own_b1_rollout2_10k_control_s3072_23317129/weights_epoch_10.pt'
CONTROLS = tuple((distance, turn) for distance in (0.25, 0.30) for turn in (-1, 0, 1))
SEEDS = (3072, 1, 2)


def motion_labels(actions):
    """Assign the nearest turn-then-forward command in local xyt units."""
    commands = np.asarray(CONTROLS)
    distance, yaw = commands[:, 0], np.deg2rad(10 * commands[:, 1])
    nominal = np.column_stack((distance * np.cos(yaw), distance * np.sin(yaw), yaw))
    delta = actions[:, None, :] - nominal[None, :, :]
    # A 5 cm translation and a 10 degree rotation span one command interval.
    delta /= [0.05, 0.05, np.deg2rad(10)]
    return np.square(delta).sum(axis=-1).argmin(axis=1)


def make_policy(input_dim):
    return nn.Sequential(nn.Linear(input_dim, 384), nn.LayerNorm(384), nn.GELU(),
                         nn.Linear(384, 128), nn.GELU(), nn.Linear(128, len(CONTROLS)))


def pair_features(current, goal, normalization, include_lewm):
    rgb_dim = normalization['rgb_dim']
    mean, std = normalization['mean'], normalization['std']
    a, b = ((current - mean) / std).clamp(-8, 8), ((goal - mean) / std).clamp(-8, 8)
    rgb_a, lewm_a = a.split((rgb_dim, a.shape[-1] - rgb_dim), dim=-1)
    rgb_b, lewm_b = b.split((rgb_dim, b.shape[-1] - rgb_dim), dim=-1)

    def describe(x, y):
        return torch.cat((x, y, y - x, x * y), dim=-1)

    rgb = describe(rgb_a, rgb_b)
    extra = describe(lewm_a, lewm_b) if include_lewm else torch.zeros_like(describe(lewm_a, lewm_b))
    return torch.cat((rgb, extra), dim=-1)


class Encoders:
    def __init__(self):
        import stable_worldmodel as swm
        from transformers import AutoModel
        from utils import get_img_preprocessor

        self.rgb = AutoModel.from_pretrained(str(DINO), local_files_only=True).cuda().eval().requires_grad_(False)
        self.lewm = swm.wm.utils.load_pretrained(LEWM).cuda().eval().requires_grad_(False)
        self.preprocess = get_img_preprocessor(source='pixels', target='pixels', img_size=224)
        self.rgb_dim = self.rgb.config.hidden_size

    @torch.no_grad()
    def __call__(self, pixels):
        images = self.preprocess({'pixels': pixels})['pixels'].cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            rgb = self.rgb(pixel_values=images).last_hidden_state[:, 0]
            latent = self.lewm.encode({'pixels': images.unsqueeze(1)})['emb'][:, 0]
        features = torch.cat((rgb.float(), latent.float()), dim=-1)
        if not torch.isfinite(features).all():
            raise ValueError('Nonfinite image features')
        return features


def load_examples(split, count, encoder):
    import h5py
    import hdf5plugin  # noqa: F401  HDF5 compression filters

    rng = np.random.default_rng(42 if split == 'train' else 71)
    with h5py.File(DATA / f'nav_waypoint8_{split}.h5', 'r') as dataset:
        offsets = dataset['ep_offset'][:]
        lengths = dataset['ep_len'][:]
        actions = dataset['action'][:]
        positions = dataset['position_world'][:]
        scene_for_frame = dataset['scene_id'].asstr()[:]
        scenes = set(scene_for_frame)
        # Use current and goal frames from the same stored trajectory phase.
        across = np.arange(len(actions))
        episode = np.searchsorted(offsets, across, side='right') - 1
        available = offsets[episode] + lengths[episode] - 1 - across
        starts, goals = [], []
        for lead in range(1, 9):
            candidate = across[available >= lead]
            separation = np.linalg.norm(positions[candidate + lead] - positions[candidate], axis=-1)
            length = np.linalg.norm(actions[candidate, :2], axis=1)
            valid = ((separation >= 0.12) & (separation <= 2.1) & np.isfinite(actions[candidate]).all(axis=1)
                     & (actions[candidate, 0] > 0) & (length >= 0.1) & (abs(actions[candidate, 2]) <= 0.45))
            starts.append(candidate[valid])
            goals.append(candidate[valid] + lead)
        starts, goals = np.concatenate(starts), np.concatenate(goals)
        if len(starts) < count:
            raise ValueError(f'{split}: only {len(starts)} eligible examples')
        sample = rng.choice(len(starts), count, replace=False)
        current, goal = starts[sample], goals[sample]
        unique, inverse = np.unique(np.concatenate((current, goal)), return_inverse=True)
        encoded = []
        for rows in np.array_split(unique, (len(unique) + 63) // 64):
            pixels = torch.from_numpy(dataset['pixels'][rows]).permute(0, 3, 1, 2)
            encoded.append(encoder(pixels).cpu())
        features = torch.cat(encoded)
    print(f'{split}: encoded {len(unique)} images for {count} pairs across {len(set(scene_for_frame[current]))} scenes', flush=True)
    return features[inverse[:count]], features[inverse[count:]], torch.from_numpy(motion_labels(actions[current])), scenes


def train(output, train_count, val_count, epochs):
    encoder = Encoders()
    current, goal, labels, train_scenes = load_examples('train', train_count, encoder)
    val_current, val_goal, val_labels, val_scenes = load_examples('val', val_count, encoder)
    if train_scenes & val_scenes:
        raise ValueError('Training and validation scenes overlap')
    all_train = torch.cat((current, goal))
    normalization = {'mean': all_train.mean(0), 'std': all_train.std(0).clamp_min(1e-4), 'rgb_dim': encoder.rgb_dim}
    histogram = torch.bincount(labels, minlength=len(CONTROLS))
    if (histogram == 0).any():
        raise ValueError(f'Missing training classes: {histogram.tolist()}')
    class_weights = histogram.float().rsqrt().cuda()
    class_weights /= class_weights.mean()
    weights, metrics = {}, []
    for variant in ('rgb', 'rgb_lewm'):
        x = pair_features(current, goal, normalization, variant == 'rgb_lewm').cuda()
        val_x = pair_features(val_current, val_goal, normalization, variant == 'rgb_lewm').cuda()
        y = labels.cuda()
        for seed in SEEDS:
            torch.manual_seed(seed)
            order = torch.Generator().manual_seed(seed)
            policy = make_policy(x.shape[1]).cuda()
            optimizer = torch.optim.AdamW(policy.parameters(), lr=5e-4, weight_decay=0.01)
            for _ in range(epochs):
                for indices in torch.randperm(len(x), generator=order).split(256):
                    loss = F.cross_entropy(policy(x[indices]), y[indices], weight=class_weights)
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite training loss')
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
            policy.eval()
            with torch.no_grad():
                logits = policy(val_x).cpu()
            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite validation logits')
            chosen = logits.argmax(dim=1)
            correct = chosen == val_labels
            recalls = [float(correct[val_labels == tag].float().mean()) for tag in val_labels.unique()]
            result = {'variant': variant, 'seed': seed, 'accuracy': float(correct.float().mean()),
                      'balanced_accuracy': float(np.mean(recalls)),
                      'turn_accuracy': float((chosen % 3 == val_labels % 3).float().mean()),
                      'predicted_counts': torch.bincount(chosen, minlength=len(CONTROLS)).tolist()}
            print(json.dumps(result), flush=True)
            metrics.append(result)
            weights[f'{variant}_{seed}'] = {key: value.cpu() for key, value in policy.state_dict().items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = output.with_suffix('.pt')
    if output.exists() or checkpoint.exists():
        raise FileExistsError(output)
    torch.save({'normalization': normalization, 'input_dim': x.shape[1], 'policies': weights,
                'train_scenes': sorted(train_scenes), 'controls': CONTROLS, 'lewm': LEWM}, checkpoint)
    output.write_text(json.dumps({'train_pairs': train_count, 'val_pairs': val_count, 'epochs': epochs,
                                  'train_scenes': sorted(train_scenes), 'val_scenes': sorted(val_scenes),
                                  'train_label_counts': histogram.tolist(),
                                  'val_label_counts': torch.bincount(val_labels, minlength=len(CONTROLS)).tolist(),
                                  'controls': CONTROLS, 'metrics': metrics}, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-pairs', type=int, required=True)
    parser.add_argument('--val-pairs', type=int, required=True)
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if min(args.train_pairs, args.val_pairs, args.epochs) < 1 or args.output.exists():
        parser.error('Positive sample counts and epochs and an unused output path are required')
    train(args.output, args.train_pairs, args.val_pairs, args.epochs)
