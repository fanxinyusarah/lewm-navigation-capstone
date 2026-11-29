"""Validate shared peer checkpoints and their planner interface; no task claims."""
import json
import re
from pathlib import Path

import hydra
from omegaconf import OmegaConf
import torch

from planning_scores import score_candidates


def convert_vit_keys(state):
    """Invert Hugging Face's ViT naming migration; numerical parity unverified."""
    replacements = (
        ('.attention.q_proj.', '.attention.attention.query.'),
        ('.attention.k_proj.', '.attention.attention.key.'),
        ('.attention.v_proj.', '.attention.attention.value.'),
        ('.attention.o_proj.', '.attention.output.dense.'),
        ('.mlp.fc1.', '.intermediate.dense.'),
        ('.mlp.fc2.', '.output.dense.'),
    )
    converted = {}
    for key, value in state.items():
        new = re.sub(r'^encoder\.layers\.', 'encoder.encoder.layer.', key)
        for old, target in replacements:
            new = new.replace(old, target)
        if new in converted:
            raise ValueError(f'duplicate translated key {new}')
        converted[new] = value
    return converted


def main():
    root = Path('/scratch/yf2685/share_xf810')
    norm = json.loads((root / 'action_norm.json').read_text())['xyt_fs8']
    mean = torch.tensor(norm['mean'], device='cuda')
    std = torch.tensor(norm['std'], device='cuda')
    assert mean.shape == std.shape == (3,) and torch.all(std > 0)
    report = []
    for label in ('s4_xyt_fs8_h3_seed3072', 's5inv_xyt_fs8_h3_w1_seed3072'):
        directory = root / 'checkpoints' / label
        cfg = OmegaConf.load(directory / 'config.yaml')
        model = hydra.utils.instantiate(cfg.model).cuda().eval()
        state = torch.load(directory / 'weights_epoch_10.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(convert_vit_keys(state), strict=True)
        # Distinct random images and plausible actions check shape and finiteness only.
        torch.manual_seed(0)
        pixels = torch.randn(1, 4, 3, 224, 224, device='cuda')
        actions = torch.tensor([[[.29, 0., 0.], [.29, 0., .1], [.29, 0., -.1]]], device='cuda')
        actions = (actions - mean) / std
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            z = model.encode({'pixels': pixels})['emb']
            candidates = actions[:, 2:, :].unsqueeze(1).expand(-1, 2, -1, -1).clone()
            candidates[:, 1, :, 2] += 1
            scores, final = score_candidates(model, z[:, :3], actions[:, :2], candidates, z[:, 3])
        assert torch.isfinite(scores).all() and final.shape == (1, 2, 192)
        report.append({'run': label, 'strict_load': True, 'latent_shape': list(z.shape),
                       'planner_scores_finite': bool(torch.isfinite(scores).all())})
        del model
        torch.cuda.empty_cache()
    print(json.dumps({'kind': 'interface_smoke_not_scientific_result',
                      'warning': 'translated ViT names; numerical parity with original environment unverified',
                      'models': report}), flush=True)


if __name__ == '__main__':
    main()
