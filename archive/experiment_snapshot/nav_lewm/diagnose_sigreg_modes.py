"""Compare SIGReg in eval/train/BN-only modes on identical fixed batches.

Read-only model clones: train mode may update the clone's BN buffers, but
checkpoints are never changed. Results do not establish collapse by themselves.
"""
import copy
import json
from pathlib import Path
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from torch.utils.data import DataLoader, Subset
from module import SIGReg
from utils import get_column_normalizer, get_img_preprocessor

ROOT = Path('/scratch/xf810/lewm_data/navdp_mp3d_stride_study/full_f8')
OUT = Path('/scratch/xf810/lewm_runs/diagnostics/mp3d_f8_sigreg_mode_audit.json')
MODEL = 'mp3d_f8_s3072_21577055/weights_epoch_10.pt'


def dataset(split, keys):
    return swm.data.load_dataset(str(ROOT / f'nav_waypoint8_{split}.h5'), format='hdf5',
        num_steps=4, frameskip=1, keys_to_load=keys, keys_to_cache=['action'], transform=None)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    fit = dataset('train', ['action'])
    transform = spt.data.transforms.Compose(get_img_preprocessor(source='pixels', target='pixels', img_size=224),
                                             get_column_normalizer(fit, 'action', 'action'))
    original = swm.wm.utils.load_pretrained(MODEL).cuda().eval()
    models = {'eval': original, 'bn_only_train': copy.deepcopy(original), 'all_train': copy.deepcopy(original)}
    count_bn = 0
    for layer in models['bn_only_train'].modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
            layer.train(); count_bn += 1
    models['all_train'].train()
    reg = SIGReg(knots=17, num_proj=1024).cuda().eval()
    result = {'model': MODEL, 'batch_norm_layers': count_bn, 'batch_size': 32,
              'note': 'same input batches and same random projection seed across modes; clones only; first 10 batches of randomly selected windows', 'splits': {}}
    with torch.inference_mode():
        for split in ('train', 'val'):
            d = dataset(split, ['pixels', 'action']); d.transform = transform
            indices = torch.randperm(len(d), generator=torch.Generator().manual_seed(42))[:320].tolist()
            loader = DataLoader(Subset(d, indices), batch_size=32, num_workers=4, pin_memory=True, drop_last=True)
            scores = {mode: [] for mode in models}
            for i, batch in enumerate(loader):
                batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
                batch['action'] = torch.nan_to_num(batch['action'], 0.)
                for mode, model in models.items():
                    torch.manual_seed(100+i); torch.cuda.manual_seed_all(100+i)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        z = model.encode(batch)['emb']
                        score = reg(z.transpose(0,1))
                    if not torch.isfinite(score): raise ValueError('nonfinite SIGReg')
                    scores[mode].append(float(score))
            result['splits'][split] = {mode: {'mean': sum(v)/len(v), 'batches': len(v)} for mode,v in scores.items()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__': main()
