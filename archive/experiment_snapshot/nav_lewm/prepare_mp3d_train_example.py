"""Extract the official example only after verifying its training split."""
import json
import zipfile
from pathlib import Path

root = Path('/scratch/xf810/lewm_data/mp3d_official_example')
manifest = json.loads((root / 'availability.json').read_text())
scene = '17DRP5sb8fy'
matches = manifest['scene_ids_matched_by_filename']
if matches['train'] != [scene] or matches['val'] or matches['test']:
    raise ValueError('example not exclusively identified as a training scene')
out = root / 'train_example' / scene
out.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(root / 'mp3d_example_v1.1.zip') as z:
    for ext in ('glb', 'navmesh'):
        name = f'{scene}/{scene}.{ext}'
        target = out / f'{scene}.{ext}'
        if target.exists():
            raise FileExistsError(target)
        with z.open(name) as src, target.open('xb') as dst:
            while True:
                chunk = src.read(1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)
        print('extracted', target, target.stat().st_size, flush=True)
