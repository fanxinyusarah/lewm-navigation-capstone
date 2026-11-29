"""Extract aligned raw RGB/pose pairs without fitting on validation scenes."""
import io
import json
import os
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from build_mp3d_waypoint import SOURCE, SPLIT, stream_episodes

out = Path(os.environ['CALIBRATION_OUTPUT'])
out.mkdir(parents=True, exist_ok=False)
split = json.loads(SPLIT.read_text())
selected = {'train': split['train'][0], 'validation': 'JF19kD82Mey'}
assert selected['validation'] in split['val'] and selected['validation'] not in split['train']
manifest = {'purpose': 'same-pose camera calibration data; validation held out from fitting', 'scenes': {}}
for group, scene in selected.items():
    folder = out / group / scene
    folder.mkdir(parents=True)
    samples = []
    for episode, images, parquet in stream_episodes(SOURCE / (scene + '.tar.gz')):
        if not images or parquet is None:
            continue
        table = pq.read_table(io.BytesIO(parquet))
        ids = sorted(images)
        if ids != list(range(table.num_rows)) or table['index'].to_pylist() != ids:
            raise ValueError('image and pose indices differ')
        camera = np.asarray(table['action'].to_pylist(), dtype=float)
        extrinsic = np.asarray(table['observation.camera_extrinsic'].to_pylist(), dtype=float)
        if camera.shape != (len(ids), 4, 4) or extrinsic.shape != camera.shape:
            raise ValueError('unexpected pose shape')
        for idx in np.linspace(0, len(ids)-1, min(8, len(ids)), dtype=int):
            name = f'{episode}_{idx:06d}.png'
            Image.open(io.BytesIO(images[int(idx)])).convert('RGB').save(folder / name)
            samples.append({'trajectory': episode, 'frame': int(idx), 'image': name,
                            'camera_matrix_raw': camera[idx].tolist(),
                            'camera_extrinsic_raw': extrinsic[idx].tolist(),
                            'base_matrix_derived': (camera[idx] @ np.linalg.inv(extrinsic[idx])).tolist()})
        if len(samples) >= 24:
            break
    if len(samples) < 24:
        raise RuntimeError(f'insufficient samples: {scene}')
    manifest['scenes'][group] = {'scene': scene, 'samples': samples}
(out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(json.dumps({k: {'scene': v['scene'], 'samples': len(v['samples'])} for k, v in manifest['scenes'].items()}))
