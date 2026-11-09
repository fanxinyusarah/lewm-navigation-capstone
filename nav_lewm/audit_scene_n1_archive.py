"""Inventory scene IDs and assets without extracting or evaluating test scenes."""
import collections
import json
import os
import tarfile
from pathlib import Path

archive = Path('/scratch/xf810/lewm_data/scene_n1_official/mp3d_n1.tar.gz')
out = Path(os.environ['SCENE_AUDIT_OUTPUT'])
if out.exists():
    raise FileExistsError(out)
scenes = collections.defaultdict(collections.Counter)
with tarfile.open(archive, 'r|gz') as tar:
    for item in tar:
        parts = Path(item.name).parts
        if len(parts) < 3 or parts[0] != 'mp3d_n1' or not item.isfile():
            continue
        name = parts[1]
        suffix = Path(item.name).suffix.lower()
        if suffix in ('.glb', '.navmesh', '.obj', '.usd', '.usda', '.usdc', '.ply', '.house'):
            scenes[name][suffix] += 1
result = {'archive': str(archive), 'scene_count': len(scenes),
          'scenes': {k: dict(v) for k, v in sorted(scenes.items())},
          'note': 'Inventory of source archive only, not evidence of simulator-ready scene meshes or evaluation.'}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2) + '\n')
summary = {'scene_count': len(scenes),
           'scenes_with_glb': sum('.glb' in v for v in scenes.values()),
           'scenes_with_navmesh': sum('.navmesh' in v for v in scenes.values()),
           'scenes_with_usd': sum(any(k in v for k in ('.usd','.usda','.usdc')) for v in scenes.values()),
           'scenes_with_obj': sum('.obj' in v for v in scenes.values())}
print(json.dumps(summary, indent=2), flush=True)
