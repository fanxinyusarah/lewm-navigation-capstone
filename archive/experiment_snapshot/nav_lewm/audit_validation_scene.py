"""Inventory one validation scene inside the licensed local Scene-N1 archive."""
import json
import os
import tarfile
from collections import Counter
from pathlib import Path

split = json.loads(Path('/scratch/xf810/lewm_data/navdp_mp3d_v01_audit/scene_split_54_7_7.json').read_text())
scene = split['val'][0]
output = Path(os.environ['VALIDATION_SCENE_AUDIT_OUTPUT'])
if output.exists(): raise FileExistsError(output)
counts = Counter(); examples = []; total = 0
with tarfile.open('/scratch/xf810/lewm_data/scene_n1_official/mp3d_n1.tar.gz','r|gz') as tar:
    for item in tar:
        parts = Path(item.name).parts
        if len(parts)<3 or parts[0]!='mp3d_n1' or parts[1]!=scene or not item.isfile(): continue
        total += item.size; suffix = Path(item.name).suffix.lower(); counts[suffix] += 1
        if suffix in ('.obj','.mtl','.usd','.glb','.navmesh','.ply') and len(examples)<40:
            examples.append({'path':item.name,'bytes':item.size})
if not counts: raise ValueError('validation scene not found in archive')
result = {'scene':scene,'split':'validation','total_uncompressed_bytes':total,
          'extensions':dict(counts),'example_assets':examples,
          'note':'Inventory only; no extraction, simulation or evaluation performed.'}
output.parent.mkdir(parents=True,exist_ok=True); output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2),flush=True)
