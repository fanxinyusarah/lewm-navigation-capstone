"""Convert one validation MP3D mesh to a provisional Y-up GLB in scratch."""
import json
import os
import shutil
import tarfile
from pathlib import Path
import numpy as np
import trimesh

scene = os.environ['VALIDATION_SCENE']
allowed = {'sKLMLpTHeUy', 'jh4fc5c5qoQ', 'Vt2qJdWjCF2', '759xd9YjKW5'}
if scene not in allowed: raise ValueError('scene not in approved validation list')
base = Path('/scratch/xf810/lewm_data/mp3d_validation_provisional')
dest = base / scene
if dest.exists(): raise FileExistsError(dest)
dest.mkdir(parents=True)
count = 0
with tarfile.open('/scratch/xf810/lewm_data/scene_n1_official/mp3d_n1.tar.gz', 'r|gz') as tar:
    for item in tar:
        p = Path(item.name)
        if len(p.parts) < 4 or p.parts[:3] != ('mp3d_n1', scene, 'matterport_mesh'):
            continue
        if not item.isfile() or any(part in ('..', '.') for part in p.parts):
            continue
        rel = Path(*p.parts[3:]); out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        with tar.extractfile(item) as source, out.open('xb') as target:
            shutil.copyfileobj(source, target)
        count += 1
objects = list(dest.rglob('*.obj'))
if len(objects) != 1: raise ValueError(f'expected one mesh, found {len(objects)}')
mesh = trimesh.load(str(objects[0]), force='scene', process=False)
if not mesh.geometry: raise ValueError('empty OBJ')
original_bounds = np.asarray(mesh.bounds).tolist()
glb = dest / f'{scene}_raw.glb'
mesh.export(str(glb))
if not glb.exists() or glb.stat().st_size == 0: raise ValueError('empty GLB')
result = {'scene':scene,'input_mesh':str(objects[0]),'input_bounds':original_bounds,
          'output':str(glb),'output_bounds':np.asarray(mesh.bounds).tolist(),
          'source_files':count,'geometry_count':len(mesh.geometry),'glb_bytes':glb.stat().st_size,
          'note':'Unrotated provisional conversion. Geometry, textures, scale, and axis alignment require validation.'}
(dest/'conversion_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2),flush=True)
