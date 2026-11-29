"""Extract and convert exactly two peer-validation scene meshes, in one archive pass."""
import json
import shutil
import tarfile
from pathlib import Path

import trimesh

SCENES = ('ARNzJeq3xxb', 'EU6Fwq7SyZv')
BASE = Path('/scratch/xf810/lewm_data/peer_validation_provisional')
ARCHIVE = Path('/scratch/xf810/lewm_data/scene_n1_official/mp3d_n1.tar.gz')
split = json.loads(Path('/scratch/yf2685/share_xf810/splits.json').read_text())
if not set(SCENES) <= set(split['val']) or set(SCENES) & set(split['train']):
    raise ValueError('chosen scenes are not peer-held-out validation')
for scene in SCENES:
    (BASE / scene).mkdir(parents=True, exist_ok=False)
counts = dict.fromkeys(SCENES, 0)
with tarfile.open(ARCHIVE, 'r|gz') as tar:
    for member in tar:
        p = Path(member.name)
        if len(p.parts) < 4 or p.parts[0] != 'mp3d_n1' or p.parts[1] not in SCENES or p.parts[2] != 'matterport_mesh':
            continue
        if not member.isfile() or any(part in ('.', '..') for part in p.parts):
            continue
        scene = p.parts[1]
        out = BASE / scene / Path(*p.parts[3:])
        out.parent.mkdir(parents=True, exist_ok=True)
        with tar.extractfile(member) as source, out.open('xb') as target:
            shutil.copyfileobj(source, target)
        counts[scene] += 1
for scene in SCENES:
    root = BASE / scene
    obj = list(root.rglob('*.obj'))
    if len(obj) != 1:
        raise ValueError(f'{scene}: expected one OBJ, got {len(obj)}')
    mesh = trimesh.load(str(obj[0]), force='scene', process=False)
    if not mesh.geometry:
        raise ValueError(f'{scene}: empty mesh')
    glb = root / f'{scene}_raw.glb'
    mesh.export(str(glb))
    if not glb.is_file() or not glb.stat().st_size:
        raise ValueError(f'{scene}: empty GLB')
    result = {'scene': scene, 'peer_split': 'validation', 'source_files': counts[scene],
              'glb_bytes': glb.stat().st_size, 'bounds': mesh.bounds.tolist(),
              'note': 'Provisional unrotated conversion. Visual and action checks required.'}
    (root / 'conversion_audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
