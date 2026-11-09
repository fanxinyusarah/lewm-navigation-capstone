"""Build an unrotated comparison GLB from the already extracted validation OBJ."""
import json
from pathlib import Path
import trimesh

root=Path('/scratch/xf810/lewm_data/mp3d_validation_provisional/Z6MFQCViBuw')
source=list(root.rglob('*.obj'))
if len(source)!=1: raise ValueError('expected one source OBJ')
out=root/'Z6MFQCViBuw_raw.glb'
if out.exists(): raise FileExistsError(out)
scene=trimesh.load(str(source[0]),force='scene',process=False)
scene.export(str(out))
check=trimesh.load(str(out),force='scene',process=False)
if not check.geometry: raise ValueError('empty scene')
result={'source_bounds':scene.bounds.tolist(),'exported_bounds':check.bounds.tolist(),
        'output':str(out),'bytes':out.stat().st_size,'note':'Unrotated comparison; not yet validated.'}
(root/'raw_conversion_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2),flush=True)
