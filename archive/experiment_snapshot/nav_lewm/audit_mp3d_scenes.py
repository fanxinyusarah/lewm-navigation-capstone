import json
from pathlib import Path
import audit_mp3d_v01 as a
base=Path('/scratch/xf810/lewm_data/navdp_mp3d_v01_audit')
split=json.loads((base/'scene_split_54_7_7.json').read_text())
source=Path('/scratch/xf810/lewm_data/navdp_mp3d_v01full_d435i/vln_n1/traj_data/matterport3d_d435i')
a.OUT=base/'training_scene_audit'
a.OUT.mkdir(parents=True,exist_ok=True)
results=[]
for name in split['train'][:8]:
 item=a.inspect(source/f'{name}.tar.gz')
 results.append(item)
 print(name,'frames',item['frames'],'median_step_m',item['median_step_m'],flush=True)
(a.OUT/'audit_8_scenes.json').write_text(json.dumps(results,indent=2)+'\n')
print('Audited eight training scenes; no validation/test data used.')
