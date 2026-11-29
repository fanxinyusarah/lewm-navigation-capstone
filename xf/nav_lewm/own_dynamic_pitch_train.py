"""Train-only camera pitch evaluation with same-pose and unrelated-pose controls."""
import json, os
from pathlib import Path
import habitat_sim
import magnum as mn
from habitat_sim.utils.common import quat_from_coeffs
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

base=Path('/scratch/xf810/lewm_runs/diagnostics/own_calibration_pairs_23092699')
d=json.loads((base/'manifest.json').read_text()); g=d['scenes']['train']; scene=g['scene']
assert scene=='5q7pvUzZiYa'
out=Path(os.environ['CALIBRATION_OUTPUT']); out.mkdir(parents=True,exist_ok=False)
cfg=habitat_sim.SimulatorConfiguration(); cfg.scene_id=f'/scratch/xf810/lewm_data/own_calibration_mesh_20261114/{scene}/{scene}_raw.glb'
spec=habitat_sim.CameraSensorSpec(); spec.uuid='rgb'; spec.sensor_type=habitat_sim.SensorType.COLOR; spec.resolution=[270,480]; spec.position=[0.,0.,0.]; spec.hfov=mn.Deg(68.)
ag=habitat_sim.agent.AgentConfiguration();ag.sensor_specifications=[spec]
def gray(im): return np.asarray(im.convert('L').resize((64,36)),dtype=np.float64).reshape(-1)
def corr(a,b):
 a=a-a.mean();b=b-b.mean();return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9))
records=[]; rows=[]; M=np.diag([1.,-1.]); samples=g['samples']; refs=[Image.open(base/'train'/scene/s['image']).convert('RGB') for s in samples]
with habitat_sim.Simulator(habitat_sim.Configuration(cfg,[ag])) as sim:
 for run in (0,):
  for i,(s,ref) in enumerate(zip(samples,refs)):
   T=np.asarray(s['camera_matrix_raw']); ext=np.asarray(s['camera_extrinsic_raw']); pitch=90.-np.degrees(np.arctan2(ext[2,1],ext[1,1])); Rbase=T[:3,:3]@np.linalg.inv(ext[:3,:3]); f=M@Rbase[:2,1];h=np.arctan2(-f[0],-f[1]);R=Rotation.from_euler('y',h).as_matrix()@Rotation.from_euler('x',pitch,degrees=True).as_matrix()
   state=habitat_sim.agent.AgentState();xz=M@T[:2,3];state.position=np.array([xz[0],T[2,3],xz[1]]);state.rotation=quat_from_coeffs(Rotation.from_matrix(R).as_quat());sim.get_agent(0).set_state(state)
   raw=np.asarray(sim.get_sensor_observations()['rgb'])[...,:3]; img=Image.fromarray(raw); other=(i+8)%len(refs)
   records.append({'pitch':pitch,'sample':i,'trajectory':s['trajectory'],'same_corr':corr(gray(img),gray(ref)),'other_corr':corr(gray(img),gray(refs[other]))})
   if i in (0,8,16): rows.append((pitch,i,ref.resize((320,180)),img.resize((320,180))))
for trajectory in sorted({r['trajectory'] for r in records}):
 a=[r for r in records if r['trajectory']==trajectory]; print(json.dumps({'trajectory':trajectory,'pitch':a[0]['pitch'],'n':len(a),'same_median':float(np.median([x['same_corr'] for x in a])),'other_median':float(np.median([x['other_corr'] for x in a])),'fraction_same_higher':float(np.mean([x['same_corr']>x['other_corr'] for x in a]))}),flush=True)
canvas=Image.new('RGB',(640, len(rows)*205),'white');draw=ImageDraw.Draw(canvas)
for j,(p,i,a,b) in enumerate(rows):
 canvas.paste(a,(0,j*205));canvas.paste(b,(320,j*205));draw.text((2,j*205+182),f'reference {i} | pitch {p}',fill='black')
canvas.save(out/'training_pitch_pairs.png'); (out/'results.json').write_text(json.dumps({'scene':scene,'map':'x,-y','hfov':68,'records':records,'note':'Train-only test: per-frame pitch = 90 degrees minus extrinsic X angle; unrelated frame index +8. Exploratory, no validation used.'},indent=2)+'\n')
