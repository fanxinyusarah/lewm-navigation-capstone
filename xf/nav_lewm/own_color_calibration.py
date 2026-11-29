"""Fit RGB affine map using training scene; evaluate once on held-out scene."""
import json, os
from pathlib import Path
import habitat_sim, magnum as mn, numpy as np
from habitat_sim.utils.common import quat_from_coeffs
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw
base=Path('/scratch/xf810/lewm_runs/diagnostics/own_calibration_pairs_23092699')
d=json.loads((base/'manifest.json').read_text());out=Path(os.environ['CALIBRATION_OUTPUT']);out.mkdir(parents=True,exist_ok=False)
def render(group):
 g=d['scenes'][group];scene=g['scene']
 path=(f'/scratch/xf810/lewm_data/own_calibration_mesh_20261114/{scene}/{scene}_raw.glb' if group=='train' else f'/scratch/xf810/lewm_data/mp3d_validation_provisional/{scene}/{scene}_raw.glb')
 cfg=habitat_sim.SimulatorConfiguration();cfg.scene_id=path
 sp=habitat_sim.CameraSensorSpec();sp.uuid='rgb';sp.sensor_type=habitat_sim.SensorType.COLOR;sp.resolution=[270,480];sp.position=[0.,0.,0.];sp.hfov=mn.Deg(68.)
 ag=habitat_sim.agent.AgentConfiguration();ag.sensor_specifications=[sp];M=np.diag([1.,-1.]);real=[];rendered=[]
 with habitat_sim.Simulator(habitat_sim.Configuration(cfg,[ag])) as sim:
  for s in g['samples']:
   T=np.asarray(s['camera_matrix_raw']); E=np.asarray(s['camera_extrinsic_raw']);Rbase=T[:3,:3]@np.linalg.inv(E[:3,:3]);f=M@Rbase[:2,1];h=np.arctan2(-f[0],-f[1]);pitch=np.degrees(np.arctan2(E[2,1],E[1,1]))-90.
   R=Rotation.from_euler('y',h).as_matrix()@Rotation.from_euler('x',pitch,degrees=True).as_matrix();st=habitat_sim.agent.AgentState();xz=M@T[:2,3];st.position=[xz[0],T[2,3],xz[1]];st.rotation=quat_from_coeffs(Rotation.from_matrix(R).as_quat());sim.get_agent(0).set_state(st)
   rendered.append(np.asarray(sim.get_sensor_observations()['rgb'])[...,:3].copy());real.append(np.asarray(Image.open(base/group/scene/s['image']).convert('RGB').resize((480,270))))
 return np.stack(real),np.stack(rendered)
y,x=render('train'); test_y,test_x=render('validation')
def fit(x,y):
 mask=(x.min(-1)>10)&(y.min(-1)>10); xs=x[mask][::10].astype(float);ys=y[mask][::10].astype(float)
 if len(xs)<100: raise ValueError('insufficient train pixels')
 coef=[]
 for c in range(3):coef.append(np.linalg.lstsq(np.column_stack((xs[:,c],np.ones(len(xs)))),ys[:,c],rcond=None)[0].tolist())
 return np.array(coef)
coef=fit(x,y)
def evaluate(a,b):
 pred=np.clip(b.astype(float)*coef[:,0]+coef[:,1],0,255);mask=(a.min(-1)>10)&(b.min(-1)>10)
 return {'pixels':int(mask.sum()),'raw_mae':float(np.abs(a.astype(float)-b)[mask].mean()),'corrected_mae':float(np.abs(a.astype(float)-pred)[mask].mean()),'raw_mean_rgb':b[mask].mean(0).tolist(),'real_mean_rgb':a[mask].mean(0).tolist()}
result={'coef_gain_bias_rgb':coef.tolist(),'train':evaluate(y,x),'heldout':evaluate(test_y,test_x),'note':'Train-fitted channelwise affine color; pixel mask excludes dark pixels in both real and render. Heldout scene not used for fitting. Provisional, not a learned encoder or geometry test.'}
(out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
canvas=Image.new('RGB',(960,3*205),'white');draw=ImageDraw.Draw(canvas)
for j,i in enumerate((0,8,16)):
 a=Image.fromarray(test_y[i]).resize((320,180));b=Image.fromarray(test_x[i]).resize((320,180));v=np.clip(test_x[i].astype(float)*coef[:,0]+coef[:,1],0,255).astype('uint8');c=Image.fromarray(v).resize((320,180))
 for z,im in enumerate((a,b,c)):canvas.paste(im,(z*320,j*205))
 draw.text((0,j*205+183),f'heldout {i}: reference | raw | corrected',fill='black')
canvas.save(out/'heldout_color_pairs.png')
