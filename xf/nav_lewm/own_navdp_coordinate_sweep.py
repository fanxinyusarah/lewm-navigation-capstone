"""Visualize explicitly provisional camera-axis hypotheses on train pairs only."""
import json
import os
import itertools
from pathlib import Path
import habitat_sim
import magnum as mn
from habitat_sim.utils.common import quat_from_coeffs
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.spatial.transform import Rotation

base = Path('/scratch/xf810/lewm_runs/diagnostics/own_calibration_pairs_23092699')
manifest = json.loads((base / 'manifest.json').read_text())
train = manifest['scenes']['train']
assert train['scene'] == '5q7pvUzZiYa'
mesh = '/scratch/xf810/lewm_data/own_calibration_mesh_20261114/5q7pvUzZiYa/5q7pvUzZiYa_raw.glb'
out = Path(os.environ['CALIBRATION_OUTPUT'])
out.mkdir(parents=True, exist_ok=False)
cfg = habitat_sim.SimulatorConfiguration()
cfg.scene_id = mesh
sensor = habitat_sim.CameraSensorSpec()
sensor.uuid = 'rgb'
sensor.sensor_type = habitat_sim.SensorType.COLOR
sensor.resolution = [270, 480]
sensor.position = [0., 0., 0.]
sensor.hfov = mn.Deg(68.0)
agent = habitat_sim.agent.AgentConfiguration()
agent.sensor_specifications = [sensor]
axes = {}
for degrees in (0, 90, 180, 270):
    r=np.radians(degrees); rot=np.array([[np.cos(r),-np.sin(r)],[np.sin(r),np.cos(r)]])
    for mirror in (False, True):
        M=rot @ (np.diag([1.,-1.]) if mirror else np.eye(2))
        for pitch in (-45., -30., -15.):
            axes[f'world_{degrees}_mirror_{int(mirror)}_pitch_{int(pitch)}']=(M,pitch)
items = train['samples']
indices = [0, 8]

records=[]
with habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent])) as sim:
    for row, idx in enumerate(indices):
        canvas = Image.new('RGB', (5*320, 5*210), 'white')
        draw = ImageDraw.Draw(canvas)
        s=items[idx]
        reference=Image.open(base/'train'/train['scene']/s['image']).convert('RGB').resize((320,180))
        canvas.paste(reference, (0,0))
        draw.text((4,183),f'reference sample {idx}',fill='black')
        T=np.asarray(s['camera_matrix_raw'], dtype=float)
        for col,(name,(M,pitch)) in enumerate(axes.items(),start=1):
            ext=np.asarray(s['camera_extrinsic_raw'],dtype=float)
            base_rot=T[:3,:3] @ np.linalg.inv(ext[:3,:3])
            fwd=base_rot[:2,1]
            fwd=M @ fwd
            h=np.arctan2(-fwd[0],-fwd[1])
            R=Rotation.from_euler('y',h).as_matrix() @ Rotation.from_euler('x',pitch,degrees=True).as_matrix()
            if not np.allclose(R.T@R, np.eye(3), atol=1e-4) or np.linalg.det(R)<0.99:
                raise ValueError('invalid candidate rotation')
            state=habitat_sim.agent.AgentState()
            xz=M @ T[:2,3]
            state.position=np.array([xz[0], T[2,3], xz[1]])
            state.rotation=quat_from_coeffs(Rotation.from_matrix(R).as_quat())
            sim.get_agent(0).set_state(state)
            rgb=np.asarray(sim.get_sensor_observations()['rgb'])[...,:3]
            im=Image.fromarray(rgb).resize((320,180))
            canvas.paste(im,((col%5)*320,(col//5)*210))
            draw.text(((col%5)*320+4,(col//5)*210+183),name,fill='black')
            records.append({'sample':idx,'hypothesis':name,'rgb_std':float(rgb.std())})
        canvas.save(out / f'train_pose_grid_{idx}.png')
(out/'manifest.json').write_text(json.dumps({'scene':train['scene'],'records':records,
  'note':'Train-only 8 planar world transforms and 3 pitch hypotheses. Habitat Y is NavDP Z. 68 degree FOV. No validation data used; provisional, not calibrated.'},indent=2)+'\n')
print('saved',out,flush=True)
