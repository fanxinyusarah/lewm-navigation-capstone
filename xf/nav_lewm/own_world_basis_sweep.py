"""Visualize explicitly provisional camera-axis hypotheses on train pairs only."""
import json
import os
import itertools
from pathlib import Path
import habitat_sim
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
agent = habitat_sim.agent.AgentConfiguration()
agent.sensor_specifications = [sensor]
axes = {}
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((-1., 1.), repeat=3):
        mat = np.eye(3)[:, perm] @ np.diag(signs)
        if np.linalg.det(mat) > 0.5:
            axes['p' + ''.join(map(str, perm)) + '_s' + ''.join('p' if x > 0 else 'm' for x in signs)] = mat
assert len(axes) == 24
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
        for col,(name,axis) in enumerate(axes.items(),start=1):
            camera_axis=np.eye(3)[:, (0,2,1)] @ np.diag([1.,-1.,1.])
            R=axis @ T[:3,:3] @ camera_axis
            if not np.allclose(R.T@R, np.eye(3), atol=1e-4) or np.linalg.det(R)<0.99:
                raise ValueError('invalid candidate rotation')
            state=habitat_sim.agent.AgentState()
            state.position=axis @ T[:3,3]
            state.rotation=quat_from_coeffs(Rotation.from_matrix(R).as_quat())
            sim.get_agent(0).set_state(state)
            rgb=np.asarray(sim.get_sensor_observations()['rgb'])[...,:3]
            im=Image.fromarray(rgb).resize((320,180))
            canvas.paste(im,((col%5)*320,(col//5)*210))
            draw.text(((col%5)*320+4,(col//5)*210+183),name,fill='black')
            records.append({'sample':idx,'hypothesis':name,'rgb_std':float(rgb.std())})
        canvas.save(out / f'train_pose_grid_{idx}.png')
(out/'manifest.json').write_text(json.dumps({'scene':train['scene'],'records':records,
  'note':'Provisional world basis sweep rotates both camera position and orientation about world origin. Fixed camera-axis guess. Training only, no validation data.'},indent=2)+'\n')
print('saved',out,flush=True)
