"""Sample validation scene renderings to inspect provisional geometry."""
import json
import os
from pathlib import Path
import habitat_sim
import magnum as mn
import numpy as np
from PIL import Image, ImageDraw

scene=os.environ['VALIDATION_SCENE']
if scene not in {'ARNzJeq3xxb','EU6Fwq7SyZv'}: raise ValueError('not approved validation scene')
root=Path('/scratch/xf810/lewm_data/peer_validation_provisional')/scene
out=root/'validation_raw_gallery.png'; metadata=root/'validation_raw_gallery.json'
if out.exists() or metadata.exists(): raise FileExistsError(out)
cfg=habitat_sim.SimulatorConfiguration(); cfg.scene_id=str(root/f'{scene}_raw.glb')
sensor=habitat_sim.CameraSensorSpec(); sensor.uuid='rgb'; sensor.sensor_type=habitat_sim.SensorType.COLOR
sensor.resolution=[270,480]; sensor.position=mn.Vector3(0.,.5,0.)
agent=habitat_sim.agent.AgentConfiguration(); agent.sensor_specifications=[sensor]
canvas=Image.new('RGB',(480*3,300*4),'white'); draw=ImageDraw.Draw(canvas); positions=[]
with habitat_sim.Simulator(habitat_sim.Configuration(cfg,[agent])) as sim:
    if not sim.pathfinder.load_nav_mesh(str(root/f'{scene}_raw.navmesh')): raise RuntimeError('navmesh unavailable')
    sim.pathfinder.seed(43)
    for i in range(12):
        state=habitat_sim.agent.AgentState(); state.position=sim.pathfinder.get_random_navigable_point()
        if not np.isfinite(state.position).all(): raise ValueError('invalid point')
        sim.get_agent(0).set_state(state)
        rgb=sim.get_sensor_observations()['rgb'][...,:3]
        x,y=(i%3)*480,(i//3)*300
        canvas.paste(Image.fromarray(rgb),(x,y)); draw.text((x+5,y+275),f'view {i}',fill='black')
        positions.append(np.asarray(state.position).tolist())
canvas.save(out); metadata.write_text(json.dumps({'positions':positions,'note':'No guarantee of correct geometry or camera alignment.'},indent=2)+'\n')
print('gallery',out,flush=True)
