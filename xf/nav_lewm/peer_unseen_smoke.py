"""Provisional Habitat load and navmesh test, not navigation evaluation."""
import json
import os
from pathlib import Path
import habitat_sim
import magnum as mn
import numpy as np
from PIL import Image

scene=os.environ['VALIDATION_SCENE']
if scene not in {'ARNzJeq3xxb','EU6Fwq7SyZv'}: raise ValueError('not approved validation scene')
root=Path('/scratch/xf810/lewm_data/peer_validation_provisional')/scene
out = root / 'habitat_raw_smoke.json'
if out.exists(): raise FileExistsError(out)
cfg = habitat_sim.SimulatorConfiguration()
cfg.scene_id = str(root/f'{scene}_raw.glb')
sensor = habitat_sim.CameraSensorSpec(); sensor.uuid='rgb'; sensor.sensor_type=habitat_sim.SensorType.COLOR
sensor.resolution=[270,480]; sensor.position=mn.Vector3(0., .5, 0.)
agent=habitat_sim.agent.AgentConfiguration(); agent.sensor_specifications=[sensor]
with habitat_sim.Simulator(habitat_sim.Configuration(cfg,[agent])) as sim:
    settings = habitat_sim.NavMeshSettings(); settings.set_defaults()
    if not sim.recompute_navmesh(sim.pathfinder, settings): raise RuntimeError('navmesh generation failed')
    sim.pathfinder.seed(42)
    state=habitat_sim.agent.AgentState(); state.position=sim.pathfinder.get_random_navigable_point()
    if not np.isfinite(state.position).all(): raise ValueError('invalid navigable point')
    sim.get_agent(0).set_state(state)
    pixels=sim.get_sensor_observations()['rgb'][...,:3]
    if pixels.shape != (270,480,3): raise ValueError('invalid image')
    Image.fromarray(pixels).save(root/'habitat_raw_frame.png')
    navmesh = root/f'{scene}_raw.navmesh'
    if not sim.pathfinder.save_nav_mesh(str(navmesh)): raise RuntimeError('navmesh save failed')
    result={'scene':scene,'split':'validation','image_shape':list(pixels.shape),
            'rgb_std':float(np.std(pixels)), 'agent_position':np.asarray(state.position).tolist(),
            'navigable_area':float(sim.pathfinder.navigable_area), 'navmesh':str(navmesh),
            'note':'Provisional load only. Requires visual verification of scale, orientation, textures, camera and geometry before use.'}
    out.write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2),flush=True)
