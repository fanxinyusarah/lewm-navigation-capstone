"""Render and move in the official training-split MP3D example scene."""
import json
from pathlib import Path
import habitat_sim
import magnum as mn
import numpy as np
from PIL import Image

root = Path('/scratch/xf810/lewm_data/mp3d_official_example')
scene = '17DRP5sb8fy'
assets = root / 'train_example' / scene
output = root / 'train_example_render_smoke.json'
if output.exists():
    raise FileExistsError(output)
backend = habitat_sim.SimulatorConfiguration()
backend.scene_id = str(assets / f'{scene}.glb')
backend.enable_physics = False
camera = habitat_sim.CameraSensorSpec()
camera.uuid = 'rgb'
camera.sensor_type = habitat_sim.SensorType.COLOR
camera.resolution = [270, 480]
camera.position = mn.Vector3(0., .5, 0.)
agent = habitat_sim.agent.AgentConfiguration()
agent.sensor_specifications = [camera]
agent.action_space = {'forward': habitat_sim.agent.ActionSpec('move_forward', habitat_sim.agent.ActuationSpec(amount=.2))}
with habitat_sim.Simulator(habitat_sim.Configuration(backend, [agent])) as sim:
    if not sim.pathfinder.load_nav_mesh(str(assets / f'{scene}.navmesh')):
        raise RuntimeError('failed to load MP3D navmesh')
    sim.pathfinder.seed(42)
    state = habitat_sim.agent.AgentState()
    state.position = sim.pathfinder.get_random_navigable_point()
    if not np.isfinite(state.position).all():
        raise RuntimeError('invalid navigable point')
    sim.get_agent(0).set_state(state)
    img = sim.get_sensor_observations()['rgb'][..., :3]
    before = np.asarray(sim.get_agent(0).get_state().position).copy()
    sim.step('forward')
    after = np.asarray(sim.get_agent(0).get_state().position).copy()
    if img.shape != (270, 480, 3) or not np.isfinite(after).all():
        raise ValueError('invalid observation or position')
    Image.fromarray(img).save(root / 'train_example_frame.png')
    result = {'scene': scene, 'split': 'train (filename audit)', 'image_shape': list(img.shape),
              'requested_forward_m': .2, 'actual_displacement_m': float(np.linalg.norm(after-before)),
              'note': 'MP3D render and action interface test only; not a planning evaluation or coordinate calibration.'}
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
