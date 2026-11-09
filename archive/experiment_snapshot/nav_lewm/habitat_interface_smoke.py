"""Verify Habitat renders and executes a short test-scene motion command.

This checks a public test scene and never evaluates project-model navigation.
"""
import json
from pathlib import Path
import habitat_sim
import magnum as mn
import numpy as np
from PIL import Image

root = Path('/scratch/xf810/lewm_data/habitat_planning_smoke')
scene = root / 'apartment_1.glb'
mesh = root / 'apartment_1.navmesh'
if not scene.is_file() or not mesh.is_file():
    raise FileNotFoundError('Habitat test assets missing')
out = root / 'interface_smoke.json'
if out.exists(): raise FileExistsError(out)
backend = habitat_sim.SimulatorConfiguration()
backend.scene_id = str(scene)
backend.enable_physics = False
camera = habitat_sim.CameraSensorSpec()
camera.uuid = 'rgb'
camera.sensor_type = habitat_sim.SensorType.COLOR
camera.resolution = [270, 480]
camera.position = mn.Vector3(0.0, 0.5, 0.0)
agent = habitat_sim.agent.AgentConfiguration()
agent.sensor_specifications = [camera]
agent.action_space = {
    'move_forward': habitat_sim.agent.ActionSpec('move_forward', habitat_sim.agent.ActuationSpec(amount=0.2)),
    'turn_left': habitat_sim.agent.ActionSpec('turn_left', habitat_sim.agent.ActuationSpec(amount=10.0)),
}
with habitat_sim.Simulator(habitat_sim.Configuration(backend, [agent])) as sim:
    if not sim.pathfinder.load_nav_mesh(str(mesh)):
        raise RuntimeError('failed to load test navmesh')
    sim.pathfinder.seed(42)
    point = sim.pathfinder.get_random_navigable_point()
    if not np.isfinite(point).all(): raise RuntimeError('no navigable start')
    state = habitat_sim.agent.AgentState()
    state.position = point
    sim.get_agent(0).set_state(state)
    before = sim.get_sensor_observations()['rgb'][..., :3]
    p0 = np.asarray(sim.get_agent(0).get_state().position).copy()
    moved = sim.step('move_forward')['rgb'][..., :3]
    p1 = np.asarray(sim.get_agent(0).get_state().position).copy()
    rotated = sim.step('turn_left')['rgb'][..., :3]
    if before.shape != (270, 480, 3) or not np.isfinite(p1).all():
        raise RuntimeError('invalid observations')
    Image.fromarray(before).save(root / 'frame_start.png')
    Image.fromarray(moved).save(root / 'frame_after_forward.png')
    Image.fromarray(rotated).save(root / 'frame_after_turn.png')
    result = {'scene': str(scene), 'scene_kind': 'official Habitat smoke scene, not MP3D',
              'start': p0.tolist(), 'after_move': p1.tolist(),
              'executed_displacement_m': float(np.linalg.norm(p1-p0)),
              'image_shape': list(before.shape), 'goal_planning_evaluated': False}
    out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)
