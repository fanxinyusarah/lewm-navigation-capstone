"""Measure simulator commands in a public smoke scene, not MP3D evaluation."""
import json
from pathlib import Path

import habitat_sim
from habitat_sim.utils.common import quat_rotate_vector
import magnum as mn
import numpy as np

root = Path('/scratch/xf810/lewm_data/habitat_planning_smoke')
output = root / 'motion_calibration.json'
if output.exists():
    raise FileExistsError(output)
backend = habitat_sim.SimulatorConfiguration()
backend.scene_id = str(root / 'apartment_1.glb')
backend.enable_physics = False
camera = habitat_sim.CameraSensorSpec()
camera.uuid = 'rgb'
camera.sensor_type = habitat_sim.SensorType.COLOR
camera.resolution = [270, 480]
camera.position = mn.Vector3(0., 0.5, 0.)
agent = habitat_sim.agent.AgentConfiguration()
agent.sensor_specifications = [camera]
agent.action_space = {
    'forward': habitat_sim.agent.ActionSpec('move_forward', habitat_sim.agent.ActuationSpec(amount=0.2)),
    'left': habitat_sim.agent.ActionSpec('turn_left', habitat_sim.agent.ActuationSpec(amount=10.)),
}

def forward(state):
    return np.asarray(quat_rotate_vector(state.rotation, np.array([0., 0., -1.])), dtype=np.float64)

observations = []
with habitat_sim.Simulator(habitat_sim.Configuration(backend, [agent])) as sim:
    if not sim.pathfinder.load_nav_mesh(str(root / 'apartment_1.navmesh')):
        raise RuntimeError('failed to load test navmesh')
    sim.pathfinder.seed(42)
    for _ in range(30):
        start = sim.pathfinder.get_random_navigable_point()
        if not np.isfinite(start).all():
            raise RuntimeError('invalid starting point')
        state = habitat_sim.agent.AgentState()
        state.position = start
        sim.get_agent(0).set_state(state)
        initial = sim.get_agent(0).get_state()
        p0, f0 = np.asarray(initial.position).copy(), forward(initial)
        sim.step('forward')
        p1 = np.asarray(sim.get_agent(0).get_state().position).copy()
        sim.step('left')
        f1 = forward(sim.get_agent(0).get_state())
        delta = p1 - p0
        # +Y points up; positive right-hand rotation around Y turns -Z toward -X.
        yaw = np.arctan2(np.cross(f0, f1)[1], np.dot(f0, f1))
        observations.append({'distance_m': float(np.linalg.norm(delta)),
                             'forward_component_m': float(np.dot(delta, f0)),
                             'turn_left_yaw_degrees_about_world_y': float(np.degrees(yaw))})
distances = np.array([x['distance_m'] for x in observations])
result = {'scene': 'official Habitat apartment_1 smoke scene, not MP3D',
          'command_forward_m': 0.2, 'command_left_degrees': 10., 'sample_count': len(observations),
          'distance_min_m': float(distances.min()), 'distance_median_m': float(np.median(distances)),
          'distance_max_m': float(distances.max()),
          'less_than_90_percent_command_fraction': float(np.mean(distances < 0.18)),
          'samples': observations,
          'note': 'Forward may be shortened or redirected by navmesh filtering; this does not calibrate MP3D camera/action axes or prove a particular collision.'}
output.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2), flush=True)
