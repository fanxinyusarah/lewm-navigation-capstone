"""Calibrate turn-and-forward commands in the official training example."""
import json
import os
from pathlib import Path

import habitat_sim
from habitat_sim.utils.common import quat_rotate_vector, quat_from_angle_axis
import magnum as mn
import numpy as np

scene=os.environ['VALIDATION_SCENE']
if scene not in {'JF19kD82Mey','jtcxE69GiFV'}: raise ValueError('invalid validation scene')
root=Path('/scratch/xf810/lewm_data/mp3d_validation_provisional')/scene
output = Path(os.environ['CALIBRATION_OUTPUT'])
if output.exists():
    raise FileExistsError(output)
backend = habitat_sim.SimulatorConfiguration()
backend.scene_id = str(root / f'{scene}_raw.glb')
backend.enable_physics = False
sensor = habitat_sim.CameraSensorSpec()
sensor.uuid = 'rgb'; sensor.sensor_type = habitat_sim.SensorType.COLOR
sensor.resolution = [270, 480]; sensor.position = mn.Vector3(0., 0.5, 0.)
agent = habitat_sim.agent.AgentConfiguration(); agent.sensor_specifications = [sensor]
agent.action_space = {
    'forward': habitat_sim.agent.ActionSpec('move_forward', habitat_sim.agent.ActuationSpec(amount=0.2)),
    'left': habitat_sim.agent.ActionSpec('turn_left', habitat_sim.agent.ActuationSpec(amount=10.)),
    'right': habitat_sim.agent.ActionSpec('turn_right', habitat_sim.agent.ActuationSpec(amount=10.)),
}

def heading(state):
    return np.asarray(quat_rotate_vector(state.rotation, np.array([0., 0., -1.])), dtype=float)

samples = []
with habitat_sim.Simulator(habitat_sim.Configuration(backend, [agent])) as sim:
    if not sim.pathfinder.load_nav_mesh(str(root / f'{scene}_raw.navmesh')):
        raise RuntimeError('navmesh unavailable')
    sim.pathfinder.seed(42)
    rng = np.random.default_rng(42)
    for index in range(100):
        position = sim.pathfinder.get_random_navigable_point()
        if not np.isfinite(position).all():
            raise ValueError('invalid position')
        yaw0 = float(rng.uniform(-np.pi, np.pi))
        for turn in (-1, 0, 1):
            state = habitat_sim.agent.AgentState(); state.position = position; state.rotation = quat_from_angle_axis(yaw0, np.array([0., 1., 0.]))
            sim.get_agent(0).set_state(state)
            initial = sim.get_agent(0).get_state()
            p0, f0 = np.asarray(initial.position).copy(), heading(initial)
            if turn:
                sim.step('left' if turn == 1 else 'right')
            sim.step('forward')
            final = sim.get_agent(0).get_state(); delta = np.asarray(final.position) - p0
            left = np.cross(np.array([0., 1., 0.]), f0)
            yaw = np.arctan2(np.cross(f0, heading(final))[1], np.dot(f0, heading(final)))
            samples.append({'index': index, 'turn': turn, 'forward': float(delta @ f0),
                            'left': float(delta @ left), 'yaw_deg': float(np.degrees(yaw)),
                            'distance_m': float(np.linalg.norm(delta))})
groups = {}
for turn in (-1, 0, 1):
    group = [x for x in samples if x['turn'] == turn]
    groups[str(turn)] = {'median_forward_m': float(np.median([x['forward'] for x in group])),
                         'median_left_m': float(np.median([x['left'] for x in group])),
                         'median_yaw_deg': float(np.median([x['yaw_deg'] for x in group])),
                         'shortened_fraction': float(np.mean([x['distance_m'] < .18 for x in group]))}
result = {'scene': scene, 'split': 'validation scene', 'groups': groups, 'samples': samples,
          'note': 'Random initial heading, simulator motion only; collision-sensitive, not proof of continuous-arc or time calibration.'}
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k:v for k,v in result.items() if k != 'samples'}, indent=2), flush=True)
