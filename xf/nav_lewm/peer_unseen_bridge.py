"""Line-oriented Habitat bridge for a local LeWM planning smoke test.

Runs in the Habitat Python environment; a separate model process communicates
via stdin/stdout. This hard-coded public apartment scene is infrastructure only,
not a Matterport3D navigation benchmark. Each candidate is an optional turn
followed by a forward command; actual pose changes must be logged.
"""
import base64
import io
import json
import os
import sys
from pathlib import Path

import habitat_sim
from habitat_sim.utils.common import quat_rotate_vector
import magnum as mn
import numpy as np
from PIL import Image

SCENE = os.environ['VALIDATION_SCENE']
if SCENE not in {'ARNzJeq3xxb','EU6Fwq7SyZv'}: raise ValueError('invalid validation scene')
ROOT = Path('/scratch/xf810/lewm_data/peer_validation_provisional') / SCENE
PREFIX = 'LEWM_BRIDGE:'


def forward(state):
    return np.asarray(quat_rotate_vector(state.rotation, np.array([0., 0., -1.])), dtype=float)


def relative_motion(p0, f0, p1, f1):
    delta = p1 - p0
    left = np.cross(np.array([0., 1., 0.]), f0)
    angle = np.arctan2(np.cross(f0, f1)[1], np.dot(f0, f1))
    return [float(np.dot(delta, f0)), float(np.dot(delta, left)), float(angle)]


def emit(value):
    print(PREFIX + json.dumps(value, allow_nan=False), flush=True)


def main():
    backend = habitat_sim.SimulatorConfiguration()
    backend.scene_id = str(ROOT / f'{SCENE}_raw.glb')
    backend.enable_physics = False
    sensor = habitat_sim.CameraSensorSpec()
    sensor.uuid = 'rgb'
    sensor.sensor_type = habitat_sim.SensorType.COLOR
    sensor.resolution = [270, 480]
    sensor.position = mn.Vector3(0., 0.5, 0.)
    agent = habitat_sim.agent.AgentConfiguration()
    agent.sensor_specifications = [sensor]
    agent.action_space = {
        'forward': habitat_sim.agent.ActionSpec('move_forward', habitat_sim.agent.ActuationSpec(amount=0.2)),
        'left': habitat_sim.agent.ActionSpec('turn_left', habitat_sim.agent.ActuationSpec(amount=10.)),
        'right': habitat_sim.agent.ActionSpec('turn_right', habitat_sim.agent.ActuationSpec(amount=10.)),
    }
    with habitat_sim.Simulator(habitat_sim.Configuration(backend, [agent])) as sim:
        if not sim.pathfinder.load_nav_mesh(str(ROOT / f'{SCENE}_raw.navmesh')):
            raise RuntimeError('navmesh unavailable')
        sim.pathfinder.seed(42)
        state = habitat_sim.agent.AgentState()
        state.position = sim.pathfinder.get_random_navigable_point()
        sim.get_agent(0).set_state(state)
        snapshots = {}

        def observation():
            pixels = sim.get_sensor_observations()['rgb'][..., :3]
            buf = io.BytesIO()
            Image.fromarray(pixels).save(buf, format='PNG')
            s = sim.get_agent(0).get_state()
            return {'rgb_png_base64': base64.b64encode(buf.getvalue()).decode('ascii'),
                    'position': np.asarray(s.position).tolist(), 'forward': forward(s).tolist()}

        emit({'ready': True, 'scene': f'MP3D {SCENE} validation scene, provisional pilot only'})
        for line in sys.stdin:
            try:
                command = json.loads(line)
                op = command['op']
                if op == 'observe':
                    result = observation()
                elif op == 'reset':
                    state = habitat_sim.agent.AgentState()
                    state.position = sim.pathfinder.get_random_navigable_point()
                    if not np.isfinite(state.position).all():
                        raise ValueError('invalid navigable point')
                    sim.get_agent(0).set_state(state)
                    snapshots.clear()
                    result = observation()
                elif op == 'save':
                    snapshots[command['name']] = sim.get_agent(0).get_state()
                    result = {'saved': command['name']}
                elif op == 'restore':
                    sim.get_agent(0).set_state(snapshots[command['name']])
                    result = observation()
                elif op == 'step':
                    turn = float(command['turn'])
                    distance = float(command.get('distance', 0.2))
                    if not (-1.5 <= turn <= 1.5) or not (0.1 <= distance <= 0.3):
                        raise ValueError('turn or forward distance outside pilot range')
                    start = sim.get_agent(0).get_state()
                    p0, f0 = np.asarray(start.position).copy(), forward(start)
                    if turn:
                        name = 'left' if turn > 0 else 'right'
                        sim.get_agent(0).agent_config.action_space[name].actuation.amount = abs(turn) * 10.
                        sim.step(name)
                    sim.get_agent(0).agent_config.action_space['forward'].actuation.amount = distance
                    sim.step('forward')
                    end = sim.get_agent(0).get_state()
                    result = observation()
                    result['realized_forward_left_yaw'] = relative_motion(p0, f0, np.asarray(end.position), forward(end))
                elif op == 'close':
                    emit({'ok': True, 'closed': True})
                    break
                else:
                    raise ValueError('unknown operation')
                emit({'ok': True, **result})
            except (KeyError, TypeError, ValueError) as exc:
                emit({'ok': False, 'error': str(exc)})


if __name__ == '__main__':
    main()
