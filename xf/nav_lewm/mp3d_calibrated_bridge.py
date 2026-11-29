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
import zlib
from pathlib import Path

import habitat_sim
from habitat_sim.utils.common import quat_rotate_vector
import magnum as mn
import numpy as np
from PIL import Image

SCENE = os.environ['VALIDATION_SCENE']
ROOT = Path('/scratch/xf810/lewm_data/mp3d_validation_provisional') / SCENE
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
    training_mesh = os.environ.get('NAV_TRAIN_MESH')
    extra_validation = os.environ.get('NAV_ADDITIONAL_VALIDATION') == '1'
    if training_mesh or extra_validation:
        split_path = '/scratch/xf810/lewm_data/navdp_mp3d_v01_audit/scene_split_54_7_7.json'
        with open(split_path) as handle:
            split = json.load(handle)
    if training_mesh:
        if SCENE not in split['train'] or SCENE in split['val'] or SCENE in split['test']:
            raise ValueError('Candidate collection requires a training scene')
        mesh = Path(training_mesh)
        if mesh.parent.name != SCENE or not mesh.is_file():
            raise ValueError('Training scene mesh does not match the scene ID')
        navmesh = mesh.with_suffix('.navmesh')
    else:
        if extra_validation:
            if SCENE not in split['val'] or SCENE in split['train'] or SCENE in split['test']:
                raise ValueError('The additional scene must belong exclusively to validation')
        elif SCENE not in {'JF19kD82Mey', 'jtcxE69GiFV'}:
            raise ValueError('Invalid validation scene')
        mesh = ROOT / f'{SCENE}_raw.glb'
        navmesh = ROOT / f'{SCENE}_raw.navmesh'
    backend = habitat_sim.SimulatorConfiguration()
    backend.scene_id = str(mesh)
    backend.enable_physics = False
    sensor = habitat_sim.CameraSensorSpec()
    sensor.uuid = 'rgb'
    sensor.sensor_type = habitat_sim.SensorType.COLOR
    sensor.resolution = [270, 480]
    sensor.position = mn.Vector3(0., 0.72726566, 0.)
    sensor.orientation = mn.Vector3(np.radians(-30.), 0., 0.)
    sensor.hfov = mn.Deg(68.)
    agent = habitat_sim.agent.AgentConfiguration()
    agent.sensor_specifications = [sensor]
    if os.environ.get('NAV_GEOMETRY_DEPTH') == '1':
        depth_sensor = habitat_sim.CameraSensorSpec()
        depth_sensor.uuid = 'depth'
        depth_sensor.sensor_type = habitat_sim.SensorType.DEPTH
        depth_sensor.resolution = sensor.resolution
        depth_sensor.position = sensor.position
        depth_sensor.orientation = sensor.orientation
        depth_sensor.hfov = sensor.hfov
        agent.sensor_specifications = [sensor, depth_sensor]
    agent.action_space = {
        'forward': habitat_sim.agent.ActionSpec('move_forward', habitat_sim.agent.ActuationSpec(amount=0.2)),
        'left': habitat_sim.agent.ActionSpec('turn_left', habitat_sim.agent.ActuationSpec(amount=10.)),
        'right': habitat_sim.agent.ActionSpec('turn_right', habitat_sim.agent.ActuationSpec(amount=10.)),
    }
    with habitat_sim.Simulator(habitat_sim.Configuration(backend, [agent])) as sim:
        if navmesh.is_file():
            if not sim.pathfinder.load_nav_mesh(str(navmesh)):
                raise RuntimeError('Unable to load the scene navigation mesh')
        elif training_mesh:
            settings = habitat_sim.NavMeshSettings()
            settings.set_defaults()
            if not sim.recompute_navmesh(sim.pathfinder, settings):
                raise RuntimeError('Unable to build the training scene navigation mesh')
        else:
            raise RuntimeError('Validation navigation mesh unavailable')
        sim.pathfinder.seed(42)
        state = habitat_sim.agent.AgentState()
        state.position = sim.pathfinder.get_random_navigable_point()
        sim.get_agent(0).set_state(state)
        snapshots = {}

        def pose():
            state = sim.get_agent(0).get_state()
            return {'position': np.asarray(state.position).tolist(), 'forward': forward(state).tolist()}

        def observation():
            pixels = sim.get_sensor_observations()['rgb'][..., :3].astype(np.float32)
            gain = np.array([2.127022850926474, 2.0653760085404884, 2.0048456999582274])
            bias = np.array([21.987146691791892, 25.410777916105705, 25.294782319331762])
            pixels = np.clip(pixels * gain + bias, 0, 255).astype(np.uint8)
            buf = io.BytesIO()
            Image.fromarray(pixels).save(buf, format='PNG')
            return {'rgb_png_base64': base64.b64encode(buf.getvalue()).decode('ascii'), **pose()}

        def depth_observation():
            depth = np.asarray(sim.get_sensor_observations()['depth']).squeeze()
            if depth.shape != (270, 480):
                raise ValueError('Unexpected depth resolution')
            valid = np.isfinite(depth) & (depth > 0.) & (depth < 65.)
            millimetres = np.rint(np.where(valid, depth, 0.) * 1000.).astype('<u2')
            payload = base64.b64encode(zlib.compress(millimetres.tobytes(), level=1)).decode('ascii')
            return {'depth_mm_base64': payload, **pose()}

        def move(turn, distance, act):
            if not (-1.5 <= turn <= 1.5) or not (0.1 <= distance <= 0.3):
                raise ValueError('turn or forward distance outside pilot range')
            controls = sim.get_agent(0).agent_config.action_space
            if turn:
                name = 'left' if turn > 0 else 'right'
                controls[name].actuation.amount = abs(turn) * 10.
                act(name)
            controls['forward'].actuation.amount = distance
            act('forward')

        def candidate_endpoints(sequences, render):
            expected_horizon = {36: 4, 21: 1}.get(len(sequences))
            if expected_horizon is None or any(len(sequence) != expected_horizon for sequence in sequences):
                raise ValueError('Expected 36 four-step or 21 one-step candidates')
            controlled_agent = sim.get_agent(0)
            start = controlled_agent.get_state()
            before = pose()
            endpoints = []
            try:
                # Physics is disabled. Agent.act applies the same navmesh-filtered actions
                # as Simulator.step without rendering intermediate frames.
                for sequence in sequences:
                    controlled_agent.set_state(start)
                    for distance, turn in sequence:
                        move(float(turn), float(distance), controlled_agent.act)
                    endpoints.append(observation() if render else pose())
            finally:
                controlled_agent.set_state(start)
            if pose() != before:
                raise ValueError('candidate lookahead changed the current pose')
            return {'endpoints': endpoints}

        description = f'MP3D {SCENE} training scene' if training_mesh else f'MP3D {SCENE} validation scene, provisional pilot only'
        emit({'ready': True, 'scene': description, 'training_scene': bool(training_mesh)})
        for line in sys.stdin:
            try:
                command = json.loads(line)
                op = command['op']
                if op == 'observe':
                    result = observation()
                elif op == 'observe_depth':
                    result = depth_observation()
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
                elif op == 'candidate_endpoints':
                    result = candidate_endpoints(command['sequences'], command['render'])
                elif op == 'step':
                    turn = float(command['turn'])
                    distance = float(command.get('distance', 0.2))
                    start = sim.get_agent(0).get_state()
                    p0, f0 = np.asarray(start.position).copy(), forward(start)
                    move(turn, distance, sim.step)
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
