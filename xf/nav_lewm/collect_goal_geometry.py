"""Collect matched RGB/RGB-D signals on fixed navigation routes."""

import argparse
import json
import math
import os
from pathlib import Path

import cv2
import torch

from eval_visual_stop import record_episode
from local_goal_geometry import GoalMatcher
from navigation_controls import BASE_CHECKPOINT
from run_navigation_controls import Encoder, LeWMPlanner, Simulator, digest, distance, generate_task, pixels


def recorded_geometry(sim, reference, baseline=None):
    initial, path, _ = generate_task(sim, reference['episode'])
    goal = path[-1]
    if (initial[-1]['position'] != reference['start_position'] or goal['position'] != reference['goal_position']
            or [digest(pixels(x)) for x in initial] != reference['history_hashes']
            or digest(pixels(goal)) != reference['goal_hash']):
        raise ValueError('RGB-D sensor setup changed an archived task')
    observation = sim.request('restore', name='start')
    probe = GoalMatcher(goal)

    def measure(state, index):
        if baseline is None:
            return probe.measure(sim, state)
        signal = baseline['signals'][index]
        matches = round(math.expm1(signal['rgb'][9]))
        try_orb = signal['pnp_m'] is None and matches >= 12
        fallback = probe.orb_pose(sim, state, matches) if try_orb else None
        return {'pnp_m': signal['pnp_m'], 'orb_pnp_m': fallback, 'fallback_attempted': try_orb}

    if baseline is not None and (any(baseline[key] != reference[key] for key in
                                     ('episode', 'start_position', 'goal_position', 'goal_hash'))
                                 or len(baseline['signals']) != len(reference['steps']) + 1):
        raise ValueError('Fallback baseline differs from the archived task')
    signals = [measure(observation, 0)]
    distances = [distance(observation, goal)]
    for step in reference['steps']:
        observation = sim.step((step['command_distance_m'], step['turn']))
        if (observation['position'] != step['position']
                or observation['realized_forward_left_yaw'] != step['realized_action']
                or distance(observation, goal) != step['euclidean_distance_m']):
            raise ValueError('Geometry replay diverged from the archived visual-stride route')
        signals.append(measure(observation, len(signals)))
        distances.append(step['euclidean_distance_m'])
    return {'episode': reference['episode'], 'goal_hash': reference['goal_hash'],
            'start_position': reference['start_position'], 'goal_position': reference['goal_position'],
            'signals': signals, 'distances': distances}


@torch.inference_mode()
def training_geometry(sim, encoder, planner, index, threshold):
    signals = []
    probe = None

    def add_geometry(observation, goal):
        nonlocal probe
        if probe is None:
            probe = GoalMatcher(goal)
        signals.append(probe.measure(sim, observation))

    row, _ = record_episode(sim, encoder, planner, index, threshold, on_observation=add_geometry)
    return {'episode': index, 'start_position': row['start_position'], 'goal_position': row['goal_position'],
            'goal_hash': row['goal_hash'], 'signals': signals,
            'distances': [row['initial_distance_m'], *(s['euclidean_distance_m'] for s in row['steps'])]}


def run(args):
    cv2.setNumThreads(2)
    scene = os.environ['VALIDATION_SCENE']
    collection = args.archive is None
    gate = torch.load(args.stride_gate, weights_only=True, map_location='cpu')
    if (gate['base_checkpoint'] != BASE_CHECKPOINT or collection != (scene in gate['training_scenes'])
            or collection != bool(os.environ.get('NAV_TRAIN_MESH'))
            or os.environ.get('NAV_GEOMETRY_DEPTH') != '1'):
        raise ValueError('Incorrect scene, data split or sensor configuration')
    if collection:
        encoder = Encoder()
        planner = LeWMPlanner(encoder)
    else:
        archive = json.loads(args.archive.read_text())
        if (archive['scene'] != scene or archive['base_checkpoint'] != BASE_CHECKPOINT
                or archive['stride_gate'] != str(args.stride_gate) or len(archive['episodes']) < args.episodes):
            raise ValueError('Geometry archive and evaluation metadata differ')
    baseline_rows = None
    if args.fallback_baseline is not None:
        baseline = json.loads(args.fallback_baseline.read_text())
        if (baseline['scene'] != scene or baseline['base_checkpoint'] != BASE_CHECKPOINT
                or baseline['stride_gate'] != str(args.stride_gate) or len(baseline['episodes']) < args.episodes):
            raise ValueError('Fallback geometry baseline metadata differs')
        baseline_rows = baseline['episodes']
    rows = []
    with Simulator(args.bridge) as sim:
        for index in range(args.episodes):
            if collection:
                row = training_geometry(sim, encoder, planner, index, gate['calibration']['latent']['threshold'])
            else:
                prior = baseline_rows[index] if baseline_rows is not None else None
                row = recorded_geometry(sim, archive['episodes'][index], prior)
            if len(row['signals']) != 21 or len(row['distances']) != 21:
                raise ValueError('Missing geometry decision state')
            rows.append(row)
            if (index + 1) % 5 == 0 or index + 1 == args.episodes:
                print(scene, 'geometry', index + 1, '/', args.episodes, flush=True)
    with args.output.open('x') as handle:
        json.dump({'scene': scene, 'base_checkpoint': BASE_CHECKPOINT, 'stride_gate': str(args.stride_gate),
                   'episodes': rows}, handle, indent=2, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bridge', type=Path, required=True)
    parser.add_argument('--stride-gate', type=Path, required=True)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--fallback-baseline', type=Path,
                        help='Test ORB PnP only where archived SIFT PnP failed and 12 ORB matches exist')
    parser.add_argument('--episodes', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.episodes < 1 or args.output.exists() or (args.fallback_baseline is not None and args.archive is None):
        parser.error('Expected positive episode count and new output')
    run(args)
