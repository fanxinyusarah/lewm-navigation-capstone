"""Run the frozen stride and RGB-D STOP comparison in additional Habitat scenes."""

import argparse
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from eval_visual_stop import record_episode
from local_goal_geometry import GoalMatcher, decode_depth, gray
from navigation_controls import BASE_CHECKPOINT
from run_navigation_controls import Encoder, LeWMPlanner, Simulator, generate_task
from summarize_stride_stop import RADIUS, assess


def check_scene(sim, task):
    initial, path, turns = task
    # Generated tasks already require forward motion during setup and goal generation.
    for scene_state, turn in zip(initial[1:] + path, (0, 0) + turns):
        forward, _, yaw = scene_state['realized_forward_left_yaw']
        if forward <= .16 or not math.isclose(yaw, turn * math.pi / 18, abs_tol=1e-4):
            raise ValueError('Rendered task does not reproduce the commanded yaw or forward motion')
    state = sim.request('restore', name='start')
    image = gray(state)
    goal = gray(path[-1])
    depth = decode_depth(sim.request('observe_depth'), state)
    if image.min() == image.max() or goal.min() == goal.max():
        raise ValueError('The scene rendered a constant image')
    return {'start_rgb_std': float(image.std()), 'goal_rgb_std': float(goal.std()),
            'start_depth_valid_fraction': float(np.count_nonzero(depth) / depth.size)}


def run(args):
    cv2.setNumThreads(2)
    scene = os.environ['VALIDATION_SCENE']
    gate = torch.load(args.stride_gate, map_location='cpu', weights_only=True)
    geometry = json.loads(args.calibration.read_text())
    if (os.environ.get('NAV_ADDITIONAL_VALIDATION') != '1' or os.environ.get('NAV_GEOMETRY_DEPTH') != '1'
            or os.environ.get('NAV_TRAIN_MESH') or gate['base_checkpoint'] != BASE_CHECKPOINT
            or geometry['base_checkpoint'] != BASE_CHECKPOINT or geometry['stride_gate'] != str(args.stride_gate)
            or scene in gate['training_scenes'] or scene in geometry['training_scenes']
            or scene in ('JF19kD82Mey', 'jtcxE69GiFV')):
        raise ValueError('Expected additional held-out scene and unchanged model and thresholds')
    encoder = Encoder()
    planner = LeWMPlanner(encoder)
    records, values = [], []
    with Simulator(args.bridge) as sim:
        for index in range(args.episodes):
            task = generate_task(sim, index)
            if index == 0:
                scene_checks = check_scene(sim, task)
                print(scene, 'camera and motion checks', scene_checks, flush=True)
            episode = {}
            summary_row = {}
            for name, gate_threshold in (('original_stride', None),
                                         ('visual_stride', gate['calibration']['latent']['threshold'])):
                matcher, estimates = None, []

                def observe(observation, goal):
                    nonlocal matcher
                    if matcher is None:
                        matcher = GoalMatcher(goal)
                    estimates.append(matcher.sift_pose(sim, observation))

                record, _ = record_episode(sim, encoder, planner, index, gate_threshold,
                                           on_observation=observe, task=task)
                distances = [record['initial_distance_m'], *(s['euclidean_distance_m'] for s in record['steps'])]
                if (len(estimates) != 21 or len(distances) != 21
                        or not all(math.isfinite(d) and d >= 0. for d in distances)
                        or any(v is not None and (not math.isfinite(v) or v < 0.) for v in estimates)):
                    raise ValueError('Invalid motion trace or range estimate')
                episode[name] = {**record, 'pnp_m': estimates}
                summary_row[name] = (distances, estimates)
            if any(episode['original_stride'][key] != episode['visual_stride'][key] for key in
                   ('episode', 'start_position', 'goal_position', 'initial_distance_m', 'history_hashes', 'goal_hash')):
                raise ValueError('Paired starts, rendered histories or goals differ')
            records.append(episode)
            values.append(summary_row)
            print(scene, 'recorded', index + 1, '/', args.episodes, flush=True)
    unique_starts = {tuple(item['original_stride']['start_position']) for item in records}
    if len(unique_starts) != args.episodes:
        raise ValueError('Repeated paired starts')
    threshold = -geometry['calibration']['depth_pnp_calibrated']['threshold']
    summary = {'scene': scene, 'camera_motion_smoke': scene_checks,
               'fixed_12cm': assess(values, RADIUS), 'conservative': assess(values, threshold),
               'note': 'Frozen visual-stride switch and RGB-D STOP on paired starts in a held-out scene. '
                       'The goal radius remains 0.12 m. Scores use the first STOP on each route.'}
    with args.output.open('x') as handle:
        json.dump({'scene': scene, 'base_checkpoint': BASE_CHECKPOINT, 'stride_gate': str(args.stride_gate),
                   'episodes': records}, handle, indent=2, allow_nan=False)
        handle.write('\n')
    with args.summary.open('x') as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bridge', 'stride-gate', 'calibration', 'output', 'summary'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--episodes', type=int, required=True)
    args = parser.parse_args()
    if args.episodes < 1 or args.output.exists() or args.summary.exists():
        parser.error('Expected positive episode count and new output paths')
    run(args)
