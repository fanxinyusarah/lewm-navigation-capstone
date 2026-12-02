"""Replay archived tasks with short strides from the first move and RGB-D stopping."""

import argparse
import json
import math
import os
from pathlib import Path

import cv2

from eval_visual_stop import record_episode
from local_goal_geometry import GoalMatcher
from navigation_controls import BASE_CHECKPOINT, STEP_LIMIT, STOP_RADIUS
from run_navigation_controls import Encoder, LeWMPlanner, Simulator


def collect(args):
    scene = os.environ['VALIDATION_SCENE']
    archive = json.loads(args.archive.read_text())
    if (archive['scene'] != scene or archive['base_checkpoint'] != BASE_CHECKPOINT
            or len(archive['episodes']) != 100 or os.environ.get('NAV_GEOMETRY_DEPTH') != '1'
            or os.environ.get('NAV_TRAIN_MESH')):
        raise ValueError('Expected the archived held-out tasks and RGB-D input')
    cv2.setNumThreads(2)
    encoder = Encoder()
    planner = LeWMPlanner(encoder)
    records = []
    with Simulator(args.bridge) as sim:
        for i, archived in enumerate(archive['episodes'][:args.episodes]):
            previous = archived['original_stride'] if 'original_stride' in archived else archived
            estimates, matcher = [], None

            def observe(observation, goal):
                nonlocal matcher
                if matcher is None:
                    matcher = GoalMatcher(goal)
                estimates.append(matcher.sift_pose(sim, observation))

            # Every finite similarity crosses this threshold at the first observation.
            row, _ = record_episode(sim, encoder, planner, i, -math.inf, on_observation=observe)
            if any(row[key] != previous[key] for key in (
                    'episode', 'start_position', 'goal_position', 'initial_distance_m',
                    'history_hashes', 'goal_hash')):
                raise ValueError(f'Archived and replayed task differ at index {i}')
            steps = row['steps']
            if (row['first_switch']['decision'] != 0 or len(estimates) != STEP_LIMIT + 1
                    or len(steps) != STEP_LIMIT
                    or any(step['command_distance_m'] not in (.10, .12) for step in steps)):
                raise ValueError(f'Invalid always-short route at index {i}')
            if 'policies' in archived:
                earlier = archived['policies']['always_short']['steps']
                first_arrival = next((j for j, step in enumerate(steps, 1)
                                      if step['euclidean_distance_m'] < STOP_RADIUS), None)
                archived_arrival = len(earlier) if earlier[-1]['euclidean_distance_m'] < STOP_RADIUS else None
                if steps[:len(earlier)] != earlier or first_arrival != archived_arrival:
                    raise ValueError(f'Always-short trajectory differs from the earlier run at index {i}')
            row['pnp_m'] = estimates
            records.append(row)
            if len(records) % 5 == 0 or len(records) == args.episodes:
                print(scene, 'recorded', len(records), '/', args.episodes, flush=True)
    with args.output.open('x') as handle:
        json.dump({'scene': scene, 'base_checkpoint': BASE_CHECKPOINT,
                   'stride_gate': archive.get('stride_gate', archive.get('gate')),
                   'episodes': records}, handle, separators=(',', ':'), allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bridge', 'archive', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--episodes', type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 100 or args.output.exists():
        parser.error('Expected 1 to 100 tasks and an unused output path')
    collect(args)
