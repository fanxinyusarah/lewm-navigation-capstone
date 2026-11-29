"""Record the fixed normal-stride counterpart to archived visual-stride RGB-D routes."""

import argparse
import json
import os
from pathlib import Path

import cv2

from eval_visual_stop import record_episode
from local_goal_geometry import GoalMatcher
from navigation_controls import BASE_CHECKPOINT, STOP_RADIUS
from run_navigation_controls import Encoder, LeWMPlanner, Simulator


def collect(args):
    scene = os.environ['VALIDATION_SCENE']
    archive = json.loads(args.archive.read_text())
    if (archive['scene'] != scene or archive['base_checkpoint'] != BASE_CHECKPOINT
            or len(archive['episodes']) != 100 or args.episodes > len(archive['episodes'])
            or os.environ.get('NAV_GEOMETRY_DEPTH') != '1' or os.environ.get('NAV_TRAIN_MESH')):
        raise ValueError('Expected original held-out tasks and current RGB-D input')
    cv2.setNumThreads(2)
    encoder = Encoder()
    planner = LeWMPlanner(encoder)
    episodes = []
    with Simulator(args.bridge) as sim:
        for previous in archive['episodes'][:args.episodes]:
            ranges = []
            matcher = None

            def observe(observation, goal):
                nonlocal matcher
                if matcher is None:
                    matcher = GoalMatcher(goal)
                ranges.append(matcher.sift_pose(sim, observation))

            row, _ = record_episode(sim, encoder, planner, previous['episode'], None, on_observation=observe)
            reference = previous['policies']['normal']['steps']
            if (any(row[key] != previous[key] for key in
                    ('episode', 'start_position', 'goal_position', 'initial_distance_m', 'goal_hash', 'history_hashes'))
                    or row['steps'][:len(reference)] != reference or row['first_switch'] is not None or len(ranges) != 21):
                raise ValueError(f'Original normal stride differs on episode {previous["episode"]}')
            distances = [row['initial_distance_m'], *(step['euclidean_distance_m'] for step in row['steps'])]
            first_arrival = next((i for i, value in enumerate(distances) if value < STOP_RADIUS), None)
            prior_arrival = len(reference) if reference[-1]['euclidean_distance_m'] < STOP_RADIUS else None
            if first_arrival != prior_arrival:
                raise ValueError('Original trajectory arrival differs')
            row['distances'], row['pnp_m'] = distances, ranges
            episodes.append(row)
            if len(episodes) % 5 == 0 or len(episodes) == args.episodes:
                print(scene, 'recorded', len(episodes), '/', args.episodes, flush=True)
    with args.output.open('x') as handle:
        json.dump({'scene': scene, 'base_checkpoint': BASE_CHECKPOINT, 'stride_gate': archive['gate'],
                   'episodes': episodes}, handle, indent=2, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bridge', 'archive', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--episodes', type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 100 or args.output.exists():
        parser.error('Expected 1 to 100 tasks and a new output file')
    collect(args)
