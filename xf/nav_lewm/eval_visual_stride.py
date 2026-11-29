"""Paired comparison of fixed stride and image-only switching."""

import argparse
import json
import math
import os
from pathlib import Path

import torch

from navigation_controls import (BASE_CHECKPOINT, ENTRY_RADIUS, LONG_SEQUENCES, STEP_LIMIT,
                                 STOP_RADIUS, state_features)
from run_navigation_controls import Encoder, LeWMPlanner, Simulator, digest, distance, generate_task, pixels
from visual_stride_gate import load_gate, similarity


POLICIES = ('normal', 'oracle', 'always_short', 'latent', 'learned', 'learned_confirmed')


@torch.inference_mode()
def evaluate(sim, gate_path, count, output, scene):
    calibration, gate_models = load_gate(gate_path, scene)
    encoder = Encoder()
    planner = LeWMPlanner(encoder)
    episodes = []
    for index in range(count):
        initial, path, _ = generate_task(sim, index)
        goal = path[-1]
        initial_frames = [pixels(observation) for observation in initial]
        goal_frame = pixels(goal)
        goal_z = encoder([goal_frame])[:, 0]
        result = {'episode': index, 'start_position': initial[-1]['position'], 'goal_position': goal['position'],
                  'initial_distance_m': distance(initial[-1], goal), 'goal_hash': digest(goal_frame),
                  'history_hashes': [digest(frame) for frame in initial_frames], 'policies': {}}
        for policy in POLICIES:
            observation = sim.request('restore', name='start')
            if any(observation[key] != initial[-1][key] for key in ('position', 'forward', 'rgb_png_base64')):
                raise ValueError('Policies must start from an identical rendered pose')
            frames = list(initial_frames)
            motions = [x['realized_forward_left_yaw'] for x in initial[1:]]
            steps, first_switch, consecutive = [], None, 0
            for decision in range(STEP_LIMIT):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    history = encoder(frames[-3:])
                    scores = planner.score(history, motions, goal_z)
                if first_switch is None:
                    gate_score = None
                    switch = policy == 'always_short'
                    if policy == 'oracle':
                        switch = distance(observation, goal) < ENTRY_RADIUS
                    elif policy in ('latent', 'learned', 'learned_confirmed'):
                        pair = state_features(history[:, -1:].float(), goal_z.float())
                        if policy == 'latent':
                            gate_score = similarity(pair).item()
                            fired = gate_score >= calibration['latent']['threshold']
                        else:
                            gate_score = torch.stack([model(pair).sigmoid() for model in gate_models]).mean().item()
                            fired = gate_score >= calibration['learned']['threshold']
                        if not math.isfinite(gate_score):
                            raise ValueError('Nonfinite visual gate score')
                        consecutive = consecutive + 1 if fired else 0
                        switch = consecutive >= (2 if policy == 'learned_confirmed' else 1)
                    if switch:
                        first_switch = {'decision': decision, 'distance_m': distance(observation, goal), 'score': gate_score}
                candidate_index = int(scores[0].argmin())
                length, turn = LONG_SEQUENCES[candidate_index][0]
                if first_switch is not None:
                    length *= .4
                observation = sim.step((length, turn))
                realized = observation['realized_forward_left_yaw']
                remaining = distance(observation, goal)
                steps.append({'command_distance_m': length, 'turn': turn, 'position': observation['position'],
                              'realized_action': realized, 'euclidean_distance_m': remaining,
                              'candidate_index': candidate_index})
                if remaining < STOP_RADIUS:
                    break
                frames.append(pixels(observation))
                motions.append(realized)
            result['policies'][policy] = {'steps': steps, 'first_switch': first_switch}
        episodes.append(result)
        print(scene, 'evaluated', index + 1, '/', count, flush=True)
    with output.open('x') as handle:
        json.dump({'scene': scene, 'base_checkpoint': BASE_CHECKPOINT, 'gate': str(gate_path), 'episodes': episodes,
                   'note': 'Same LeWM planner in every arm. Visual switching uses only observed and goal images; '
                           'all arms use simulator-distance stopping. Once switched, each move is scaled by 0.4.'},
                  handle, indent=2, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bridge', type=Path, required=True)
    parser.add_argument('--gate', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.episodes < 1 or args.output.exists() or os.environ.get('NAV_TRAIN_MESH'):
        parser.error('Expected a held-out scene, unused output and positive episode count')
    with Simulator(args.bridge) as sim:
        evaluate(sim, args.gate, args.episodes, args.output, os.environ['VALIDATION_SCENE'])
