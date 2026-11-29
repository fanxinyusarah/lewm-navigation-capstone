"""Record and replay possible visual STOP decisions on fixed visual-stride routes."""

import argparse
import json
import math
import os
from pathlib import Path

import torch

from navigation_controls import BASE_CHECKPOINT, LONG_SEQUENCES, SEEDS, STEP_LIMIT, state_features
from run_navigation_controls import Encoder, LeWMPlanner, Simulator, digest, distance, generate_task, pixels
from visual_stride_gate import make_gate, similarity


@torch.inference_mode()
def record_episode(sim, encoder, planner, index, switch_threshold, on_observation=None, task=None):
    initial, path, _ = generate_task(sim, index) if task is None else task
    goal = path[-1]
    frames = [pixels(observation) for observation in initial]
    goal_frame = pixels(goal)
    goal_z = encoder([goal_frame])[:, 0]
    result = {'episode': index, 'start_position': initial[-1]['position'], 'goal_position': goal['position'],
              'initial_distance_m': distance(initial[-1], goal), 'goal_hash': digest(goal_frame),
              'history_hashes': [digest(frame) for frame in frames]}
    observation = sim.request('restore', name='start')
    if any(observation[key] != initial[-1][key] for key in ('position', 'forward', 'rgb_png_base64')):
        raise ValueError('Navigation start did not restore')
    actions = [state['realized_forward_left_yaw'] for state in initial[1:]]
    switch, path, features = None, [], []
    for moves in range(STEP_LIMIT + 1):
        if on_observation is not None:
            on_observation(observation, goal)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            history = encoder(frames[-3:])
        pair = state_features(history[:, -1:].float(), goal_z.float())
        features.append(pair[0])
        if moves == STEP_LIMIT:
            break
        if switch_threshold is not None and switch is None:
            matched_similarity = similarity(pair).item()
            if not math.isfinite(matched_similarity):
                raise ValueError('Invalid similarity')
            if matched_similarity >= switch_threshold:
                switch = {'decision': moves, 'distance_m': distance(observation, goal), 'score': matched_similarity}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            scores = planner.score(history, actions, goal_z)
        candidate = int(scores[0].argmin())
        length, turn = LONG_SEQUENCES[candidate][0]
        if switch is not None:
            length *= .4
        observation = sim.step((length, turn))
        realized = observation['realized_forward_left_yaw']
        path.append({'command_distance_m': length, 'turn': turn, 'position': observation['position'],
                     'realized_action': realized, 'euclidean_distance_m': distance(observation, goal),
                     'candidate_index': candidate})
        frames.append(pixels(observation))
        actions.append(realized)
    result['steps'], result['first_switch'] = path, switch
    return result, torch.stack(features)


def load_stop_models(path, scene):
    result = torch.load(path, map_location='cpu', weights_only=True)
    if result['base_checkpoint'] != BASE_CHECKPOINT or scene in result['training_scenes']:
        raise ValueError('Stop model uses wrong checkpoint or overlaps the evaluation scene')
    models = []
    for seed in SEEDS:
        model = make_gate(result['input_dim'])
        model.load_state_dict(result['weights'][str(seed)])
        models.append(model.cuda().eval())
    return models


@torch.inference_mode()
def run(args):
    scene = os.environ['VALIDATION_SCENE']
    gate = torch.load(args.stride_gate, map_location='cpu', weights_only=True)
    collect = args.stop_model is None
    if (gate['base_checkpoint'] != BASE_CHECKPOINT
            or collect != (scene in gate['training_scenes'])
            or collect != bool(os.environ.get('NAV_TRAIN_MESH'))):
        raise ValueError('Scene split or stride checkpoint mismatch')
    models = None if collect else load_stop_models(args.stop_model, scene)
    encoder = Encoder()
    planner = LeWMPlanner(encoder)
    rows, features, distances = [], [], []
    with Simulator(args.bridge) as sim:
        for index in range(args.episodes):
            row, pairs = record_episode(sim, encoder, planner, index, gate['calibration']['latent']['threshold'])
            if collect:
                features.append(pairs.cpu())
                distances.append([row['initial_distance_m'], *(step['euclidean_distance_m'] for step in row['steps'])])
            else:
                row['stop_scores'] = {
                    'latent': similarity(pairs).tolist(),
                    'learned': torch.stack([model(pairs).squeeze(-1).sigmoid() for model in models]).mean(0).tolist(),
                }
                rows.append(row)
            if (index + 1) % 5 == 0 or index + 1 == args.episodes:
                print(scene, 'recorded', index + 1, '/', args.episodes, flush=True)
    if collect:
        torch.save({'scene': scene, 'base_checkpoint': BASE_CHECKPOINT, 'stride_gate': str(args.stride_gate),
                    'features': torch.stack(features), 'distances': torch.tensor(distances, dtype=torch.float64)},
                   args.output)
    else:
        with args.output.open('x') as handle:
            json.dump({'scene': scene, 'base_checkpoint': BASE_CHECKPOINT, 'stride_gate': str(args.stride_gate),
                       'stop_model': str(args.stop_model), 'episodes': rows}, handle, indent=2, allow_nan=False)
            handle.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bridge', type=Path, required=True)
    parser.add_argument('--stride-gate', type=Path, required=True)
    parser.add_argument('--stop-model', type=Path)
    parser.add_argument('--episodes', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.episodes < 1 or args.output.exists():
        parser.error('Expected positive episode count and new output')
    run(args)
