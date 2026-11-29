"""Paired Habitat closed-loop evaluation of frozen visual features for navigation."""

import argparse
import base64
import hashlib
import io
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from goal_feature_policy import CONTROLS, LEWM, SEEDS, Encoders, make_policy, pair_features

BRIDGE = '/scratch/xf810/lewm_data/own_calibration_20261114/mp3d_calibrated_bridge.py'
STEP_LIMIT = 20
ENTRY_DISTANCE = 0.5
SUCCESS_DISTANCE = 0.12


def pixels(observation):
    image = Image.open(io.BytesIO(base64.b64decode(observation['rgb_png_base64']))).convert('RGB')
    return torch.from_numpy(np.asarray(ImageOps.pad(image, (224, 224), color='black')).copy()).permute(2, 0, 1)


def distance(first, second):
    return float(np.linalg.norm(np.asarray(first) - np.asarray(second)))


def evaluate(checkpoint, output, episode_count, near_goal_scale=None):
    scene = os.environ['VALIDATION_SCENE']
    bundle = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if scene in bundle['train_scenes'] or bundle['controls'] != CONTROLS or bundle['lewm'] != LEWM:
        raise ValueError('Scene, control or model metadata mismatch')
    encoder = Encoders()
    normalization = {key: value.cuda() if isinstance(value, torch.Tensor) else value
                     for key, value in bundle['normalization'].items()}
    policies = {}
    for variant in ('rgb', 'rgb_lewm'):
        for seed in SEEDS:
            name = f'{variant}_{seed}'
            policy = make_policy(bundle['input_dim'])
            policy.load_state_dict(bundle['policies'][name])
            policies[name] = policy.cuda().eval()

    proc = subprocess.Popen(['/scratch/xf810/envs/memnav-habitat-py39/bin/python', '-u', BRIDGE],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def receive():
        for line in proc.stdout:
            if line.startswith('LEWM_BRIDGE:'):
                return json.loads(line[len('LEWM_BRIDGE:'):])
        raise RuntimeError(f'Bridge exited with status {proc.poll()}')

    def request(**command):
        proc.stdin.write(json.dumps(command) + '\n')
        proc.stdin.flush()
        result = receive()
        if not result.get('ok'):
            raise RuntimeError(result)
        return result

    @torch.no_grad()
    def rollout(observation, policy, use_lewm, goal, goal_features, limit, scale=1., save_entry=False):
        steps = []
        entry = None
        for _ in range(limit):
            current = encoder(pixels(observation).unsqueeze(0))
            features = pair_features(current, goal_features, normalization, use_lewm)
            logits = policy(features)
            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite policy logits')
            index = int(logits.argmax(dim=1).item())
            length, turn = CONTROLS[index]
            observation = request(op='step', turn=turn, distance=length * scale)
            remaining = distance(observation['position'], goal['position'])
            steps.append({'index': index, 'distance_m': remaining, 'position': observation['position'],
                          'realized_action': observation['realized_forward_left_yaw']})
            if save_entry and entry is None and remaining < ENTRY_DISTANCE:
                request(op='save', name='near_goal')
                entry = (len(steps), observation)
            if remaining < SUCCESS_DISTANCE:
                break
        return steps, entry

    results = []
    try:
        if not receive().get('ready'):
            raise RuntimeError('Habitat bridge did not start')
        for episode in range(episode_count):
            goal_turns = ((-1, -1, 0, 0), (1, 1, 0, 0), (0, 0, -1, -1), (0, 0, 1, 1))[episode % 4] * 2
            for _ in range(100):
                request(op='reset')
                warmup = request(op='step', turn=0)
                start = request(op='step', turn=0)
                request(op='save', name='start')
                goal_path = [request(op='step', turn=turn) for turn in goal_turns]
                goal = goal_path[-1]
                initial_distance = distance(start['position'], goal['position'])
                if all(obs['realized_forward_left_yaw'][0] > 0.16 for obs in [warmup, start, *goal_path]) and initial_distance > 1.20:
                    break
            else:
                raise RuntimeError('Could not find a valid goal')
            start_image, goal_image = pixels(start), pixels(goal)
            goal_features = encoder(goal_image.unsqueeze(0))
            result = {'episode': episode, 'start': start['position'], 'goal': goal['position'],
                      'start_hash': hashlib.sha256(start_image.numpy().tobytes()).hexdigest(),
                      'goal_hash': hashlib.sha256(goal_image.numpy().tobytes()).hexdigest(),
                      'initial_distance_m': initial_distance, 'policies': {}}
            for name, policy in policies.items():
                observation = request(op='restore', name='start')
                if observation['position'] != start['position']:
                    raise ValueError('Mismatched start positions')
                use_lewm = name.startswith('rgb_lewm_')
                steps, entry = rollout(observation, policy, use_lewm, goal, goal_features, STEP_LIMIT,
                                       save_entry=near_goal_scale is not None)
                closest = min(step['distance_m'] for step in steps)
                result['policies'][name] = policy_result = {
                    'steps': steps, 'closest_distance_m': closest,
                    'final_distance_m': steps[-1]['distance_m'],
                    'reached_0_12m': closest < SUCCESS_DISTANCE, 'reached_0_5m': closest < ENTRY_DISTANCE,
                }
                if entry is not None:
                    entry_step, saved = entry
                    observation = request(op='restore', name='near_goal')
                    if any(observation[key] != saved[key] for key in ('position', 'rgb_png_base64')):
                        raise ValueError('The two action scales must start from the same rendered pose')
                    entry_distance = steps[entry_step - 1]['distance_m']
                    fine_steps = []
                    if entry_distance >= SUCCESS_DISTANCE:
                        fine_steps, _ = rollout(observation, policy, use_lewm, goal, goal_features,
                                                STEP_LIMIT - entry_step, scale=near_goal_scale)
                    fine_closest = min([entry_distance, *(step['distance_m'] for step in fine_steps)])
                    policy_result['near_goal'] = {
                        'entry_step': entry_step, 'entry_distance_m': entry_distance,
                        'remaining_decisions': STEP_LIMIT - entry_step, 'fine_steps': fine_steps,
                        'fine_closest_distance_m': fine_closest,
                        'fine_reached_0_12m': fine_closest < SUCCESS_DISTANCE,
                    }
            results.append(result)
            print(f'{scene}: finished {episode + 1}/{episode_count}', flush=True)
        request(op='close')
        if proc.wait(timeout=15):
            raise RuntimeError(f'Habitat bridge exited with status {proc.returncode}')
    finally:
        if proc.poll() is None:
            proc.terminate()
    note = 'Paired image-only action selection and simulator-distance-based stopping. Controlled goal generation, ' \
           'Euclidean thresholds, 20 actions max.'
    if near_goal_scale is not None:
        note += ' Simulator distance also triggers the fine-stride branch.'
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as handle:
        json.dump({'scene': scene, 'checkpoint': str(checkpoint), 'episodes': results,
                   **({'near_goal_scale': near_goal_scale} if near_goal_scale is not None else {}),
                   'note': note}, handle,
                  indent=2, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, required=True)
    parser.add_argument('--near-goal-scale', type=float,
                        help='Compare this forward-step scale after first entering 0.5 m')
    args = parser.parse_args()
    if args.episodes < 1 or args.output.exists():
        parser.error('Positive episode count and unused output path required')
    if args.near_goal_scale is not None and not 0.4 <= args.near_goal_scale < 1.:
        parser.error('Near-goal scale must be at least 0.4 and below 1 to fit the bridge range')
    evaluate(args.checkpoint, args.output, args.episodes, args.near_goal_scale)
