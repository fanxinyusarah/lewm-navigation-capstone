"""Paired image-goal navigation in the calibrated Habitat scenes."""
import argparse
import hashlib
import base64
import io
import itertools
import json
import os
import math
import subprocess
from pathlib import Path

import numpy as np
import stable_worldmodel as swm
import torch
from PIL import Image, ImageOps
from utils import get_img_preprocessor

from planning_scores import score_candidates


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--episodes', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--planning-horizon', type=int, default=2, choices=(2, 4))
    scoring = p.add_mutually_exclusive_group()
    scoring.add_argument('--model-only', action='store_true', help='Skip the separate random rollout')
    scoring.add_argument('--oracle-comparison', action='store_true',
                         help='Compare predicted images, actual endpoint images and simulator distances')
    scoring.add_argument('--endpoint-heads', type=Path, help='Compare matched fitted predictors and the original model')
    p.add_argument('--bridge', type=Path, default=Path(
        '/scratch/xf810/lewm_data/own_calibration_20261114/mp3d_calibrated_bridge.py'))
    a = p.parse_args()
    if a.episodes < 1 or a.output.exists():
        raise ValueError('invalid episodes or existing output')
    if (a.oracle_comparison or a.endpoint_heads) and a.planning_horizon != 4:
        p.error('The predictor comparisons require four-step planning')
    data = '/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1_aligned_f8/xyt/nav_waypoint8_train.h5'
    train = swm.data.load_dataset(data, format='hdf5', num_steps=5, frameskip=1,
                                 keys_to_load=['action'], keys_to_cache=['action'], transform=None)
    raw = torch.from_numpy(np.array(train.get_col_data('action')))
    raw = raw[~torch.isnan(raw).any(dim=1)]
    mean, std = raw.mean(0).cuda(), raw.std(0).cuda()
    if (std <= 0).any() or not torch.isfinite(std).all():
        raise ValueError('invalid training action normalization')
    preprocess = get_img_preprocessor(source='pixels', target='pixels', img_size=224)
    model = swm.wm.utils.load_pretrained(a.model).cuda().eval()
    heads = {}
    if a.endpoint_heads:
        from endpoint_prediction import load_heads, score_endpoint_candidates
        heads = load_heads(a.endpoint_heads, a.model)
    proc = subprocess.Popen(['/scratch/xf810/envs/memnav-habitat-py39/bin/python', '-u',
                             str(a.bridge)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True, bufsize=1)

    def receive():
        for line in proc.stdout:
            if line.startswith('LEWM_BRIDGE:'):
                return json.loads(line[len('LEWM_BRIDGE:'):])
        raise RuntimeError(f'Habitat process exited: {proc.poll()}')

    def request(**cmd):
        proc.stdin.write(json.dumps(cmd) + '\n')
        proc.stdin.flush()
        response = receive()
        if not response.get('ok'):
            raise RuntimeError(str(response))
        return response

    def pixels(obs):
        image = Image.open(io.BytesIO(base64.b64decode(obs['rgb_png_base64']))).convert('RGB')
        image = ImageOps.pad(image, (224, 224), color='black')
        return torch.from_numpy(np.array(image)).permute(2, 0, 1)

    def encode(frames):
        inputs = preprocess({'pixels': torch.stack(frames)})['pixels'].unsqueeze(0).cuda()
        return model.encode({'pixels': inputs})['emb']

    def normalize(canonical):
        actions = np.asarray(canonical, dtype=np.float32)
        return (torch.as_tensor(actions, device='cuda', dtype=torch.float32) - mean) / std

    def dist(a, b):
        return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))

    def digest(frame):
        return hashlib.sha256(frame.numpy().tobytes()).hexdigest()

    # Habitat executes turn then forward; nominal planar displacement in its
    # assumed forward-left-CCW frame. Collisions can invalidate this proposal.
    controls = list(itertools.product((0.25, 0.30), (-1., 0., 1.)))
    sequences = list(itertools.product(controls, repeat=2))
    lookahead_sequences = [seq * (a.planning_horizon // 2) for seq in sequences]
    nominal = [[[d * math.cos(t * math.pi / 18), d * math.sin(t * math.pi / 18),
                 t * math.pi / 18] for d, t in seq] for seq in lookahead_sequences]
    candidate_actions = normalize(nominal).unsqueeze(0)
    rng = np.random.default_rng(3072)
    if a.oracle_comparison:
        policies = ('model', 'actual_image', 'true_distance')
    elif heads:
        policies = ('model', *heads)
    else:
        policies = ('model',) if a.model_only else ('model', 'random')
    results = []
    try:
        if not receive().get('ready'):
            raise RuntimeError('bridge not ready')
        for episode in range(a.episodes):
            goal_sequence = [(-1, -1, 0, 0), (1, 1, 0, 0), (0, 0, -1, -1), (0, 0, 1, 1)][episode % 4] * 2
            # Only select simple unobstructed warm-up and goal paths for an
            # interface check; do not interpret as sampled benchmark episodes.
            for attempt in range(100):
                start0 = request(op='reset')
                obs1 = request(op='step', turn=0)
                obs2 = request(op='step', turn=0)
                request(op='save', name='start')
                goal_steps = [request(op='step', turn=t) for t in goal_sequence]
                goal = goal_steps[-1]
                if (all(x['realized_forward_left_yaw'][0] > .16 for x in [obs1, obs2] + goal_steps)
                        and dist(obs2['position'], goal['position']) > 1.20):
                    break
            else:
                raise RuntimeError('could not sample a valid smoke-test episode')
            init_frames = [pixels(x) for x in (start0, obs1, obs2)]
            init_actions = [obs1['realized_forward_left_yaw'], obs2['realized_forward_left_yaw']]
            goal_frame = pixels(goal)
            with torch.inference_mode():
                goal_latent = encode([goal_frame])[:, 0]
            episode_result = {'episode': episode, 'initial_distance_m': dist(obs2['position'], goal['position']), 'start_position': obs2['position'],
                              'goal_position': goal['position'], 'goal_hash': digest(goal_frame),
                              'history_hashes': [digest(f) for f in init_frames], 'goal_sequence': goal_sequence, 'policies': {}}
            for policy in policies:
                observation = request(op='restore', name='start')
                if (a.oracle_comparison or heads) and any(
                        observation[key] != obs2[key] for key in ('position', 'forward', 'rgb_png_base64')):
                    raise ValueError('Policies must start at an identical rendered pose')
                frames, actions = list(init_frames), list(init_actions)
                trajectory = []
                initial_candidates = None
                for step in range(20):
                    if policy == 'model' or policy in heads:
                        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                            history = encode(frames[-3:])
                            past = normalize(actions[-2:]).unsqueeze(0)
                            if policy in heads:
                                scores = score_endpoint_candidates(heads[policy], history, past, candidate_actions,
                                                                   goal_latent, policy)
                            else:
                                scores, _ = score_candidates(model, history, past, candidate_actions, goal_latent)
                        index = int(scores[0].argmin().item())
                        if heads and step == 0:
                            initial_candidates = {'scores': scores[0].tolist()}
                    elif policy == 'random':
                        index = int(rng.integers(len(sequences)))
                    else:
                        render = policy == 'actual_image'
                        endpoints = request(op='candidate_endpoints', sequences=lookahead_sequences,
                                            render=render)['endpoints']
                        distances = [dist(endpoint['position'], goal['position']) for endpoint in endpoints]
                        if len(distances) != len(sequences) or not np.isfinite(distances).all():
                            raise ValueError('Invalid candidate distances')
                        if render:
                            images = [pixels(endpoint) for endpoint in endpoints]
                            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                                embeddings = encode(images)[0].float()
                            scores = (embeddings - goal_latent[0].float()).square().mean(-1).tolist()
                        else:
                            scores = distances
                        if not np.isfinite(scores).all():
                            raise ValueError('Invalid candidate scores')
                        index = min(range(len(scores)), key=scores.__getitem__)
                        if step == 0:
                            initial_candidates = {'scores': scores, 'distances_m': distances}
                            if render:
                                initial_candidates['image_hashes'] = [digest(frame) for frame in images]
                    distance_command, turn = sequences[index][0]
                    observation = request(op='step', turn=turn, distance=distance_command)
                    frames.append(pixels(observation))
                    actions.append(observation['realized_forward_left_yaw'])
                    distance = dist(observation['position'], goal['position'])
                    trajectory.append({'turn': turn, 'command_distance_m': distance_command, 'position': observation['position'],
                                       'realized_action': actions[-1], 'euclidean_distance_m': distance})
                    if a.oracle_comparison or heads:
                        trajectory[-1]['candidate_index'] = index
                    if a.oracle_comparison and policy != 'model':
                        trajectory[-1]['selected_endpoint_distance_m'] = distances[index]
                    if distance < .12:
                        break
                episode_result['policies'][policy] = {'steps': trajectory,
                    'final_distance_m': trajectory[-1]['euclidean_distance_m'],
                    'within_0_12m': trajectory[-1]['euclidean_distance_m'] < .12, 'path_length_m': sum(float(np.linalg.norm(step['realized_action'][:2])) for step in trajectory), 'shortened_steps': sum(float(np.linalg.norm(step['realized_action'][:2])) < step['command_distance_m'] - 0.03 for step in trajectory)}
                if initial_candidates is not None:
                    episode_result['policies'][policy]['initial_candidates'] = initial_candidates
            results.append(episode_result)
            if a.oracle_comparison or heads:
                print(f'{os.environ["VALIDATION_SCENE"]}: finished {episode + 1}/{a.episodes}', flush=True)
        request(op='close')
        proc.wait(timeout=10)
        if proc.returncode:
            raise RuntimeError(f'bridge exit {proc.returncode}')
        summary = {'episodes': results, 'scene': os.environ['VALIDATION_SCENE'] + ' (validation scene; provisional counterfactual diagnostic only)',
                   'model': a.model, 'planning_horizon': a.planning_horizon,
                   'notes': 'Generated unobstructed ~1.56m goal paths, max 20 executed decisions. '
                            '36 candidates formed by repeating each two-step pattern as needed. '
                            'Simulator-distance stop below 0.12m. Turn-then-forward controls.'}
        if a.oracle_comparison:
            summary['notes'] += ' Oracle policies evaluate true simulator outcomes before each decision.'
        if heads:
            summary['endpoint_heads'] = str(a.endpoint_heads)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open('x') as handle:
            json.dump(summary, handle, indent=2, allow_nan=False)
            handle.write('\n')
        print(f'Saved {a.output}', flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()


if __name__ == '__main__':
    main()
