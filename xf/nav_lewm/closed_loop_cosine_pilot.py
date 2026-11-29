"""Small paired closed-loop infrastructure test in non-MP3D Habitat.

No benchmark claims: guessed action-frame correspondence, nominal actions,
single apartment scene, and short goals. This compares a frozen baseline model
against random candidates on identical generated starts and goal images.
"""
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

from controller_candidates import canonical_to_mp3d_training_axes
from planning_scores import score_candidates


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--episodes', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', required=True)
    a = p.parse_args()
    if a.episodes < 1 or a.output.exists():
        raise ValueError('invalid episodes or existing output')
    root = Path('/scratch/xf810/lewm_data/b1_geometry_audit')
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
    proc = subprocess.Popen(['/scratch/xf810/envs/memnav-habitat-py39/bin/python', '-u',
                             '/scratch/xf810/lewm_data/own_calibration_20261114/mp3d_calibrated_bridge.py'], stdin=subprocess.PIPE,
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

    # Habitat executes turn then forward; nominal planar displacement in its
    # assumed forward-left-CCW frame. Collisions can invalidate this proposal.
    controls = list(itertools.product((0.25, 0.30), (-1., 0., 1.)))
    sequences = list(itertools.product(controls, repeat=2))
    nominal = [[[d * math.cos(t * math.pi / 18), d * math.sin(t * math.pi / 18),
                 t * math.pi / 18] for d, t in seq] for seq in sequences]
    candidate_actions = normalize(nominal).unsqueeze(0)
    rng = np.random.default_rng(3072)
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
                              'goal_position': goal['position'], 'goal_hash': hashlib.sha256(goal_frame.numpy().tobytes()).hexdigest(), 'history_hashes': [hashlib.sha256(f.numpy().tobytes()).hexdigest() for f in init_frames], 'goal_sequence': goal_sequence, 'policies': {}}
            for policy in ('model', 'random'):
                observation = request(op='restore', name='start')
                frames, actions = list(init_frames), list(init_actions)
                trajectory = []
                for step in range(20):
                    if policy == 'model':
                        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                            history = encode(frames[-3:])
                            past = normalize(actions[-2:]).unsqueeze(0)
                            scores, predicted_latent = score_candidates(model, history, past, candidate_actions, goal_latent)
                        cosine_scores = 1 - torch.nn.functional.cosine_similarity(predicted_latent[0].float(), goal_latent[0].float().unsqueeze(0), dim=-1)
                        if not torch.isfinite(cosine_scores).all(): raise ValueError("nonfinite cosine scores")
                        index = int(cosine_scores.argmin().item())
                    else:
                        index = int(rng.integers(len(sequences)))
                    distance_command, turn = sequences[index][0]
                    observation = request(op='step', turn=turn, distance=distance_command)
                    frames.append(pixels(observation))
                    actions.append(observation['realized_forward_left_yaw'])
                    distance = dist(observation['position'], goal['position'])
                    trajectory.append({'turn': turn, 'command_distance_m': distance_command, 'position': observation['position'],
                                       'realized_action': actions[-1], 'euclidean_distance_m': distance})
                    if distance < .12:
                        break
                episode_result['policies'][policy] = {'steps': trajectory,
                    'final_distance_m': trajectory[-1]['euclidean_distance_m'],
                    'within_0_12m': trajectory[-1]['euclidean_distance_m'] < .12, 'path_length_m': sum(float(np.linalg.norm(step['realized_action'][:2])) for step in trajectory), 'shortened_steps': sum(float(np.linalg.norm(step['realized_action'][:2])) < step['command_distance_m'] - 0.03 for step in trajectory)}
            results.append(episode_result)
        request(op='close')
        proc.wait(timeout=10)
        if proc.returncode:
            raise RuntimeError(f'bridge exit {proc.returncode}')
        summary = {'episodes': results, 'scene': os.environ['VALIDATION_SCENE'] + ' (validation scene; provisional counterfactual diagnostic only)',
                   'model': a.model,
                   'notes': 'Cosine goal score; provisional closed-loop diagnostic: generated unobstructed ~1.56m goal paths, max 20 executed decisions, 2-step candidate horizon, privileged simulator-distance stop below 0.12m; turn-then-forward controls; no autonomous stop, geodesic SPL, verified collision labels or benchmark claim.'}
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()


if __name__ == '__main__':
    main()
