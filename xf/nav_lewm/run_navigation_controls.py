"""Collect simulator supervision and evaluate ranking and precision independently."""

import argparse
import base64
import hashlib
import io
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import stable_worldmodel as swm
import torch
from PIL import Image, ImageOps
from utils import get_img_preprocessor

from navigation_controls import (BASE_CHECKPOINT, ENTRY_RADIUS, FINE_CONTROLS, FINE_SEQUENCES,
                                 LONG_SEQUENCES, STEP_LIMIT, STOP_RADIUS, load_heads, state_features)
from planning_scores import score_candidates


HABITAT = '/scratch/xf810/envs/memnav-habitat-py39/bin/python'
TRAIN_H5 = '/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1_aligned_f8/xyt/nav_waypoint8_train.h5'
GOAL_TURNS = ((-1,-1,0,0), (1,1,0,0), (0,0,-1,-1), (0,0,1,1))


class Simulator:
    def __init__(self, bridge):
        self.bridge = bridge

    def __enter__(self):
        self.process = subprocess.Popen([HABITAT, '-u', str(self.bridge)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        if not self.receive().get('ready'):
            self.process.terminate()
            raise RuntimeError('Habitat did not initialize')
        return self

    def __exit__(self, kind, value, traceback):
        if self.process.poll() is None:
            if kind is None:
                self.request('close')
                if self.process.wait(timeout=15):
                    raise RuntimeError('Habitat shutdown failed')
            else:
                self.process.terminate()
                self.process.wait(timeout=15)

    def receive(self):
        for line in self.process.stdout:
            if line.startswith('LEWM_BRIDGE:'):
                return json.loads(line[len('LEWM_BRIDGE:'):])
        raise RuntimeError(f'Habitat exited with status {self.process.poll()}')

    def request(self, op, **kwargs):
        self.process.stdin.write(json.dumps(dict(op=op, **kwargs)) + '\n')
        self.process.stdin.flush()
        result = self.receive()
        if not result.get('ok'):
            raise RuntimeError(result)
        return result

    def step(self, control):
        length, turn = control
        return self.request('step', distance=length, turn=turn)

    def endpoints(self, sequences, goal):
        states = self.request('candidate_endpoints', sequences=sequences, render=False)['endpoints']
        return [distance(state, goal) for state in states]


class Encoder:
    def __init__(self):
        self.model = swm.wm.utils.load_pretrained(BASE_CHECKPOINT).cuda().eval().requires_grad_(False)
        self.transform = get_img_preprocessor(source='pixels', target='pixels', img_size=224)

    def __call__(self, frames):
        images = self.transform({'pixels': torch.stack(frames)})['pixels'].unsqueeze(0).cuda()
        return self.model.encode({'pixels': images})['emb']


class LeWMPlanner:
    def __init__(self, encoder):
        self.encoder = encoder
        dataset = swm.data.load_dataset(TRAIN_H5, format='hdf5', num_steps=5, frameskip=1,
                                       keys_to_load=['action'], keys_to_cache=['action'], transform=None)
        raw = torch.from_numpy(np.array(dataset.get_col_data('action')))
        raw = raw[~torch.isnan(raw).any(dim=1)]
        self.mean, self.std = raw.mean(0).cuda(), raw.std(0).cuda()
        if not torch.isfinite(self.std).all() or (self.std <= 0).any():
            raise ValueError('Invalid training action scale')
        nominal = [[[d * math.cos(t * math.pi / 18), d * math.sin(t * math.pi / 18), t * math.pi / 18]
                    for d, t in candidate] for candidate in LONG_SEQUENCES]
        self.candidates = self.normalize(nominal).unsqueeze(0)

    def normalize(self, actions):
        return (torch.as_tensor(np.asarray(actions, dtype=np.float32), device='cuda') - self.mean) / self.std

    def score(self, history, actions, goal):
        scores, _ = score_candidates(self.encoder.model, history, self.normalize(actions[-2:]).unsqueeze(0),
                                     self.candidates, goal)
        return scores


def pixels(observation):
    image = Image.open(io.BytesIO(base64.b64decode(observation['rgb_png_base64']))).convert('RGB')
    return torch.from_numpy(np.array(ImageOps.pad(image, (224, 224), color='black'))).permute(2, 0, 1)


def digest(frame):
    return hashlib.sha256(frame.numpy().tobytes()).hexdigest()


def distance(state, goal):
    return float(np.linalg.norm(np.asarray(state['position']) - np.asarray(goal['position'])))


def generate_task(sim, episode, save_path=False):
    turns = GOAL_TURNS[episode % len(GOAL_TURNS)] * 2
    for _ in range(100):
        initial = [sim.request('reset'), sim.step((.2, 0)), sim.step((.2, 0))]
        sim.request('save', name='start')
        path = []
        for i, turn in enumerate(turns, 1):
            path.append(sim.step((.2, turn)))
            if save_path and i in (2, 4, 6, 7):
                sim.request('save', name=f'path{i}')
        if (all(state['realized_forward_left_yaw'][0] > .16 for state in initial[1:] + path)
                and distance(initial[-1], path[-1]) > 1.2):
            return initial, path, turns
    raise RuntimeError('Unable to generate matched navigation task')


@torch.inference_mode()
def collect(sim, encode, count, output, scene):
    rng = np.random.default_rng(31)
    data = {kind: {key: [] for key in ('features', 'distances', 'remaining', 'episode')}
            for kind in ('rank', 'precision')}

    def label(kind, latent, current, sequences):
        records = data[kind]
        records['features'].append(state_features(latent.float(), goal_z.float())[0].cpu())
        records['distances'].append(sim.endpoints(sequences, goal))
        records['remaining'].append(distance(current, goal))
        records['episode'].append(episode)

    for episode in range(count):
        initial, path, turns = generate_task(sim, episode, save_path=True)
        goal = path[-1]
        frames = [pixels(state) for state in initial + path]
        goal_z = encode([frames[-1]])[:, 0]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            latents = encode(frames)
        for offset, name in ((0, 'start'), (2, 'path2'), (4, 'path4'), (6, 'path6')):
            current = sim.request('restore', name=name)
            label('rank', latents[:, offset:offset + 3], current, LONG_SEQUENCES)
        sim.request('restore', name='path4')
        perturbed = sim.step(LONG_SEQUENCES[int(rng.integers(len(LONG_SEQUENCES)))][0])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            disturbed_z = encode([pixels(perturbed)])
        label('rank', torch.cat((latents[:, 5:7], disturbed_z), 1), perturbed, LONG_SEQUENCES)
        for offset in (6, 7):
            current = sim.request('restore', name=f'path{offset}')
            label('precision', latents[:, offset + 2:offset + 3], current, FINE_SEQUENCES)
        for amount in (.10, .15, .25, .30):
            sim.request('restore', name='path7')
            turn = float(np.clip(turns[-1] + rng.choice((-1., -.5, 0., .5, 1.)), -1.5, 1.5))
            current = sim.step((amount, turn))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                latent = encode([pixels(current)])
            label('precision', latent, current, FINE_SEQUENCES)
        if (episode + 1) % 10 == 0:
            print(scene, 'collected', episode + 1, '/', count, flush=True)
    records = {}
    for kind, rows in data.items():
        records[kind] = {key: torch.stack(value) if key == 'features' else torch.tensor(value)
                         for key, value in rows.items()}
    torch.save({'scene': scene, 'base_checkpoint': BASE_CHECKPOINT, **records}, output)
    print(scene, 'saved candidate data', {kind: len(row['episode']) for kind, row in records.items()}, flush=True)


@torch.inference_mode()
def evaluate(sim, encode, count, output, scene, bundle):
    heads = load_heads(bundle, scene)
    planner = LeWMPlanner(encode)
    episodes = []

    def step_result(control, observation, index):
        return {'command_distance_m': control[0], 'turn': control[1], 'position': observation['position'],
                'realized_action': observation['realized_forward_left_yaw'],
                'euclidean_distance_m': distance(observation, goal), 'candidate_index': index}

    def rollout(frames, actions, limit, head=None, scale=1., save_entry=False):
        frames, actions = list(frames), list(actions)
        steps, initial_scores, entry = [], None, None
        for step in range(limit):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                history = encode(frames[-3:])
                if head is None:
                    scores = planner.score(history, actions, goal_z)
                else:
                    scores, _ = head(state_features(history.float(), goal_z.float()))
                    scores = -scores  # The ranker emits higher values for better candidates.
            if not torch.isfinite(scores).all():
                raise ValueError('Invalid candidate scores')
            if step == 0:
                initial_scores = scores[0].float().tolist()
            index = int(scores[0].argmin())
            length, turn = LONG_SEQUENCES[index][0]
            control = (length * scale, turn)
            observation = sim.step(control)
            frames.append(pixels(observation))
            actions.append(observation['realized_forward_left_yaw'])
            row = step_result(control, observation, index)
            steps.append(row)
            remaining = row['euclidean_distance_m']
            if save_entry and entry is None and STOP_RADIUS <= remaining < ENTRY_RADIUS and step + 1 < limit:
                sim.request('save', name='entry')
                entry = (step + 1, observation, frames[-3:], actions[-2:])
            if remaining < STOP_RADIUS:
                break
        return {'steps': steps, 'initial_scores': initial_scores}, entry

    def precision_rollout(head, observation, limit):
        steps, stop = [], None
        for step in range(limit):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                latent = encode([pixels(observation)])
                scores, stop_logit = head(state_features(latent.float(), goal_z.float()))
            if not torch.isfinite(scores).all() or not torch.isfinite(stop_logit).all():
                raise ValueError('Invalid precision decision')
            if stop is None and stop_logit.item() >= 0:
                stop = {'decision': step, 'distance_m': distance(observation, goal)}
            index = int(scores[0].argmax())
            control = FINE_CONTROLS[index]
            observation = sim.step(control)
            steps.append(step_result(control, observation, index))
        return {'steps': steps, 'first_stop': stop}

    for episode in range(count):
        initial, path, _ = generate_task(sim, episode)
        goal = path[-1]
        frames = [pixels(obs) for obs in initial]
        actions = [obs['realized_forward_left_yaw'] for obs in initial[1:]]
        goal_frame = pixels(goal)
        goal_z = encode([goal_frame])[:, 0]
        row = {'episode': episode, 'start_position': initial[-1]['position'], 'goal_position': goal['position'],
               'history_hashes': [digest(frame) for frame in frames], 'goal_hash': digest(goal_frame)}
        sim.request('restore', name='start')
        row['baseline'], entry = rollout(frames, actions, STEP_LIMIT, save_entry=True)
        row['rank'] = {}
        for seed, head in heads['rank'].items():
            sim.request('restore', name='start')
            row['rank'][str(seed)], _ = rollout(frames, actions, STEP_LIMIT, head=head)
        if entry:
            entry_step, observation, entry_frames, entry_actions = entry
            restored = sim.request('restore', name='entry')
            if any(restored[key] != observation[key] for key in ('position', 'forward', 'rgb_png_base64')):
                raise ValueError('Entry snapshots differ')
            limit = STEP_LIMIT - entry_step
            short, _ = rollout(entry_frames, entry_actions, limit, scale=.4)
            branches = {}
            for seed, head in heads['precision'].items():
                restored = sim.request('restore', name='entry')
                branches[str(seed)] = precision_rollout(head, restored, limit)
            row['near'] = {'entry_step': entry_step, 'entry_distance_m': distance(observation, goal),
                           'short': short, 'learned': branches}
        episodes.append(row)
        print(scene, 'evaluated', episode + 1, '/', count, flush=True)
    with output.open('x') as handle:
        json.dump({'scene': scene, 'base_checkpoint': BASE_CHECKPOINT, 'bundle': str(bundle), 'episodes': episodes,
                   'note': 'Separate ranking and precision interventions. True distance scores evaluation and '
                           'near-branch entry. Precision forced-motion traces also record the first predicted '
                           'STOP for evaluation of the corresponding truncated policy.'},
                  handle, indent=2, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bridge', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, required=True)
    parser.add_argument('--bundle', type=Path)
    args = parser.parse_args()
    scene = os.environ['VALIDATION_SCENE']
    if (args.episodes < 1 or args.output.exists() or
            bool(args.bundle) == bool(os.environ.get('NAV_TRAIN_MESH'))):
        parser.error('Expected a fresh output and either a training mesh or fitted head bundle')
    encoder = Encoder()
    with Simulator(args.bridge) as sim:
        if args.bundle is None:
            collect(sim, encoder, args.episodes, args.output, scene)
        else:
            evaluate(sim, encoder, args.episodes, args.output, scene, args.bundle)
