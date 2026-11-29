"""Analyze paired fixed-state 1k-update multistep pilot without pseudoreplication."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / 'outputs/multistep_10k_20261116'
OLD = ROOT / 'outputs/paired_horizon_20261116'
rng = np.random.default_rng(42)
summary = {}
for new_id, old_id in ((23316968, 23304658), (23316970, 23304659)):
    data = json.loads((HERE / f'own_multistep_10k_plan_{new_id}.json').read_text())
    prior = json.loads((OLD / f'own_horizon_compare_{old_id}.json').read_text())
    episodes = data['episodes']
    assert len(episodes) == len(prior['episodes']) == 20
    assert len({tuple(e['start']) for e in episodes}) == 20
    matching = all(all(a[k] == b[k] for k in ('start', 'goal', 'history_hashes', 'goal_hash')) and
                   all([x['frame_sha256'] for x in a['outcomes'][h]] ==
                       [x['frame_sha256'] for x in b['outcomes'][h]] for h in ('2', '4'))
                   for a, b in zip(episodes, prior['episodes']))
    scene = data['scene']
    summary[scene] = {'episodes': len(episodes), 'matches_previous_images_and_positions': matching,
                      'mean_initial_distance_m': float(np.mean([e['initial_distance_m'] for e in episodes])),
                      'horizons': {}}
    for h in ('2', '4'):
        rows = []
        for ep in episodes:
            assert len(ep['models']) == 6 and len(ep['outcomes'][h]) == 36
            truth = np.array([x['end_distance_m'] for x in ep['outcomes'][h]])
            assert np.isfinite(truth).all()
            groups = {'control': [], 'rollout': []}
            for name, values in ep['models'].items():
                group = 'control' if '_rollout2_10k_control_' in name else 'rollout' if '_rollout2_10k_rollout_' in name else None
                assert group
                v = values[h]
                pred = np.asarray(v['predicted_goal_scores'])
                actual = np.asarray(v['actual_goal_scores'])
                assert pred.shape == actual.shape == (36,) and np.isfinite(pred).all() and np.isfinite(actual).all()
                groups[group].append((float(truth[pred.argmin()]), float(truth[actual.argmin()]), float(spearmanr(pred, truth).statistic)))
            assert all(len(v) == 3 for v in groups.values())
            rows.append({'control': np.mean(groups['control'], axis=0), 'rollout': np.mean(groups['rollout'], axis=0),
                         'random': truth.mean(), 'oracle': truth.min()})
        delta = np.array([r['rollout'][0] - r['control'][0] for r in rows])
        boot = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(axis=1)
        summary[scene]['horizons'][h] = {
            'control_selected_m': float(np.mean([r['control'][0] for r in rows])),
            'rollout_selected_m': float(np.mean([r['rollout'][0] for r in rows])),
            'rollout_minus_control_m': float(delta.mean()),
            'paired_episode_bootstrap_95ci_m': np.quantile(boot, [.025, .975]).tolist(),
            'random_m': float(np.mean([r['random'] for r in rows])),
            'oracle_m': float(np.mean([r['oracle'] for r in rows])),
            'control_true_image_m': float(np.mean([r['control'][1] for r in rows])),
            'rollout_true_image_m': float(np.mean([r['rollout'][1] for r in rows])),
            'control_rank_vs_distance': float(np.mean([r['control'][2] for r in rows])),
            'rollout_rank_vs_distance': float(np.mean([r['rollout'][2] for r in rows]))}
(HERE / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2))
