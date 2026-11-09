"""Plot completed stride-4/8 paired validation results for progress reporting."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

base = Path(__file__).resolve().parents[1] / 'outputs' / 'midterm_20261102'
docs = [json.loads((base / 'data' / f'aligned_s{s}.json').read_text()) for s in (3072, 3073, 3074)]
assert all(x['selected'] == 3200 and x['common_anchors'] == 76197 for x in docs)
horizons = [8, 16, 40]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
for stride, color in [('4', '#376ba0'), ('8', '#db8037')]:
    ratios = np.array([[d['results'][stride]['raw_frame_horizons'][str(h)]['model_over_copy'] for h in horizons] for d in docs])
    benefits = np.array([[100*d['results'][stride]['raw_frame_horizons'][str(h)]['matched_reduction_vs_shuffled'] for h in horizons] for d in docs])
    for ax, vals in zip(axes, [ratios, benefits]):
        for row in vals:
            ax.plot(horizons, row, color=color, alpha=.25, linewidth=1, marker='o', markersize=3)
        ax.plot(horizons, vals.mean(0), color=color, linewidth=2.2, marker='o', markersize=5, label=f'Stride {stride}')
axes[0].axhline(1, color='#555555', linestyle='--', linewidth=1, label='Copy-last baseline')
axes[1].axhline(0, color='#555555', linestyle='--', linewidth=1)
axes[0].set_ylabel('Model MSE / copy-last MSE')
axes[1].set_ylabel('MSE reduction vs shuffled action (%)')
axes[0].set_title('Prediction relative to copy-last')
axes[1].set_title('Action sensitivity')
for ax in axes:
    ax.set_xlabel('Prediction horizon (original frames)')
    ax.set_xticks(horizons)
    ax.grid(axis='y', alpha=.2)
    ax.spines[['top', 'right']].set_visible(False)
axes[0].legend(frameon=False, fontsize=9, loc='best')
fig.suptitle('MP3D held-out validation: matched trajectories', fontsize=13)
fig.savefig(base / 'stride_comparison.png', dpi=220, bbox_inches='tight')
print(base / 'stride_comparison.png')
