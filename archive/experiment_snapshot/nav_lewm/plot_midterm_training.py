"""Summarize recorded loss trajectories, without ranking latent spaces."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

base = Path(__file__).resolve().parents[1] / 'outputs' / 'midterm_20261102'
jobs = {4: [21577057, 21577063, 21577058], 8: [21577055, 21577056, 21577062]}
fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), constrained_layout=True)
for col, stride in enumerate((4, 8)):
    curves = {k: [] for k in ('train_pred', 'val_pred', 'train_sigreg', 'val_sigreg')}
    for job in jobs[stride]:
        rows = list(csv.DictReader((base / 'data' / f'metrics_{job}.csv').open()))
        by_epoch = defaultdict(lambda: defaultdict(list))
        for row in rows:
            if not row.get('epoch'):
                continue
            epoch = int(row['epoch'])
            for src, dst in [('fit/pred_loss', 'train_pred'), ('validate/pred_loss_epoch', 'val_pred'),
                             ('fit/sigreg_loss', 'train_sigreg'), ('validate/sigreg_loss_epoch', 'val_sigreg')]:
                if row.get(src):
                    by_epoch[epoch][dst].append(float(row[src]))
        for key in curves:
            values = [np.mean(by_epoch[e][key]) for e in range(10)]
            if not np.isfinite(values).all():
                raise ValueError(f'incomplete metrics: {job} {key}')
            curves[key].append(values)
    for row_idx, (a, b, label) in enumerate([('train_pred','val_pred','Prediction MSE'), ('train_sigreg','val_sigreg','SIGReg (unweighted)')]):
        ax = axes[row_idx, col]
        for key, color, name in [(a, '#376ba0', 'Train'), (b, '#db8037', 'Validation')]:
            vals = np.asarray(curves[key])
            for series in vals:
                ax.plot(range(1, 11), series, color=color, alpha=.18, linewidth=.9)
            ax.plot(range(1, 11), vals.mean(0), color=color, linewidth=2, label=name)
        ax.set_title(f'Stride {stride} — {label}')
        ax.set_xlabel('Epoch (50 updates per epoch)')
        ax.set_ylabel(label)
        ax.set_xticks([1, 3, 5, 7, 10])
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
        if row_idx == 0 and col == 0:
            ax.legend(frameon=False)
fig.suptitle('Training diagnostics (3 seeds; validation limited to 20 batches)', fontsize=13)
fig.savefig(base / 'training_losses.png', dpi=220, bbox_inches='tight')
print(base / 'training_losses.png')
