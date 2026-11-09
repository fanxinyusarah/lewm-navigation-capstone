"""Plot training-epoch means and limited validation metrics from B1 CSV."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument('csv', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    with args.csv.open(newline='') as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    for ax, metric, title in zip(axes, ('pred_loss', 'inv_loss', 'sigreg_loss'),
                                 ('Future latent MSE', 'Inverse action MSE', 'SIGReg')):
        train, valid = defaultdict(list), {}
        for row in rows:
            if row.get('epoch') and row.get('fit/' + metric):
                train[int(row['epoch']) + 1].append(float(row['fit/' + metric]))
            if row.get('epoch') and row.get('validate/' + metric + '_epoch'):
                valid[int(row['epoch']) + 1] = float(row['validate/' + metric + '_epoch'])
        if len(train) != 10 or any(len(v) != 50 for v in train.values()) or len(valid) != 10:
            raise ValueError(f'unexpected epoch or batch count for {metric}')
        ax.plot(sorted(train), [mean(train[e]) for e in sorted(train)], marker='o', label='Train: epoch mean')
        ax.plot(sorted(valid), [valid[e] for e in sorted(valid)], marker='s', label='Validation: 20 batches')
        ax.set_title(title); ax.set_xlabel('Epoch (50 training updates)'); ax.grid(alpha=.25)
        ax.legend(fontsize=7)
    axes[0].set_ylabel('Loss')
    fig.suptitle('Own B1, stride 8, seed 3072 (500 updates)', fontsize=12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
