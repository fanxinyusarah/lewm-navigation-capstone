"""Create meeting figures from verified training/validation/intervention logs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


SEEDS = ('3072', '3073', '3074')
PANELS = [('A0', 'A0 control', 'Continuous increments (A0)'),
          ('A1', 'A0 control', 'Discrete tokens (A1)'),
          ('A3', 'A3 control', 'Composed waypoint (A3)')]
SERIES = [('action train', '#2563eb', '-'), ('no-action train', '#64748b', '-'),
          ('action val', '#ea580c', '--'), ('no-action val', '#a21caf', '--')]


def values(data, condition, metric):
    array = np.array([data[condition][seed]['metrics'][metric] for seed in SEEDS])
    if array.shape != (3, 10) or not np.isfinite(array).all():
        raise ValueError(f'Invalid curves: {condition}/{metric}')
    return array


def draw(axis, train, val, condition, control, metric):
    sources = [(train, condition), (train, control), (val, condition), (val, control)]
    x = np.arange(1, 11) * 50
    for (data, key), (label, color, style) in zip(sources, SERIES):
        array = values(data, key, metric)
        mean, sd = array.mean(0), array.std(0, ddof=1)
        axis.plot(x, mean, style, color=color, lw=1.8, label=label)
        axis.fill_between(x, mean - sd, mean + sd, color=color, alpha=.09)
    axis.set_xlabel('Optimizer updates')
    axis.grid(alpha=.18)
    axis.set_xlim(50, 500)
    axis.spines['top'].set_visible(False)
    axis.spines['right'].set_visible(False)


def save(fig, folder, name):
    fig.savefig(folder / (name + '.png'), dpi=180, facecolor='white')
    fig.savefig(folder / (name + '.svg'), facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report-dir', type=Path, required=True)
    args = parser.parse_args()
    folder = args.report_dir / 'figures'
    folder.mkdir(parents=True, exist_ok=True)
    val = json.loads((args.report_dir / 'training_validation_curves.json').read_text())
    train_path = args.report_dir / 'training_curves.json'
    train = json.loads(train_path.read_text())
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 12, 'axes.labelsize': 10,
                         'svg.fonttype': 'none', 'font.family': 'DejaVu Sans'})
    handles = [Line2D([0], [0], color=color, linestyle=style, lw=2, label=label)
               for label, color, style in SERIES]
    note = ('Mean +/- sample SD over 3 training seeds. Train: mean of 50 updates/epoch; val: first 10 batches/epoch.\n'
            'Latent targets change during training. Raw losses across learned models are not a controlled ranking. A3 uses different clip coverage.')
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
    for axis, (condition, control, title) in zip(axes, PANELS):
        draw(axis, train, val, condition, control, 'pred_loss_epoch')
        axis.set_title(title)
        axis.set_ylabel('Prediction MSE')
    fig.suptitle('Navigation LeWM: prediction loss over 500 updates', fontsize=16, y=.98)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .925), ncol=4, frameon=False)
    fig.text(.5, .025, note, ha='center', fontsize=9, color='#475569')
    fig.subplots_adjust(top=.79, bottom=.23, left=.06, right=.98, wspace=.26)
    save(fig, folder, 'prediction_loss_curves')
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    metrics = [('pred_loss_epoch', 'Prediction MSE'), ('sigreg_loss_epoch', 'SIGReg (unweighted)'),
               ('loss_epoch', 'Total loss: MSE + 0.09 x SIGReg')]
    for col, (condition, control, title) in enumerate(PANELS):
        for row, (metric, label) in enumerate(metrics):
            draw(axes[row, col], train, val, condition, control, metric)
            axes[row, col].set_ylabel(label)
            if row == 0:
                axes[row, col].set_title(title)
    fig.suptitle('Navigation LeWM: prediction, regularization and total loss', fontsize=16, y=.99)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .965), ncol=4, frameon=False)
    fig.text(.5, .015, note, ha='center', fontsize=9, color='#475569')
    fig.subplots_adjust(top=.90, bottom=.10, left=.065, right=.98, hspace=.38, wspace=.27)
    save(fig, folder, 'all_loss_curves')
    result = json.loads((args.report_dir / 'intervention_results.json').read_text())
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), sharey=True)
    colors = ['#2563eb', '#ea580c', '#059669']
    for axis, ((name, rows), (_, _, title)) in zip(axes, zip(result.items(), PANELS)):
        assert len(rows) == 3
        for row, color in zip(rows, colors):
            axis.plot(range(3), [row[k] for k in ('matched', 'shuffled', 'zero')],
                      '-o', color=color, lw=1.7, label=f"seed {row['seed']}")
        axis.set_title(title + f"\n{rows[0]['samples']:,} held-out clips")
        axis.set_xticks(range(3), ['Matched', 'Shuffled', 'Zero\nembedding'])
        axis.set_xlim(-.2, 2.25)
        axis.set_ylabel('Full-validation prediction MSE (lower is better)')
        axis.grid(axis='y', alpha=.2)
        axis.spines['top'].set_visible(False)
        axis.spines['right'].set_visible(False)
    fig.suptitle('Correct actions did not reduce held-out prediction error in this pilot', fontsize=15, y=.98)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5,.92), ncol=3, frameon=False)
    fig.text(.5, .03, 'Compare interventions within each seed/model. Different panels have different learned targets; do not rank representations by raw MSE.',
             ha='center', fontsize=9, color='#475569')
    fig.subplots_adjust(top=.76, bottom=.16, left=.07, right=.98, wspace=.25)
    save(fig, folder, 'action_intervention_results')
    print(f'Saved 3 PNG/SVG figure pairs to {folder}')


if __name__ == '__main__':
    main()
