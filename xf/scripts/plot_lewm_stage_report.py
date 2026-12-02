"""A4-sized scientific figures for the Chinese phase report; no new experiments."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'tmp/pdfs/lewm_stage_report/assets'
SEEDS = ('3072', '3073', '3074')
KINDS = ('A0', 'A1', 'A3', 'A2')
LABELS = {'A0': 'A0  Continuous sequence', 'A1': 'A1  Discrete sequence',
          'A3': 'A3  Composed waypoint', 'A2': 'A2  No-action control'}
COLORS = {'A0': '#2563eb', 'A1': '#9333ea', 'A3': '#059669', 'A2': '#64748b'}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    curves = json.loads((ROOT / 'outputs/matched_v2_20261024/curves.json').read_text())
    results = json.loads((ROOT / 'outputs/matched_v2_20261024/combined_results.json').read_text())
    plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9.5, 'axes.labelsize': 8.5,
                         'xtick.labelsize': 8, 'ytick.labelsize': 8, 'font.family': 'DejaVu Sans'})
    handles = [Line2D([0], [0], color='#2563eb', lw=1.8, label='Train: epoch mean'),
               Line2D([0], [0], color='#ea580c', lw=1.8, ls='--', label='Seen validation: 10 batches')]
    def series(ax, kind, metric):
        for key, color, style in [('train_epoch_means', '#2563eb', '-'), ('seen_val_epoch', '#ea580c', '--')]:
            values = np.array([curves['runs'][kind][s][key][metric] for s in SEEDS])
            if values.shape != (3, 10) or not np.isfinite(values).all():
                raise ValueError('invalid curve')
            x = np.arange(1, 11) * 50
            mean, sd = values.mean(0), values.std(0, ddof=1)
            ax.plot(x, mean, style, color=color, lw=1.6)
            ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=.12)
        ax.set_xlim(50, 500)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.18)
        ax.spines[['top', 'right']].set_visible(False)
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.55), sharey=True)
    for ax, kind in zip(axes.flat, KINDS):
        series(ax, kind, 'pred_loss')
        ax.set_title(LABELS[kind], loc='left')
        ax.set_xticks([100, 200, 300, 400, 500])
        ax.set_xlabel('Optimizer updates')
    for ax in axes[:, 0]:
        ax.set_ylabel('Prediction MSE')
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.51, 1.0), ncol=2, frameon=False, fontsize=8.5)
    fig.subplots_adjust(top=.88, bottom=.11, left=.105, right=.98, hspace=.58, wspace=.18)
    fig.savefig(OUT / 'prediction.png', dpi=220, facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(7, 4.2), sharey='row')
    for column, kind in enumerate(KINDS):
        for row, metric in enumerate(('sigreg_loss', 'loss')):
            ax = axes[row, column]
            series(ax, kind, metric)
            ax.set_xticks([100, 300, 500])
            ax.set_xlabel('Updates')
            if row == 0:
                ax.set_title(kind, loc='left')
        if column == 0:
            axes[0, column].set_ylabel('SIGReg')
            axes[1, column].set_ylabel('Total loss')
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.51, 1), ncol=2, frameon=False, fontsize=8)
    fig.subplots_adjust(top=.86, bottom=.12, left=.095, right=.99, hspace=.55, wspace=.18)
    fig.savefig(OUT / 'regularization.png', dpi=240, facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(7, 4.75), sharex=True)
    x = np.arange(3)
    for ax, control, title in zip(axes, ('shuffled', 'persistence'),
                                  ('Correct action vs shuffled action', 'Prediction vs copying the current latent')):
        for kind in KINDS:
            if kind == 'A2' and control == 'shuffled':
                continue
            values = np.array([[100 * (results[kind][s]['splits'][split]['last_future_position_mse'][control]
                                      - results[kind][s]['splits'][split]['last_future_position_mse']['matched'])
                                / results[kind][s]['splits'][split]['last_future_position_mse'][control]
                                for split in ('train', 'seen_val', 'unseen_val')] for s in SEEDS])
            ax.errorbar(x, values.mean(0), yerr=values.std(0, ddof=1), marker='o', ms=4,
                        lw=1.6, capsize=3, color=COLORS[kind])
        ax.set_title(title, loc='left')
        ax.set_ylabel('MSE reduction (%)')
        ax.axhline(0, color='#334155', lw=.8, ls='--')
        ax.set_xlim(-.13, 2.13)
        ax.grid(axis='y', alpha=.18)
        ax.spines[['top', 'right']].set_visible(False)
    axes[1].set_xticks(x, ['Train\n2,067 windows', 'Seen new trajectories\n411 windows', 'Unseen scenes\n1,477 windows'])
    handles = [Line2D([0], [0], color=COLORS[k], marker='o', ms=4, lw=1.6,
                      label=k + (' (lower panel only)' if k == 'A2' else '')) for k in KINDS]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52, 1), ncol=4, frameon=False, fontsize=8)
    fig.subplots_adjust(top=.88, bottom=.14, left=.12, right=.97, hspace=.4)
    fig.savefig(OUT / 'controls.png', dpi=220, facecolor='white')
    plt.close(fig)
    print('REPORT_FIGURES_READY', OUT)


if __name__ == '__main__':
    main()
