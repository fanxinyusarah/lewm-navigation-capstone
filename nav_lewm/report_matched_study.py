"""Render only the matched-v2 study, with auditable loss and control metrics."""
import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from nav_lewm.export_matched_curves import parse_csv


SEEDS = ('3072', '3073', '3074')
SPLITS = ('train', 'seen_val', 'unseen_val')
LABELS = {'A0': 'Continuous sequence (A0)', 'A1': 'Discrete sequence (A1)',
          'A3': 'Composed waypoint (A3)', 'A2': 'No-action control (A2)'}
CN = {'A0': '五步连续运动', 'A1': '五个离散动作', 'A3': '单个合成 waypoint', 'A2': '无动作对照'}
COLORS = {'A0': '#2563eb', 'A1': '#9333ea', 'A3': '#059669', 'A2': '#64748b'}


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def curve(data, condition, key, metric):
    array = np.array([data['runs'][condition][seed][key][metric] for seed in SEEDS])
    if array.shape != (3, 10) or not np.isfinite(array).all():
        raise ValueError(f'invalid curve: {condition}/{key}/{metric}')
    return array


def save(fig, folder, name):
    for extension in ('png', 'svg'):
        fig.savefig(folder / f'{name}.{extension}', dpi=180, facecolor='white')
    plt.close(fig)


def draw_curve(axis, data, condition, metric):
    x = np.arange(1, 11) * 50
    for source, color, style, label in [('train_epoch_means', '#2563eb', '-', 'Train: epoch mean'),
                                         ('seen_val_epoch', '#ea580c', '--', 'Seen validation: 10 batches')]:
        values = curve(data, condition, source, metric)
        mean, sd = values.mean(0), values.std(0, ddof=1)
        axis.plot(x, mean, color=color, linestyle=style, lw=2, label=label)
        axis.fill_between(x, mean - sd, mean + sd, color=color, alpha=.13)
    axis.set_xlim(50, 500)
    axis.set_ylim(bottom=0)
    axis.set_xlabel('Completed optimizer updates')
    axis.grid(alpha=.18)
    axis.spines[['top', 'right']].set_visible(False)


def figures(data, evaluations, output):
    folder = output / 'figures'
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 11, 'axes.titlesize': 13, 'svg.fonttype': 'none',
                         'font.family': 'DejaVu Sans'})
    note = ('Same frozen split / RGB windows / 500 updates; mean +/- sample SD over 3 training seeds.\n'
            'Train: 50 updates averaged per point. Seen validation: first 320 of 411 windows. Learned latent targets change; raw MSE is not a representation ranking.')
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.7), sharey=True)
    for axis, condition in zip(axes, ('A0', 'A1', 'A3')):
        draw_curve(axis, data, condition, 'pred_loss')
        axis.set_title(LABELS[condition])
    axes[0].set_ylabel('Prediction MSE (all three target positions)')
    fig.suptitle('Matched-window navigation LeWM: prediction loss', fontsize=17, y=.98)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center',
               bbox_to_anchor=(.5, .91), ncol=2, frameon=False)
    fig.text(.5, .025, note, ha='center', fontsize=9, color='#475569')
    fig.subplots_adjust(top=.77, bottom=.23, left=.065, right=.985, wspace=.18)
    save(fig, folder, 'prediction_loss_curves')

    fig, axes = plt.subplots(3, 4, figsize=(18, 12), sharey='row')
    terms = [('pred_loss', 'Prediction MSE'), ('sigreg_loss', 'SIGReg (unweighted)'),
             ('loss', 'Total loss: MSE + 0.09 x SIGReg')]
    for column, condition in enumerate(('A0', 'A1', 'A3', 'A2')):
        for row, (metric, ylabel) in enumerate(terms):
            draw_curve(axes[row, column], data, condition, metric)
            if column == 0:
                axes[row, column].set_ylabel(ylabel)
            if row == 0:
                axes[row, column].set_title(LABELS[condition])
    fig.suptitle('Matched-window LeWM: prediction, SIGReg and total loss', fontsize=17, y=.99)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center',
               bbox_to_anchor=(.5, .965), ncol=2, frameon=False)
    fig.text(.5, .015, note, ha='center', fontsize=9, color='#475569')
    fig.subplots_adjust(top=.90, bottom=.11, left=.065, right=.985, hspace=.38, wspace=.17)
    save(fig, folder, 'all_loss_curves')

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.3))
    x = np.arange(3)
    markers = {'A0': 'o', 'A1': '^', 'A3': 's', 'A2': 'D'}
    for axis, control, title in zip(axes, ('shuffled', 'persistence'),
                                     ('Does the correct action help?', 'Does prediction beat copying the current latent?')):
        for condition in ('A0', 'A1', 'A3', 'A2'):
            if condition == 'A2' and control == 'shuffled':
                continue
            matrix = np.array([[
                100 * (evaluations[condition][seed]['splits'][split]['last_future_position_mse'][control]
                       - evaluations[condition][seed]['splits'][split]['last_future_position_mse']['matched'])
                / evaluations[condition][seed]['splits'][split]['last_future_position_mse'][control]
                for split in SPLITS] for seed in SEEDS])
            mean, sd = matrix.mean(0), matrix.std(0, ddof=1)
            axis.errorbar(x, mean, yerr=sd, color=COLORS[condition], marker=markers[condition],
                          lw=1.8, capsize=4, markersize=6)
            for index in range(3):
                axis.scatter(x + (index - 1) * .018, matrix[index], color=COLORS[condition], s=12, alpha=.3)
        axis.axhline(0, color='#334155', lw=1, linestyle='--')
        axis.set_title(title, fontsize=12)
        axis.set_xticks(x, ['Train\n2,067 windows', 'Seen-scene new trajectories\n411 windows', 'Unseen scenes\n1,477 windows'])
        axis.set_ylabel(f'MSE reduction vs {control} (%)')
        axis.set_xlim(-.18, 2.18)
        axis.grid(axis='y', alpha=.18)
        axis.spines[['top', 'right']].set_visible(False)
    handles = [Line2D([0], [0], color=COLORS[k], marker=markers[k], lw=1.8,
                      label=LABELS[k] + (' [right panel only]' if k == 'A2' else ''))
               for k in ('A0', 'A1', 'A3', 'A2')]
    fig.suptitle('Final future position: within-model action and persistence controls', fontsize=16, y=.98)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .91), ncol=2, frameon=False, fontsize=10)
    fig.text(.5, .025,
             'Positive = better than the stated control. All windows; mean +/- sample SD of per-seed relative gains.\n'
             'Error bars describe training seeds, not dataset confidence intervals. Different learned latent targets still prevent a definitive representation ranking.',
             ha='center', fontsize=9, color='#475569')
    fig.subplots_adjust(top=.71, bottom=.24, left=.065, right=.985, wspace=.23)
    save(fig, folder, 'future_prediction_controls')


def load_evaluations(waypoint, sequence):
    datasets = {}
    for directory, pattern, mapping in [
            (waypoint, 'generalization_v2_s*.json', {'continuous': 'A3', 'no_action': 'A2'}),
            (sequence, 'aligned_actions_v2_s*.json', {'continuous': 'A0', 'discrete': 'A1'})]:
        found = set()
        for path in sorted(directory.glob(pattern)):
            record = json.loads(path.read_text())
            seed = str(record['seed'])
            if seed not in SEEDS or seed in found or record['smoke']:
                raise ValueError(f'invalid full evaluation: {path}')
            found.add(seed)
            for source, target in mapping.items():
                model = record['models'][source]
                for split, count in zip(SPLITS, (2067, 411, 1477)):
                    item = model['splits'][split]
                    if item['samples'] != count:
                        raise ValueError('unexpected evaluation coverage')
                    for metric in ('all_position_mse', 'last_future_position_mse'):
                        if not all(math.isfinite(v) and v >= 0 for v in item[metric].values()):
                            raise ValueError('invalid evaluation metric')
                datasets.setdefault(target, {})[seed] = {'source': str(path.resolve()), **model}
        if found != set(SEEDS):
            raise ValueError(f'missing evaluation seeds: {directory}')
    return datasets


def mean_metric(evaluations, condition, split, key):
    return np.mean([evaluations[condition][s]['splits'][split]['last_future_position_mse'][key] for s in SEEDS])


def report(data, evaluations, output):
    lines = ['# 组会汇报：导航 LeWM 动作表征对照', '',
             '整理日期：2026-10-24。范围：相同窗口的500次更新小规模实验；不是完整论文复现或闭环导航结果。', '',
             '## 可以直接汇报的一段话', '',
             '我已经把 LeWM 迁移到模拟导航数据上，完成了三种动作表示的对照：五步连续运动、五个离散动作，以及单个合成 waypoint。'
             '它们使用相同的图像窗口、数据划分和训练预算，每种跑了三个随机种子，并保留无动作对照；prediction MSE、SIGReg 和总 loss 都有完整记录。'
             '结果是：模型在训练集上会利用动作，在熟悉场景的新轨迹上，正确动作也比打乱动作好；但真正未来位置的预测在两个验证集上都没超过直接复制当前 latent 的基线，'
             '新场景上也没有动作优势。所以目前不能选出可靠的最佳动作表示，主要待解决的是预测的泛化能力。', '',
             '## 1. 实验设置', '',
             '- 模型：从头训练独立 LeWM；历史3张图像，预测下一采样时刻的视觉 latent；不生成RGB图片。',
             '- 时间定义：采样间隔5个原始帧；三种条件看到同样的历史图像、预测同一个未来图像时刻。',
             '- 动作：A0为5步连续运动（15维）；A1为5个有序源命令 token；A3为合成的位移＋朝向（3维）；A2去掉动作 embedding。',
             '- 预算：每组3 seeds（3072/3073/3074），batch32，10轮×50次更新＝500 updates；MSE＋0.09×SIGReg。',
             '- 数据：InternData-N1 VLN-CE／MP3D模拟轨迹，参考NavDP的数据适配思路；不是严格重采集NavDP数据。',
             '- 划分：5个训练场景、4个同场景验证场景、2个未见场景；按原始轨迹组留出，重复完整位姿轨迹不跨训练／验证。',
             '- 窗口：训练2,067，同场景验证411，未见场景验证1,477。训练仅20组不同完整位姿轨迹，同场景验证仅5组；窗口不独立。', '',
             '## 2. 先给老师看哪几张图', '',
             '1. `figures/prediction_loss_curves.png`：三种动作表示的训练／同场景验证 prediction loss。',
             '2. `figures/future_prediction_controls.png`：真正未来位置的完整数据评估，判断动作是否有用、是否超过复制当前 latent。',
             '3. `figures/all_loss_curves.png`：prediction、SIGReg、total三项loss，含无动作模型，供检查细节。', '',
             '**曲线口径：**训练每点为50次更新的均值；验证每点仅为同场景验证集前10批、共320个窗口。'
             '完整411个同场景／1,477个未见场景的评估另见动作对照图和下表，不能混为一谈。阴影／误差线是3个训练seed的样本标准差，不是数据集置信区间。', '',
             '## 3. Loss曲线的首末轮数值', '',
             '以下是3 seeds平均。训练为每轮50次更新均值，验证为前10批聚合值；它们是三个目标位置平均的训练目标，不是仅最后未来位置。', '',
             '| 条件 | 训练 prediction：首轮→末轮 | 同场景验证 prediction：首轮→末轮 | 末轮SIGReg：训练／验证 | 末轮总loss：训练／验证 |',
             '| --- | ---: | ---: | ---: | ---: |']
    for condition in ('A0', 'A1', 'A3', 'A2'):
        train = curve(data, condition, 'train_epoch_means', 'pred_loss').mean(0)
        val = curve(data, condition, 'seen_val_epoch', 'pred_loss').mean(0)
        reg = [curve(data, condition, source, 'sigreg_loss').mean(0)[-1] for source in ('train_epoch_means', 'seen_val_epoch')]
        total = [curve(data, condition, source, 'loss').mean(0)[-1] for source in ('train_epoch_means', 'seen_val_epoch')]
        lines.append(f'| {condition} {CN[condition]} | {train[0]:.5f} → {train[-1]:.5f} | {val[0]:.5f} → {val[-1]:.5f} | {reg[0]:.4f}／{reg[1]:.4f} | {total[0]:.5f}／{total[1]:.5f} |')
    lines += ['', '三种表示的训练误差持续下降；同场景验证误差在前半段下降，约250次更新附近到低点后趋于平台或回升。'
              '因此不能说验证完全没有改善，也不能仅凭训练／验证差距确定唯一失败原因。完整评估统一用固定第10轮checkpoint，没有按曲线低点重新挑选模型。', '',
              '**不能按跨模型原始loss高低宣布赢家：**每个模型都在学习自己的encoder和target latent；'
              '训练过程中target也会改变。曲线用于检查拟合、稳定性与训练／验证差距。', '',
              '## 4. 真正未来位置的完整评估', '',
              '表中为三个seed的平均MSE，越低越好。每一行内部使用同一模型、同一target latent进行干预；不能跨模型直接排名。', '',
              '| 表征 | 数据 | 正确动作 | 打乱动作 | 复制当前latent |',
              '| --- | --- | ---: | ---: | ---: |']
    split_labels = {'train': '训练', 'seen_val': '同场景新轨迹', 'unseen_val': '未见场景'}
    for condition in ('A0', 'A1', 'A3'):
        for split in SPLITS:
            values = [mean_metric(evaluations, condition, split, key) for key in ('matched', 'shuffled', 'persistence')]
            lines.append(f'| {condition} {CN[condition]} | {split_labels[split]} | ' + ' | '.join(f'{v:.6f}' for v in values) + ' |')
    lines += ['', '三个seed、三种表征在最后未来位置的方向均一致：训练集胜过打乱和复制；同场景新轨迹胜过打乱但输给复制；未见场景输给打乱和复制。', '',
              '**指标区别：**A1在未见场景的三个位置平均MSE为0.317210（正确）对0.319331（打乱），看起来略有收益；'
              '但真正未来位置为0.323414对0.313907，三个seed都没有收益。前两个target属于整体history中的图像；逐位置的因果训练目标本身合法，'
              '但不能把其平均误差与最后历史图像之后的未来误差混为一谈。', '',
              '## 5. 现在可以／不可以说什么', '',
              '- 可以说：导航LeWM的数据适配、训练、动作表示对照和完整评估已跑通，且已发现部分条件下的动作利用。',
              '- 可以说：目前500-update小规模实验的held-out future prediction仍未超过简单基线，暂时没有可靠赢家。',
              '- 不能说：动作表示完全没用、老师的方向无效、离散动作最好、模型已实现导航、已证明唯一失败根因。',
              '- L1/L2并未做独立消融：当前选用MSE/L2。SIGReg不是VAE的逐样本KL；未额外添加Gaussian/KL目标。', '',
              '## 6. 请老师确认的下一步', '',
              '1. 是否接受当前InternData-N1模拟轨迹及连续动作的实际运动proxy，还是需要按NavDP pipeline重采集commanded waypoint？',
              '2. 是否先扩充不同轨迹／场景，并约定更长的固定训练预算？目前应优先确认数据与规模，不直接添加semantic任务。',
              '3. 下一阶段仍以future prediction为验收，还是需要接MPC/controller并报告导航成功率？L1对L2是否另有明确要求？', '',
              '## 7. 已完成范围与追溯', '',
              '三种表征的同窗口pilot已完成；新数据、更长训练、独立L1/L2消融、semantic和闭环控制均未在本次整理中启动。'
              'W&B是离线记录，没有在线页面。没有设置定时检查。', '',
              '- `curves.json`：12个模型各500次更新及10轮验证聚合值，附原CSV路径、job ID和SHA256。',
              '- `raw/`与`configs/`：原始CSV与对应训练配置备份。',
              '- `evaluations/`：三个seed的完整评估与两份数据划分manifest。',
              '- `combined_results.json`：全部干预结果的合并记录；PNG用于截图，SVG用于无损排版。', '']
    (output / 'meeting_brief.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir', type=Path, required=True)
    parser.add_argument('--waypoint-evaluations', type=Path, required=True)
    parser.add_argument('--sequence-evaluations', type=Path, required=True)
    args = parser.parse_args()
    output = args.report_dir
    data = json.loads((output / 'curves.json').read_text())
    for condition, runs in data['runs'].items():
        if set(runs) != set(SEEDS):
            raise ValueError('missing curve seeds')
        for run in runs.values():
            path = output / run['local_csv']
            if hashlib.sha256(path.read_bytes()).hexdigest() != run['source_csv_sha256']:
                raise ValueError('CSV provenance hash mismatch')
            parsed = parse_csv(path)
            if any(parsed[key] != run[key] for key in parsed):
                raise ValueError('exported curve differs from raw CSV')
    manifest = json.loads((args.sequence_evaluations / 'manifest.json').read_text())
    frozen = args.waypoint_evaluations / 'split_manifest.json'
    if manifest['reference_manifest_sha256'] != hashlib.sha256(frozen.read_bytes()).hexdigest():
        raise ValueError('not the same frozen split')
    evaluations = load_evaluations(args.waypoint_evaluations, args.sequence_evaluations)
    dump(output / 'combined_results.json', evaluations)
    folder = output / 'evaluations'
    folder.mkdir(exist_ok=True)
    for directory, pattern in [(args.waypoint_evaluations, 'generalization_v2_s*.json'),
                                (args.sequence_evaluations, 'aligned_actions_v2_s*.json')]:
        for path in directory.glob(pattern):
            shutil.copyfile(path, folder / path.name)
    shutil.copyfile(frozen, folder / 'waypoint_split_manifest.json')
    shutil.copyfile(args.sequence_evaluations / 'manifest.json', folder / 'sequence_manifest.json')
    figures(data, evaluations, output)
    report(data, evaluations, output)
    print(f'VERIFIED 12 models x500 updates; rendered 3 PNG/SVG pairs and meeting brief: {output}')


if __name__ == '__main__':
    main()
