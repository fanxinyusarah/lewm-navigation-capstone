# yf：LeWM on NavDP（B1 与动作表示）

这个目录放的是 yf 的实验代码、配置和结果，**原样搬过来，没有改过**，方便两边对照 B1 的设置。暂时不和仓库的主线代码（`data/`、`training/` 等）合并，等设置对齐以后再统一。

- 代码来源：[yf2685-beep/le-wm](https://github.com/yf2685-beep/le-wm) 的 `nav` 分支，commit `e54806f`。这是 LeWM 上游的 fork，只新增了 `nav/` 和 `config/train/lewm_nav.yaml`，LeWM 本体（`jepa.py`、`module.py`、`utils.py`）没有改动。
- **先看 [docs/B1_ALIGNMENT.md](docs/B1_ALIGNMENT.md)**：两边 B1 设置的逐项对比和对齐建议。

## 目录

| 路径 | 内容 |
| --- | --- |
| [nav/convert_navdp.py](nav/convert_navdp.py) | NavDP 原始轨迹 → 按场景划分的 `train/val/test.h5`，划分写在 `splits.json` |
| [nav/navdp_geometry.py](nav/navdp_geometry.py) | 位姿 → 局部位移 (dx, dy, dθ)，以及 xy/xyt/xysc/disc/dbin 几种表示 |
| [nav/navdp_dataset.py](nav/navdp_dataset.py) | HDF5 读取，按 `frameskip` 取观测，并把动作转换成指定的表示 |
| [nav/train_nav.py](nav/train_nav.py) | 训练入口：MSE/L1 + SIGReg + 可选的 inverse dynamics（`loss.inv.weight`） |
| [nav/eval_latent.py](nav/eval_latent.py) | val 上的评估：单步和多步 rollout 相对 copy-last 的比值、动作置零/打乱、动作辨别 top-1、eff. rank、probe |
| [nav/summarize_stage4.py](nav/summarize_stage4.py) | 汇总成表格和曲线 |
| [nav/slurm/](nav/slurm/) | Torch 上用的 sbatch 和 sweep 文件，每行一组实验 |
| [nav/tests/test_geometry.py](nav/tests/test_geometry.py) | 几何转换的单元测试 |
| [config/train/lewm_nav.yaml](config/train/lewm_nav.yaml) | 训练配置 |
| [docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md) | 完整的实验计划和各阶段结果（①～⑤） |
| [results/](results/) | 汇总表、曲线和报告 PDF |
| [data/splits.json](data/splits.json) | 场景划分（train 54 / val 7 / test 7），报告里所有实验都用这一份 |
| [data/action_norm.json](data/action_norm.json) | 动作归一化参数（每个 frameskip 和表示的 mean/std）以及 dbin 的分箱边界，都在 train 上拟合 |

## 结果在哪里

- B1 的 λ 筛选：[results/stage5/b1_inverse_dynamics.txt](results/stage5/b1_inverse_dynamics.txt)
- B1 × 6 种动作表示（3 个 seed）：[results/stage5/b1_six_reps_fs8.txt](results/stage5/b1_six_reps_fs8.txt)
- 不加 B1 时 4 种表示的比较：[results/stage4/stage4_table.md](results/stage4/stage4_table.md)
- 逐 epoch 收敛与表示检查（Stage 6，含归一化 MSE）：[results/stage6/stage6_epochs.md](results/stage6/stage6_epochs.md)
- latent 距离能否当规划代价、多步候选排序（Stage 7，离线）：[results/stage7/README.md](results/stage7/README.md)
- 模拟器：渲染校准、分支排序（4b）、动作表示比较、“完美预测器”诊断、闭环 MPC（Habitat，7 个 val 场景）：[results/sim/README.md](results/sim/README.md)
- 报告（2026-10-30）：[results/report/LeWM_Nav_report_2026-10-30.pdf](results/report/LeWM_Nav_report_2026-10-30.pdf)

## 运行

需要把 `nav/` 和 `config/train/lewm_nav.yaml` 放进 LeWM 上游代码目录（或者直接 clone 上面的 fork），在仓库根目录运行：

```bash
export NAVDP_H5_DIR=/path/to/h5 LEWM_RUN_ROOT=/path/to/runs
python nav/convert_navdp.py --src <NavDP 原始目录> --out $NAVDP_H5_DIR --workers 12 --splits splits.json
python nav/train_nav.py nav.action_rep=xyt nav.frameskip=8 loss.inv.weight=1.0 \
  nav.clip_stride=4 trainer.max_epochs=10 seed=3072
python nav/eval_latent.py --run $LEWM_RUN_ROOT/<run_name> --split val --max-k 8 --max-clips 20000
```

脚本里的路径（`/scratch/yf2685/...`）和 Slurm 账号都是 yf 的，换人运行时需要改。

## 训练好的 checkpoint

在 Torch 上：`/scratch/yf2685/share_xf810/`，只对 xf810 开放了读权限。里面有：
- xyt、xysc 两种表示，加 B1 和不加 B1，各 3 个 seed，第 10 个 epoch 的权重
- dbin 加 B1 的 3 个 seed
- 每个 run 的 `config.yaml`、`eval_val.json`，以及 `splits.json`、`action_norm.json`
- 一份说明怎么加载的 README

权重文件比较大，不放进 git。
