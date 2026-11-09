# LeWM → Navigation：实验计划

> 状态：**规划阶段，尚未开始实现**。文中标 ⚠️ 的路径和决定需要确认后再动手。
> 最后更新：2026-10-22

## 1. 思路

LeWorldModel（LeWM，[arXiv 2603.19312](https://arxiv.org/abs/2603.19312)）由两部分组成：一个从像素端到端学习的 JEPA world model，以及一个 SIGReg 高斯正则。最终目标是把它用于导航控制：world model 预测执行一段动作后的未来 latent，MPC（LeWM 原生用 CEM）在 latent 空间里搜索动作序列，让预测的终点 latent 靠近目标图像的 latent。如果 MPC 输出的是 waypoint，还需要一个底层 controller 去执行。

**现阶段只做第一步：把 LeWM 迁移到导航数据上，验证它能不能学好 future latent prediction。** 闭环导航控制和 semantic supervision 都放在后面。

```
历史 K 帧 RGB ──encoder(ViT-tiny)──► z_{t-K+1..t} ─┐
                                                   ├─► predictor (AdaLN 注入动作) ──► ẑ_{t+1}
动作 a_{t-K+1..t}（不同 representation）──embedder─┘
                                                            │
真实未来帧 o_{t+1} ──encoder──► z_{t+1} ◄── L1 / MSE ───────┘
                    整个 batch 的 z ──► SIGReg（防 collapse）
```

具体任务：
1. 检查 NavDP 的数据格式和动作定义（调研结论见第 3 节）。
2. 对齐图像与动作的时间，把数据转换成 LeWM 训练框架能读的格式。
3. 用同一份数据训练 LeWM，只改动作 representation，比较它对 future latent prediction 的影响。

**Loss**
- `L = L_pred + λ · SIGReg(Z)`
- `L_pred`：预测 latent 与真实未来帧编码之间的误差。分别试 **MSE**（LeWM 原版）和 **L1**。
- `SIGReg`：保持 LeWM 原实现：1024 个随机投影，Epps–Pulley 检验，λ=0.09（代码默认值）。它约束 latent 的整体分布接近各向同性高斯，防止 representation collapse。
- **额外实验（可选）**：把预测 latent 和目标 latent 分别建模成高斯，再比较两个分布。开始前要先定义清楚，建议如下：
  - 在同一个 batch、同一个 time step 内，对预测 latent 估计 μ̂、Σ̂，对目标 latent 估计 μ、Σ。
  - 用 Gaussian W2（Bures 距离）或 KL 作为分布层面的 loss。
  - 注意它只约束分布、不约束逐样本对应，所以只能作为 `L_pred` 的补充，不能单独使用。

**动作 representation（主要比较的变量）**

| 代号 | 表示 | 每个 step 的维度 | 说明 |
|---|---|---|---|
| A1 | waypoint (x, y) | 2 | 当前 base 坐标系下相对上一步的位移 |
| A2 | waypoint + heading (x, y, θ) | 3（或用 sinθ/cosθ 表示成 4 维） | 与 NavDP 和 NWM 的动作定义一致 |
| A3 | discrete action | one-hot 4 类 | 由连续轨迹量化得到：forward / turn-left / turn-right / stop |

A3 建议**用同一份 NavDP 轨迹量化**生成，而不是换用 VLN-CE 自带的离散动作数据。否则数据分布也一起变了，比较结果就不再干净。

**评估**（在验证集上，**按场景划分**，防止同一场景同时出现在训练和验证中）
- 单步预测误差：ẑ_{t+1} 与 z_{t+1} 的 MSE / L1 / cosine 距离，按目标方差归一化。
- 多步预测误差：autoregressive rollout k = 1…8 步，画出误差随步数变化的曲线。
- Collapse 检查：
  - 每一维的 std
  - latent 协方差的 effective rank
  - SIGReg 统计量本身
  - 不同场景的 latent 是否可区分
- 必要的对照组（用来确认模型真的用上了动作）：
  - **copy-last baseline**：直接令 ẑ_{t+1} = z_t
  - **shuffled / zero action**：训练好的模型输入打乱或置零的动作
- 可选的线性 probe：从 latent 回归出相对位姿或深度，检验 latent 里有没有几何信息。

## 2. 分阶段计划

总览：

| 阶段 | 要做什么 | 应交付什么 | 状态 |
|---|---|---|---|
| ① 核查代码与数据 | 确认 LeWM 的输入和原始 loss，确认 NavDP 数据的字段和可用性 | 数据字段表、模型接口说明、缺失项清单 | ✅ 127 和 torch（账号 `torch_pr_926_general`）的环境都已验证 |
| ② 数据适配 | 构造“历史图像 + 动作 + 未来图像”样本 | Dataset adapter、样本可视化、时间与坐标检查 | ✅ 3398 条轨迹 → train/val/test 共 55 GB；单元测试 8/8 通过；可视化检查通过 |
| ③ 跑通最小训练 | 保留原始训练目标，在小数据上验证整个训练流程 | 可运行的命令、配置、checkpoint、训练曲线 | ✅ 见下方“③ 结果” |
| ④ 比较动作表示 | 在相同的数据划分和训练预算下比较 A1 / A2 / A3 | 预测误差、rollout 曲线、坍塌检查、基线对照 | ✅ 28 组 + L1 补充 6 组，见下方“④ 结果” |
| ⑤ 扩展 | 根据前面的结果，再做分布损失、MPC 或语义监督 | 独立的消融实验和分析 | 🔄 B1 反向动力学已完成（λ 筛选 + 4 种表示 × 3 seed），见“⑤-B1” |

代码约定：
- 新增的代码都放在 fork 的 `nav` 分支、`nav/` 子目录下（`Experiment/le-wm/nav/`）。LeWM 原有文件一律不改；导航训练用单独的入口 `nav/train_nav.py` 和配置 `config/train/lewm_nav.yaml`。
- 流程：在本地修改代码 → push 到 fork → 在运行机器上 `git pull`。

**运行环境（torch 账号批下来之前在 127 上跑）**

| | 127（运行） | torch（备份，账号批下来后接着跑） |
|---|---|---|
| 代码 | `/home/nyuair/yuxuan/lewm-nav/le-wm`（`nav` 分支） | `/scratch/yf2685/lewm-nav/le-wm` |
| Python 环境 | `/home/nyuair/yuxuan/lewm-nav/venv` | `/scratch/yf2685/lewm-nav/venv` |
| 转换后的数据 | `/home/nyuair/data-001/yuxuan_lewm/h5/{train,val,test}.h5` | `/scratch/yf2685/lewm-nav/h5/` |
| 运行结果 | `/home/nyuair/yuxuan/lewm-nav/runs/<run_name>/` | `/scratch/yf2685/lewm-nav/runs/` |
| 日志和报告 | `/home/nyuair/yuxuan/lewm-nav/{logs,reports}/` | `/scratch/yf2685/lewm-nav/{logs,reports}/` |

每个运行目录下有：`config.yaml`、`ckpt/last.ckpt`（每 500 步保存一次，用于断点续跑）、`weights/weights_epoch_k.pt`（每个 epoch 的权重）、`csv/metrics.csv`（训练曲线）、`DONE`（训练完成的标记）。

**防止任务被杀**：
- 所有长任务都通过 `nav/run_resilient.sh <名字> <最大重启次数> <命令>` 启动。它会脱离终端运行，日志写到 `logs/<名字>.log`；进程挂掉后，60 秒后自动重新启动。
- 训练重新启动后会自动从 `last.ckpt` 接着跑，这一点已经测试过。

**同步到 torch**：每个阶段结束后，在 torch 的传输节点上执行一次 `nav/sync_to_torch.sh [runs reports logs h5]`。它用专用 key 从 127 上用 rsync 拉取数据。

```bash
# 127：启动训练（示例）
cd /home/nyuair/yuxuan/lewm-nav/le-wm && source ../venv/bin/activate
export NAVDP_H5_DIR=/home/nyuair/data-001/yuxuan_lewm/h5 LEWM_RUN_ROOT=/home/nyuair/yuxuan/lewm-nav/runs
nav/run_resilient.sh train_xyt_fs4 5 python nav/train_nav.py nav.action_rep=xyt nav.frameskip=4

# torch：从 127 同步结果（需要先 ssh torch 登录）
ssh -o HostKeyAlias=dtn.torch.hpc.nyu.edu dtn011.hpc.nyu.edu "bash /scratch/yf2685/lewm-nav/le-wm/nav/sync_to_torch.sh runs reports logs"
```

**③ 结果**（`stage3_xyt_fs4_mse_cs4_seed3072`，在 127 上训练 10 个 epoch，用时 2 小时 10 分钟；以下为 val 集上 16,632 个片段的评估）

| 预测距离 | 0.15 m | 0.30 m | 0.61 m | 1.21 m |
|---|---|---|---|---|
| 模型 | **0.024** | **0.078** | 0.260 | 0.681 |
| copy-last | 0.031 | 0.099 | 0.263 | 0.528 |
| 动作置零 | 0.025 | 0.082 | 0.266 | 0.677 |

- 过拟合测试（1 个场景，30 个 epoch）：预测误差 0.028，copy-last 为 0.082，通过。
- 单步预测比 copy-last 好 25%，表示没有坍塌（每维标准差最小 0.57）。
- 但**模型几乎不依赖动作**：动作置零后误差只升高约 7%。超过 0.6 m 后，多步预测反而比 copy-last 差。latent 的 effective rank 为 26/192；从相邻两帧 latent 线性预测 (dx, dy, dθ) 的 R² 只有 0.26 / 0.06 / 0.07。
- 因此在 ④ 中额外加了 history_size=1 的诊断组：只给 1 帧历史，模型无法靠外推，只能依赖动作。

**④ 运行方式（torch）**：`sbatch nav/slurm/stage4.sbatch`。这是一个 Slurm 阵列任务，每一行 `nav/slurm/stage4_sweep.txt` 对应一组实验，跑完训练后自动做评估。全部结束后，用 `python nav/summarize_stage4.py --runs /scratch/yf2685/lewm-nav/runs --out /scratch/yf2685/lewm-nav/reports/stage4` 汇总成表格和曲线。所有组的样本起点都按每 4 帧取一个，这样 stride 8 和 stride 4 的样本数相同。

**④ 结果**（28 组，在 torch 的 L40S 上运行，每组约 45 分钟）。完整表格在 `results/stage4/stage4_table.md`，曲线在 `results/stage4/stage4_rollout_h{1,3}.png`，原始数据在 torch 的 `/scratch/yf2685/lewm-nav/runs/s4*`。

| 设置 | 单步 MSE（模型 / copy-last） | 动作置零后单步误差增加 | 0.6 m 处（模型 / copy-last） | 1.2 m 处（模型 / copy-last） | eff. rank |
|---|---|---|---|---|---|
| fs4, H=3（4 种表示） | 0.0232–0.0236 / 0.031 | +4% ～ +7% | 0.250–0.254 / 0.263–0.267 | 0.642–0.652 / 0.533–0.538 | ≈25 |
| fs8, H=3（4 种表示） | 0.0524–0.0531 / 0.059–0.060 | +2% ～ +4% | 0.146–0.148 / 0.157–0.160 | 0.333–0.342 / 0.324–0.333 | ≈20 |
| fs4, **H=1** 诊断组 | 0.0337–0.0344 / 0.029 | **≈0%（-0.5% ～ +0.8%）** | 0.240–0.247 / 0.234–0.236 | 0.488–0.516 / 0.473–0.479 | ≈25 |

结论：
1. **4 种动作表示之间没有可分辨的差别。** 在同一步长下，各组差异都在 seed 波动范围之内（约 ±1%），曲线几乎完全重合。所以这个问题的瓶颈不在动作怎么表示。
2. **模型基本没有学到“动作 → 未来”的关系。** H=3 时，比 copy-last 好的部分主要来自用历史帧外推；动作置零只让误差增加 2%～7%。H=1 时，模型没法外推，结果比 copy-last 还差，而且完全不用动作。
3. **步长 8 优于步长 4**：多步 rollout 的误差累积更慢，到 1.2 m 时与 copy-last 基本持平（步长 4 时差 20%）；从 latent 线性预测动作的 R² 也更高（dx/dy/dθ = 0.30 / 0.13 / 0.15，步长 4 时是 0.26 / 0.07 / 0.08）。
4. **没有完全坍塌，但 latent 维度很低**：effective rank 约 20～25（共 192 维）。latent 里的自运动信息很少，这和 LeWM 论文在 TwoRoom 上观察到的现象一致。

**④ 补充：L1 预测 loss**（`s4l1_xyt_fs{4,8}_h3_seed{3072,1,2}`，共 6 组。除了 `loss.pred=l1`，其他设置和 MSE 组完全相同。提交方式：`sbatch --array=1-6 --export=ALL,SWEEP=nav/slurm/stage4_l1_sweep.txt nav/slurm/stage4.sbatch`）

不同模型的 latent 空间尺度不一样，所以绝对 MSE 不能直接拿来比。下表用“模型误差 / copy-last 误差”的比值来比较，越小越好。评估指标统一用 MSE。

| 设置 | 单步 模型/copy-last | 1.2 m 处 模型/copy-last | 动作置零后误差增加 | eff. rank | 最小单维 std | probe R² dx/dy/dθ |
|---|---|---|---|---|---|---|
| fs4 MSE | 0.74 | 1.21 | +7.0% | 24.5 | 0.60 | 0.26 / 0.08 / 0.09 |
| fs4 **L1** | **0.57** | **1.13** | **+10.7%** | 17.0 | **0.16** | 0.24 / 0.06 / 0.06 |
| fs8 MSE | 0.89 | 1.03 | +3.7% | 20.4 | 0.50 | 0.31 / 0.14 / 0.15 |
| fs8 **L1** | **0.78** | **0.94** | **+6.7%** | 14.1 | **0.05** | 0.32 / 0.13 / 0.14 |

结论：
- L1 训练出的模型，相对 copy-last 的单步和多步误差更低，对动作的依赖也略高。
- 但 effective rank 下降了约 30%，最小单维 std 降到 0.05～0.16，说明有一部分维度接近死掉（出现了部分维度坍塌）。
- probe R² 没有提高，说明 latent 里的几何信息并没有变多。
- 所以 L1 的误差优势有一部分来自 latent 空间收缩，而不是学到了更多动作相关的信息。**主实验继续用 MSE**；L1 的这些结果作为一项消融保留。

**④ 补充诊断：动作能从历史预测出多少**（只用 HDF5 里的动作列，在 val 上统计）

用前 3 步的动作线性预测下一步动作，R²：
- fs4：dx / dy / dθ = 0.79 / 0.95 / 0.975
- fs8：dx / dy / dθ = 0.61 / 0.88 / 0.87

前进距离 dx 几乎是常数（fs4 下平均 0.15 m，标准差 0.02 m）。

也就是说，NavDP 的轨迹很平滑，当 history=3 时，动作中绝大部分信息已经包含在历史帧里，动作输入带不来多少新信息。这解释了结论 1 和 2。而 H=1 时模型同样不用动作，说明除此之外还有结构上的问题：latent 缺少自运动信息，预测器也难以学到由动作决定的小幅变化。

**⑤-B1 反向动力学辅助损失**（`s5inv_*`，xyt，seed 3072，单 seed 筛选。总损失 = L_pred + 0.09·SIGReg + λ·L_inv，其中 L_inv 是 MLP g(z_t, z_{t+1}) 预测归一化动作的 MSE。sweep 文件：`nav/slurm/stage5_inv_sweep.txt`；完整数字见 `results/stage5/b1_inverse_dynamics.txt`）

表中“动作辨别 top-1”的含义：同一段历史，从 16 个候选动作里挑出预测误差最小的那个，看是不是真实动作。随机猜的准确率是 0.0625。

| 设置 | 单步 模型/copy-last | 1.2 m 处 模型/copy-last | 动作置零后误差增加 | 动作打乱后误差增加 | 动作辨别 top-1 | eff. rank | probe R² dx/dy/dθ |
|---|---|---|---|---|---|---|---|
| fs8 H3 基线 | 0.895 | 1.032 | +3.5% | +6.1% | 0.112 | 20.2 | 0.31 / 0.15 / 0.17 |
| fs8 H3 λ=0.1 | 0.892 | 1.016 | +4.6% | +8.3% | 0.117 | 21.0 | 0.33 / 0.17 / 0.19 |
| fs8 H3 λ=0.3 | 0.781 | 0.894 | +23.7% | +43.9% | 0.225 | 21.5 | 0.35 / 0.23 / 0.24 |
| fs8 H3 **λ=1** | **0.671** | **0.754** | **+43.1%** | **+80.9%** | **0.299** | 21.7 | 0.41 / 0.24 / 0.24 |
| fs8 H3 λ=3 | 0.596 | 0.711 | +61.3% | +109% | 0.337 | 19.7 | 0.47 / 0.26 / 0.25 |
| fs4 H3 基线 | 0.742 | 1.237 | +7.9% | +7.9% | 0.105 | 24.9 | 0.26 / 0.07 / 0.08 |
| fs4 H3 λ=1 | 0.783 | 0.903 | +27.8% | +47.7% | 0.208 | 24.6 | 0.34 / 0.17 / 0.17 |
| fs4 **H1** 基线 | 1.156 | 1.047 | -0.4% | +1.3% | 0.077 | 24.0 | 0.24 / 0.06 / 0.07 |
| fs4 **H1** λ=1 | 1.010 | 0.920 | +9.8% | +19.0% | 0.141 | 23.4 | 0.28 / 0.15 / 0.16 |

结论：
- **B1 明显让模型用上了动作。** λ≥0.3 之后，动作置零或打乱带来的误差增加从个位数涨到 25%～110%，动作辨别准确率从 0.11 提高到 0.30～0.34。多步 rollout 在 1.2 m 处首次明显好于 copy-last。
- **没有加剧坍塌。** eff. rank 基本不变，最小单维 std 没有下降。
- **绝对 MSE 变高是正常的。** latent 现在编码了运动信息，相邻帧之间的差异变大，copy-last 的误差也随之上升（fs8：0.058 → 0.122）。所以要看相对 copy-last 的比值。
- **λ 越大，动作依赖越强，但收益在递减。** 后续建议取 λ=1。
- **还要注意的问题：**
  - 目前只有单 seed。
  - g 在 train 和 val 上差距很大：fs8、λ=1 时 val 上的归一化 MSE 是 0.58，train 上是 0.16，说明对训练场景有过拟合。
  - H1 只回到与 copy-last 持平的水平，单靠 B1 还不够。

**⑤-B1 × 4 种动作表示**（fs8，H=3，λ=1，3 个 seed，均值 ± 标准差。sweep 文件：`nav/slurm/stage5_inv_reps_sweep.txt`。基线是 ④ 中同 seed 的 `s4_*_fs8_h3`，已补算动作辨别指标）

| 表示 | 单步 模型/copy-last（基线 → +B1） | 1.2 m 处 模型/copy-last（基线 → +B1） | 动作打乱后误差增加（基线 → +B1） | 动作辨别 top-1（基线 → +B1） | eff. rank（+B1） |
|---|---|---|---|---|---|
| xy | 0.879 → 0.704 ± 0.014 | 1.027 → 0.794 ± 0.009 | +6% → +67% | 10.9% → 27.7% | 21.1 |
| xyt | 0.888 → 0.652 ± 0.016 | 1.031 → **0.754 ± 0.011** | +6% → +87% | 11.0% → 30.6% | 21.4 |
| xysc | 0.873 → **0.614 ± 0.011** | 1.028 → **0.754 ± 0.011** | +8% → **+101%** | 10.8% → **32.4%** | 21.9 |
| disc | 0.891 → 0.879 ± 0.009 | 1.026 → 0.930 ± 0.018 | +4% → +12% | （不可比，见下） | 18.8 |

结论：
- **加了 B1 之后，动作表示之间第一次出现了明显差别。** 不加 B1 时，4 种表示之间的差距都在 ±1% 以内；加了 B1 之后，按单步误差比排序为 **xysc < xyt < xy ≪ disc**，相邻两种之间的差距大约是 2～4 个标准差。
- **heading 有用。** 加入 dθ（xyt、xysc）后，各项指标都明显好于只用 (dx, dy) 的 xy。
- **用 sin/cos 编码角度略好于直接用 dθ。** xysc 的单步误差比更低，动作依赖更强；两者在 1.2 m 处持平。
- **离散动作损失了大部分信息。** disc 几乎吃不到 B1 的好处：单步误差比只从 0.89 降到 0.88，1.2 m 处只降到 0.93。原因是 4 个类别区分不了转弯的幅度，也区分不了横向位移。
- **disc 的动作辨别准确率不可比。** batch 里约 75% 的候选动作都是“前进”，和真实动作完全相同，平局被算作命中，所以基线就已经有 65%。动作置零对 disc 来说也不是一个合法的输入。比较 disc 时，以误差比为准。

**⑤-B1 × 6 种动作表示**（在上一节基础上新增 **dbin** 和 **concat**。sweep 文件：`nav/slurm/stage5_inv_dbin_concat_sweep.txt`；完整数字见 `results/stage5/b1_six_reps_fs8.txt`）

两种新表示的定义：
- **dbin**：带幅度的离散表示。对 dx、dy、dθ 三个分量分别按训练集分位数切成等样本量的区间，三个 one-hot 拼接成 15 维（dx 3 档 + dy 5 档 + dθ 7 档）。不设停止类。区间边界只用训练集拟合，fs8 时 dθ 的边界为 ±1.1° / ±3.8° / ±8.8°。
- **concat**：LeWM 原版的做法，把一个块内 8 帧的逐帧位移直接拼接，共 24 维。

另外，动作辨别指标改为**只与和真实动作不同的候选比较**（tie-aware）。连续表示的数值不受影响；disc 已按新口径重新评估。

| 表示（+B1，λ=1，fs8，3 个 seed） | 单步 模型/copy-last | 1.2 m 处 模型/copy-last | 动作打乱后误差增加 | 动作辨别 top-1 | eff. rank |
|---|---|---|---|---|---|
| **dbin** | **0.578 ± 0.024** | **0.707 ± 0.019** | **+122%** | **36.4%** | 20.6 |
| xysc | 0.614 ± 0.011 | 0.754 ± 0.011 | +101% | 32.4% | 21.9 |
| xyt | 0.652 ± 0.016 | 0.754 ± 0.011 | +87% | 30.6% | 21.4 |
| concat | 0.685 ± 0.007 | 0.794 ± 0.012 | +75% | 28.6% | 21.3 |
| xy | 0.704 ± 0.014 | 0.794 ± 0.009 | +67% | 27.7% | 21.1 |
| disc | 0.879 ± 0.009 | 0.930 ± 0.018 | +13% | （不可比*） | 18.8 |

\* disc 只有 3 个实际类别，与真实动作不同的候选平均只有 2～4 个，所以随机猜的水平远高于 1/16，这一列仍然不可比。

结论：
- **离散化本身不是问题，问题在于分得太粗。** 保留幅度的 dbin 在所有指标上都是最好的，而粗粒度的 disc 是最差的。
- **concat 不如单个块位移 xyt。** 逐帧拼接引入的 24 维带噪输入没有带来额外收益。
- **⚠️ dbin 的优势存在混杂因素。** dbin 的 B1 反推损失用的是分组交叉熵，连续表示用的是 MSE，所以 dbin 的提升可能来自“分类形式的反向动力学目标”，不一定来自“输入是分箱表示”。可能的解释还有：分位数分箱相当于对动作做了非线性的等概率展开，把出现频繁的小转角（中位数约 4.8°）区分得更细。

需要的对照实验：
1. 输入用 xyt，反推目标用 dbin 的交叉熵；
2. 输入用 dbin，反推目标用连续 xyt 的 MSE。

另外，可以试一个连续的 Fourier 特征表示，与 dbin 做比较。

**对后续的启示**：在研究“动作怎么表示”之前，需要先让 latent 编码自运动、让 predictor 真正依赖动作。可以考虑的方向（属于 ⑤）：
- 加一个辅助的 inverse-dynamics 损失：从 (z_t, z_{t+1}) 预测动作，迫使 latent 编码几何和自运动信息。这与 capstone 的“几何感知”主题直接相关。
- 加一个几何监督损失，比如深度。
- 用更大的步长，或者直接预测 k 步以后的帧。
- 换成冻结的预训练编码器（例如 DINOv2）做对照，判断问题出在编码器还是 predictor。

---

### ① 核查代码与数据

**目标**：动手写 adapter 之前，确认两边的接口完全对得上，并且没有缺失的东西。

**任务**

1. **LeWM 接口**（代码在 `Experiment/le-wm`，fork 版本 `8edfeb3`）：
   - 数据入口：`train.py` 调用 `swm.data.load_dataset(name, num_steps, frameskip, keys_to_load, keys_to_cache)`，格式支持 Lance、HDF5 和 folder。
   - 模型：`jepa.py` 中的 `JEPA.encode` / `predict` / `rollout`。
     - encode 时，图像经 ViT-tiny 取 CLS，再经 projector（BatchNorm）得到 192 维的 `emb`。
     - 动作经 `Embedder` 得到 `act_emb`，再通过 AdaLN 注入 predictor。
   - Loss：`train.py:lejepa_forward`，`pred_loss = MSE(pred_emb, tgt_emb)`，`loss = pred_loss + 0.09 · SIGReg(emb)`。
     - SIGReg 在 `module.py:10`，参数是 1024 个随机投影、17 个 knots，并且按时间步分别对 batch 计算。
   - 动作维度：`action_encoder.input_dim = frameskip × action_dim`，在 `train.py` 里自动设置。
   - 归一化：所有非 pixels 列都会自动做 z-score。
2. **NavDP 数据**：字段、坐标系和动作定义已在 VM 上核实，见第 3 节。
3. **在 torch 上要补核的项目**（数据传到 torch 之后再做）：
   - [ ] 68 个场景全部解包后，统计轨迹数、每条轨迹的帧数、RGB 帧数是否等于 parquet 行数
   - [ ] 相邻帧间距的分布（按约 3.2 cm 计算 stride），以及每帧转角的分布
   - [ ] 新建 py3.10 环境，安装 `stable-worldmodel[train]` 和 `stable-pretraining`，确认 `import` 正常，并且版本与 fork 匹配
   - [ ] GPU 分区和 scratch 空间、文件数配额

**已发现、需要处理的问题**
- **train/val 泄漏**：`train.py` 用 `spt.data.random_split` 在滑动窗口层面随机切分，同一条轨迹的相邻窗口会分别落在 train 和 val 里。**必须改成按场景切分**，否则验证误差不可信。打算把 train 和 val 写成两个独立的数据文件。
- **没有时间戳**：数据是按空间采样的路径（约 3.2 cm 一帧），“一步”的定义由 stride 决定，这是实验变量之一，见第 1 节和下文 ②。
- **`action` 列名会混淆**：NavDP 的 `action` 列是位姿，转换时要重命名，避免和 LeWM 的 `action` 列冲突。

**交付物**
- `docs/data_fields.md`：NavDP 原始字段表，列出每个字段的名称、shape、dtype、单位、坐标系，以及转换后映射到 LeWM 的哪一列。
- `docs/model_interface.md`：LeWM 每个张量在各环节的 shape，以及我们改了哪些地方。
- 缺失项清单，目前已知的有：没有时间戳、没有官方 NavDP 权重、127 上不能做闭环评估。

**验收标准**：上面三份文档写完，torch 上的检查项全部打勾。

---

### ② 数据适配

**目标**：把 NavDP 轨迹转换成 LeWM 能直接读的格式，并且证明时间对齐和坐标转换都是对的。

**设计**

- **逐帧存储**（per-frame）：对每条轨迹的第 i 帧，存
  - `pixels[i]`：RGB 先按长边缩放到 224，再补零成方形（与 NavDP 的处理一致），uint8
  - `action[i]`：从第 i 帧到第 i+1 帧的局部位移，在第 i 帧的 base 坐标系下（x 朝前、y 朝左）。轨迹最后一帧填 NaN，LeWM 会把 NaN 置成 0
    - A1 存 `(dx, dy)`
    - A2 存 `(dx, dy, dθ)`，另外再做一个 `(dx, dy, sin dθ, cos dθ)` 版本
  - 可选：`depth[i]`（留给 ⑤ 的几何监督用）、`pose[i]`（世界坐标位姿，用来调试和做 probe）
- **步长交给 `frameskip`**：
  - frameskip=4 时，每隔 4 帧取一张观测，对应的动作是 4 个逐帧位移拼起来的 12 维向量。
  - 对照方案：把 4 帧的位移先合成一个 block 位移再存。这样 3 维的动作就直接对应一次 latent 转移，更接近 NavDP 和 NWM 的写法。两种方式都做，在 ④ 中作为一个小消融。
- **A3 离散动作**：必须在 block 层面量化，逐帧 3.2 cm 的位移太小，量化没有意义。
  - 先求出 block 的位移和转角，再按阈值分类：|dθ| 超过 τ 记为左转或右转；位移小于 ε 记为停止；其余记为前进。
  - 阈值 τ 和 ε 要根据 ① 统计出的转角分布来定，并且随 stride 一起调整。
  - 因此 A3 必须用“预合成 block”方式存储。
- **按场景切分**：68 个场景按 8:1:1 切成 train/val/test（约 54/7/7 个场景），固定 seed，把场景列表写进 `splits.json`。test 集在 ④ 结束前不使用。
- **存储格式**：先用 HDF5（`HDF5Writer`，单文件，避免文件数配额问题）。读取速度不够再换 Lance。

**任务**
1. `nav/convert_navdp.py`：原始数据 → `navdp_{split}_{actrep}.h5`，支持多进程。用 `--max-scenes` 参数可以只转换少量场景用于调试。
2. `nav/navdp_geometry.py`：位姿 → 局部位移的函数，与 InternNav 的 `relative_pose` 和 `xyz_to_xyt` 保持一致。
3. 单元测试 `nav/tests/test_geometry.py`：
   - 直线轨迹 → dθ≈0、dy≈0
   - 原地旋转 90° → dθ≈π/2
   - 把逐帧位移累加回去，应该能重建出原始轨迹（误差 < 1 cm）
4. 可视化脚本 `nav/viz_samples.py`：每张图展示历史 3 帧 + 未来 1 帧的 RGB，再加一张俯视图，画出轨迹和动作箭头。

**交付物**
- Dataset adapter：`nav/convert_navdp.py`、`config/train/data/navdp.yaml`
- 样本可视化：随机抽 20 个样本的图，覆盖直行、转弯和轨迹起点
- 时间与坐标检查报告：
  - 累加重建误差
  - 动作分布直方图（按 A1/A2/A3 分别画）
  - stride=4 和 stride=8 时每一步的平均位移和转角
  - 各 split 的样本数

**验收标准**
- 单元测试全部通过；
- 可视化中，图像变化方向和动作箭头方向一致（左转时画面向右移动）；
- `swm.data.load_dataset("navdp_...")` 读出的 batch 中，`pixels` 的 shape 是 (B, 4, 3, 224, 224)，`action` 的 shape 是 (B, 4, frameskip×A)。

---

### ③ 跑通最小训练

**目标**：保持 LeWM 原有的训练目标（MSE + SIGReg），先在小数据上确认训练流程正确，再扩大到全量数据。

**任务**
1. 新增 `config/train/data/navdp.yaml`，`frameskip` 设为 4，`keys_to_load` 只加载 `pixels` 和 `action`。
2. 修改 `train.py`：支持传入单独的 val 文件，替代 `random_split`。
   - 只改这一处；为了兼容原有行为，没有给出 val 文件时仍然回退到 `random_split`。
3. **Smoke test**：
   - 交互式节点，单 GPU；
   - 数据只用 2 个场景、约 100 条轨迹；
   - 跑 1 个 epoch，检查 loss 能下降、没有 NaN、checkpoint 能保存和加载。
4. **过拟合测试**：用 1 个场景训练到 `pred_loss` 接近 0，证明模型和数据之间的通路是对的。
5. **小规模正式训练**：
   - 设置：A2 + MSE，frameskip=4，在全部 train 场景上训练 10 个 epoch（与论文一致）
   - 用 sbatch 提交到 torch，记录到 WandB
6. 把 torch 上的 sbatch 模板写成 `nav/slurm/train.sbatch`，`$STABLEWM_HOME` 指向 `/scratch/yf2685/lewm-nav`。

**交付物**
- 可运行的命令，写进 README：例如 `sbatch nav/slurm/train.sbatch data=navdp_a2_fs4`
- 配置文件，以及 checkpoint 的存放路径
- 训练曲线：train/val 的 `pred_loss`、`sigreg_loss`，以及 latent 每一维的 std

**验收标准**
- 过拟合测试成功；
- val 上的 `pred_loss` 稳定下降，并且**低于 copy-last baseline**（直接用 ẑ_{t+1} = z_t 作为预测）；
- SIGReg 没有发散；
- 记录单个 epoch 的耗时和显存占用，用来估算 ④ 的算力预算。

---

### ④ 比较动作表示

**目标**：在相同的数据划分、训练预算和随机种子下，比较不同动作表示对 future latent prediction 的影响。

**实验矩阵**

| 变量 | 取值 |
|---|---|
| 动作表示 | A1 (dx, dy)、A2 (dx, dy, dθ)、A2' (dx, dy, sin, cos)、A3 离散 |
| 步长 | stride 4（约 13 cm）、stride 8（约 26 cm） |
| 预测 loss | MSE（主实验）；L1 在 xyt（fs4/fs8 × 3 seed）上补做（已完成） |
| 动作存储 | 逐帧拼接 vs 预合成 block（只在 A2 上做） |
| seed | 每个配置 3 个 |

主实验共 4 × 2 × 3 = 24 次训练。如果 ③ 测出的单次训练时间太长，就先用 1 个 seed 做筛选。

**固定不变的部分**：模型结构、λ=0.09、history_size=3、epoch 数、batch size、学习率，以及 `splits.json`。

**评估**（新增 `nav/eval_latent.py`，在 val 上运行；最终结果在 test 上只跑一次）
- **单步误差**：ẑ_{t+1} 与 z_{t+1} 之间的 MSE、L1、cosine。
  - 除了原始 MSE，再除以目标 latent 的方差得到 normalized MSE，便于在不同模型之间比较。
- **多步 rollout**：用 `JEPA.rollout` 自回归预测 k=1…8 步，画出“误差随步数变化”的曲线。
  - 另外换算成**相同物理距离**再画一张图（横轴是米），这样 stride 4 和 stride 8 才能公平比较。
- **坍塌检查**：
  - latent 每一维的 std
  - 协方差矩阵的 effective rank
  - SIGReg 统计量
  - 来自不同场景的 latent 的线性可分性
- **基线和对照**：
  - copy-last：ẑ_{t+1} = z_t
  - zero action：训练好的模型输入全零动作
  - shuffled action：在 batch 内打乱动作
  - 模型如果真的用上了动作，误差应该明显低于后两者
- **可选 probe**：从 (z_t, z_{t+1}) 线性回归出真实的 (dx, dy, dθ)，衡量 latent 中包含多少几何信息。

**交付物**
- 结果表：每个配置的“均值 ± 标准差”（3 个 seed）
- rollout 曲线（按步数、按米数各一张）
- 坍塌指标表
- 基线对照表
- 一页总结：哪种动作表示最合适，以及理由

---

### ⑤ 扩展（根据 ④ 的结果再选做）

每项扩展都在 ④ 选出的最佳配置上做**独立的消融实验**，只改动一个变量。

| 方向 | 做法 | 前提 |
|---|---|---|
| 分布损失 | 在同一个 batch、同一个 time step 内，分别估计预测 latent 和目标 latent 的 μ、Σ，加上 Gaussian W2（Bures 距离）或 KL 项。比较“加了这一项”与“只用 L_pred”的效果 | ④ 中观察到 rollout 后的 latent 分布出现漂移 |
| MPC / CEM 规划 | 用 LeWM 自带的 `CEMSolver` 和 `JEPA.get_cost`，在 val 轨迹上做离线 image-goal 规划：给定起点图像和目标图像，比较规划出的动作序列与真实动作序列的差距 | 已有可靠的多步预测；闭环评估要换一台能跑 Isaac/Habitat 的机器 |
| 语义监督 | 用冻结的 CLIP/SigLIP 对未来帧做编码，作为目标 s_{t+k}，再加一个投影头 g(ẑ) 去预测它（对应文献综述中的 L_sem） | 有了 baseline 的多步误差曲线，可以用来对比 |
| 几何监督 | 用 depth 做辅助目标（参考 arXiv 2607.16314） | ② 中已经存了 depth |

**交付物**：每个方向一份独立的消融表和分析。

## 3. NavDP 相关调研（重点）

### 3.1 代码分布

NavDP 有两个仓库，作用不同：
- **NavDP 仓库**（InternRobotics/NavDP）：只包含推理代码和 IsaacSim benchmark。
- **训练代码和 dataloader 在 InternNav 里**：
  - `internnav/dataset/navdp_dataset_lerobot.py`
  - `internnav/trainer/navdp_trainer.py`
  - `scripts/train/configs/navdp.py`

### 3.2 数据格式（已在 VM 上打开样本核实）

每条轨迹的目录结构：`<root>/<group>/<scene>/trajectory_k/`

```
data/chunk-000/episode_000000.parquet   # 列：index, observation.camera_intrinsic(3x3),
                                        #     observation.camera_extrinsic(4x4), action(4x4)
data/chunk-000/path.ply                 # 点云：黑色点 = 路径，蓝色 (0,0,0.5) 点 = 障碍物
videos/chunk-000/observation.images.rgb/{i}.jpg     # 480x270
videos/chunk-000/observation.images.depth/{i}.png   # uint16，米 = 值 / 10000
meta/{info.json, episodes.jsonl, tasks.jsonl, episodes_stats.jsonl}   # LeRobot v2.1 格式
```

- **`action` 列不是动作**。它是每帧相机到世界的 4×4 位姿：Z-up 世界坐标系，单位米。
- 相邻帧相距约 **3.6 cm**（训练集全部 58.7 万帧统计：1% 分位 2.5 cm，中位数 3.6 cm，99.9% 分位 4.9 cm；早期单个样本测得的 3.2 cm 不准）。轨迹是**空间上均匀采样的路径，没有时间戳**。`info.json` 里写的 fps=30 和 total_frames 都不可信。
- 内参 K = [[355.8, 0, 240], [0, 351.7, 135], [0, 0, 1]]，水平视场角约 68°（D435i）。
- 外参是 base 到 camera 的变换，同一 episode 内不变；样本中相机高度为 0.77 m。

### 3.3 NavDP 的动作定义（`navdp_dataset_lerobot.py`）

- **世界坐标转局部坐标**（L260-280，`relative_pose`）：
  - 先用相机位姿和外参求出 base 位姿；
  - 再把世界坐标点变换到 base 坐标系；
  - 最后做 `[T[1], -T[0], T[2]]` 的轴变换。
  - 结果是 **x 朝前、y 朝左、单位米**，以当前帧为原点。已在样本上核实。
- **航向**（L304-312，`xyz_to_xyt`）：θ = 每段路径相对初始方向的夹角，每个 waypoint 是 (x, y, θ)。
- **历史帧**：`memory_size=8` 帧 RGB，间隔 `memory_digit=4` 帧（约 13 cm）。
- **未来轨迹**：`predict_size=24` 个 waypoint，间隔 4 帧，总共约 3 m。
- **监督标签**：`(xyt[1:] - xyt[:-1]) * 4.0`，即每步增量乘以 4。推理时用 `cumsum(naction / 4)` 还原成轨迹。
- **目标表示**：
  - point goal：目标点的局部 (x, y, θ)
  - image goal：目标 RGB 与当前 RGB 拼接成 6 通道
  - pixel goal：目标框投影成 mask 后与图像拼接
- **数据增强**：未来轨迹随机旋转 ±60°，再用 spline 重采样。
- **critic 标签**：用 `path.ply` 中的障碍物点计算。

**对 LeWM 的影响**：
- 需要自己选一个 step stride，在 stride 处对齐图像和动作：`o_t`、`o_{t+s}` 与 `a_t` = 从 t 到 t+s 的局部位移 (dx, dy, dθ)。
- LeWM 的 `frameskip` 会把 frameskip 个原始动作拼接成一个 block，再作为一次 latent 转移的条件，所以也可以直接存 per-frame 增量，交给 frameskip 去拼。

### 3.4 数据生成 pipeline（论文 arXiv 2505.08712）

- 规划：场景 mesh → 体素化 → ESDF → A* 规划 → 远离障碍物的推离 → 三次样条平滑。
- 渲染：BlenderProc，随机化相机高度（0.25–1.25 m）、俯仰角（−30° 到 0°）和光照。
- 本项目**不需要重新生成数据**，VM 上已有的数据量足够。

### 3.5 LeWM 这边需要对接的部分

- 代码：[lucas-maes/le-wm](https://github.com/lucas-maes/le-wm)，依赖 `stable-worldmodel`（数据、CEM 规划）和 `stable-pretraining`。
- 训练配置：
  - 模型：ViT-tiny、patch 14、224 输入、latent 维度 192
  - 时序：`history_size=3`、frameskip=5
  - 优化：batch 128、lr 5e-5
  - 规模：约 15M 参数，单卡几个小时
- 数据格式：HDF5，包含 `pixels (N,H,W,C) uint8`、`action (N,A) float32`、`ep_len`、`ep_offset`。
  - 新版 upstream 已经把默认格式改成了 Lance，但仍兼容 HDF5。
- 新数据集的接入方式：用 `HDF5Writer` 写 episode，再新增 `config/train/data/navdp.yaml`。
- 非图像列会自动做 z-score 归一化。

## 4. 路径清单 ⚠️ 待确认

VM 指 `nyuair@10.224.36.127`。

| 用途 | 路径 | 说明 |
|---|---|---|
| **主数据集** | `/home/nyuair/data-001/InternData-N1/v0.1-mini/vln_n1/traj_data_navdp/matterport3d_d435i/` | 官方 InternData-N1 中 NavDP 格式的 MP3D 子集：68 个场景、3,398 条轨迹。约 292 GB，其中 158 GB 是 MemNav 留下的 `lingbot_cache.npz`，可以忽略 |
| 原始压缩包 | `.../v0.1-mini/vln_n1/traj_data/matterport3d_d435i/*.tar.gz` | 107 GB，作为备份 |
| 备选数据 1 | `/home/nyuair/data-001/junyi/habitat-lab-navdp/out/{hm3d,mp3d,gibson}` | Junyi 自己采集的 Habitat 数据，pickle 格式，相邻帧间隔 0.4 m，Y-up 坐标系，规模 3.35 TB。可用于扩大数据量 |
| 备选数据 2 | `/home/nyuair/yuxuan/mp3d_gen/vln_n1/traj_data/` | 之前自己生成的 2-leg/3-leg MP3D 数据，17 GB。外参是单位矩阵，没有 `path.ply` |
| 离散动作参考 | `/home/nyuair/data-001/InternData-N1/vln_ce/traj_data_extracted/` | VLN-CE 数据，自带离散动作，前进步长 0.25 m |
| **LeWM 代码** ✅ | 本地 `Experiment/le-wm`，fork 自 `git@github.com:yf2685-beep/le-wm.git`（`8edfeb3`，已包含 lancedb 的改动） | 在本地修改，push 到 fork，再在 torch 上 pull 下来运行 |
| 计算平台 ✅ | NYU Torch HPC（`yf2685`），数据放在 `/scratch/yf2685/lewm-nav/` | 不在 127 上跑，因为 127 有 GPU guard |
| NavDP dataloader（参考） | `/home/nyuair/yuxuan/prof_lingbot/InternNav/internnav/dataset/navdp_dataset_lerobot.py` | 与 Aiden 那份完全相同 |
| NavDP benchmark（参考） | `/home/nyuair/junyi/code/NavDP` | 最新的 upstream 版本 |
| NWM 动作编码（参考） | `/home/nyuair/yijie/code/nwm`、`/home/nyuair/junyi/cwm_code/datasets.py:147-167` | 局部坐标系下 (x, y, Δyaw) 的写法 |
| **新工作目录（提议）** | `/home/nyuair/yuxuan/lewm-nav/` | 放代码和转换后的数据；大文件放 `data-001`（剩余 2.2 TB） |

## 5. 已知风险

- **GPU**：
  - 只有 1 张 A6000（48 GB），而且其他人的任务已经占了约 22 GB。
  - MEMNAV_SESSION_REPORT 提到有一个 **guard 进程会杀掉工作目录不在 `/home/nyuair/junyi/chatsign/` 下的 GPU 进程**。训练前必须确认这条规则现在是否仍然有效。
- **环境**：`stable-worldmodel` 和 `stable-pretraining` 都还没装；`internnav` 等几个 env 已经损坏。需要新建 env，VM 要能上网才能 pip 安装。
- **闭环评估**：NavDP 的 IsaacSim 闭环评估在 127 上跑不通（见历史报告）。现阶段只做离线 latent 评估，所以不受影响。
- **低维问题**：LeWM 论文在 TwoRoom（低维导航任务）上表现比 baseline 差，论文把原因归于 SIGReg 与低内在维度的数据冲突。这是本项目要重点观察的现象。
