# LeWM Navigation

NYU Shanghai Capstone：使用 NavDP / MP3D 导航轨迹训练 LeWorldModel（LeWM），比较动作表示和 inverse dynamics 辅助损失，并用 world model 给 controller 的候选动作打分，探索图像目标导航。

## 目录

| 文件夹 | 内容 |
| --- | --- |
| [data/](data/) | 导航轨迹转换、动作表示和训练数据构造 |
| [training/](training/) | B1 式 inverse dynamics 辅助 head 与训练入口 |
| [evaluation/](evaluation/) | 多步预测、动作打乱、latent 诊断及目标排序 |
| [planning/](planning/) | 候选动作、world model 打分、模拟器规划和停止初测 |
| [cluster/](cluster/) | 选出的 Torch 批处理脚本及 scratch 环境配置示例 |
| [tests/](tests/) | 已整理的关键模块测试 |
| [docs/](docs/) | 实验状态、结果与局限 |
| [archive/experiment_snapshot/](archive/experiment_snapshot/) | 原始实验脚本、历史版本和完整日志记录 |
| [nav_lewm/](nav_lewm/) | 当前训练入口所需的共享辅助模块 |
| [xf/](xf/) | Xinyu Fan 后续实验代码，包括多步预测、步长切换、RGB-D 停止和新场景复测 |

## 推荐阅读顺序

1. 数据与动作：[data/build_mp3d_waypoint.py](data/build_mp3d_waypoint.py)、[data/teammate_action_reps.py](data/teammate_action_reps.py)。
2. 模型与训练：[training/own_inverse_dynamics.py](training/own_inverse_dynamics.py)、[training/train_own_b1_reps.py](training/train_own_b1_reps.py)。
3. 预测评估：[evaluation/evaluate_b1_rep.py](evaluation/evaluate_b1_rep.py)、[evaluation/diagnose_b1_rep.py](evaluation/diagnose_b1_rep.py)。
4. 规划：[planning/planning_scores.py](planning/planning_scores.py)、[planning/mp3d_more_pilot.py](planning/mp3d_more_pilot.py)。
5. 已完成实验与限制：[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)。

## 运行与复现

主线文件从原始快照复制并按用途整理；`archive/experiment_snapshot/` 中保留整理前所有脚本和实验记录，**不会与主线文件自动同步**。整理代码位置不会改变已经在 Torch 上提交或运行的脚本。

项目依赖独立的 [LeWorldModel](https://github.com/lucas-maes/le-wm)、[stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) 和其他环境。训练及模拟器脚本目前仍有 `/scratch/xf810/`、个人账号、集群分区以及上游模块路径，**尚未完成跨账号开箱运行的验证**。`cluster/` 文件是历史配置示例，运行前请逐项检查路径、依赖和账号；历史脚本在归档中保留原始路径，不保证直接运行。

仓库不包含数据、模型权重、凭据或实验日志；请按各资源的条款单独获取。B1、LeWM 都是已有方法，这里是团队的独立实验。模拟器结果目前属于初步验证，尚不是正式 benchmark。
