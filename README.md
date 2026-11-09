# LeWM Navigation | Capstone 项目代码

这是团队导航 world model 项目中 **Xinyu Fan 的实验代码快照**。项目使用 NavDP / Matterport3D 轨迹训练 LeWorldModel（LeWM），比较动作表示，再用 controller 生成候选动作、以预测特征接近目标图像为目标做初步规划。

> 第一次看不用打开所有文件。建议先看下方主线入口，再按需要查[完整分类索引](docs/FILE_INDEX.md)和[实验与状态](docs/EXPERIMENTS.md)。

## 先看这里

| 想看什么 | 文件 | 用途 |
| --- | --- | --- |
| 数据如何变成训练样本 | [build_mp3d_waypoint.py](nav_lewm/build_mp3d_waypoint.py) | 将图像与位姿转换为连续动作轨迹 |
| 各种动作表示 | [teammate_action_reps.py](nav_lewm/teammate_action_reps.py) | XY、XYT、XYSC、离散和分箱表示 |
| 自己的 B1 模型 | [own_inverse_dynamics.py](nav_lewm/own_inverse_dynamics.py) 和 [train_own_b1_reps.py](nav_lewm/train_own_b1_reps.py) | 定义 inverse dynamics 辅助 head 并训练 |
| 预测效果 | [evaluate_b1_rep.py](nav_lewm/evaluate_b1_rep.py)、[evaluate_b1_eight_steps.py](nav_lewm/evaluate_b1_eight_steps.py) | 多步预测、动作打乱和 copy-last 对照 |
| 动作对预测的影响 | [diagnose_b1_rep.py](nav_lewm/diagnose_b1_rep.py) | 候选动作区分及 latent 诊断 |
| 规划怎样工作 | [planning_scores.py](nav_lewm/planning_scores.py)、[mp3d_more_pilot.py](nav_lewm/mp3d_more_pilot.py) | 候选动作打分及多场景初步测试 |
| 图像决定停止 | [mp3d_online_stop.py](nav_lewm/mp3d_online_stop.py) | 固定目标图像特征阈值的在线初测 |
| 当前结果和局限 | [实验与状态](docs/EXPERIMENTS.md) | 哪些完成、结果说明什么、下一步是什么 |

## 文件为什么这么多？

`nav_lewm/` 是逐步做实验留下的脚本集合：`.py` 是数据、模型或评估代码；`.sbatch` 和 `submit_*.sh` 是 NYU Torch 的排队脚本；`test_*.py` 是检查；`audit_*` 是数据或环境诊断。还有早期版本、单场景试验和恢复任务。**有历史用途不代表现在是推荐入口**。为了保留复现路径并避免破坏脚本引用，暂不移动或删除；详见[完整分类索引](docs/FILE_INDEX.md)。

## 运行前请注意

- 很多脚本仍硬编码 `/scratch/xf810/`、账号、分区和环境路径。其他人运行前需要修改；当前仓库不保证开箱即跑。
- 仓库不包含数据、checkpoint、凭据、实验日志或上游项目。数据使用需遵守各自条款。
- 训练依赖独立的 [LeWorldModel](https://github.com/lucas-maes/le-wm) 及 [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) 等项目。个人脚本是基于现有方法的实验，并不声称发明了 B1 或 LeWM。
- 结果目前是初步研究：模拟器的视觉域、动作和时间对齐仍需验证；真实位置用于部分实验的停止及评估。

## 记录与合作

- [完整实验记录](nav_lewm/OWN_PIPELINE.md)：含较早阶段内容及后续日期更新；遇到冲突以较新的记录和原始结果为准。
- [完整分类索引](docs/FILE_INDEX.md)：按数据、训练、预测、规划、场景、集群脚本、测试和其他归类。
- 同学的代码和模型如果加入仓库，请保留各自实验来源、数据划分和配置，以便公平对比。
