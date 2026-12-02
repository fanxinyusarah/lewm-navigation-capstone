# Xinyu Fan 的后续导航实验

[nav_lewm/](nav_lewm/) 收录 11 月 9 日实验快照之后新增或更新的脚本，保留了 Torch 上的文件名和导入结构。

| 实验 | 入口 |
| --- | --- |
| Habitat 相机、动作与坐标对齐 | [mp3d_calibrated_bridge.py](nav_lewm/mp3d_calibrated_bridge.py)、[own_camera_fit.sbatch](nav_lewm/own_camera_fit.sbatch)、[own_color_calibration.sbatch](nav_lewm/own_color_calibration.sbatch) |
| B1 多步 rollout 训练及预测、规划评估 | [train_b1_rollout4.sbatch](nav_lewm/train_b1_rollout4.sbatch)、[multistep_objective.py](nav_lewm/multistep_objective.py)、[summarize_rollout4.py](nav_lewm/summarize_rollout4.py) |
| 真实终点图像诊断及候选动作排序 | [closed_loop_oracles.sbatch](nav_lewm/closed_loop_oracles.sbatch)、[run_navigation_controls.py](nav_lewm/run_navigation_controls.py) |
| 视觉触发步长切换和 RGB-D 停止 | [visual_stride.sbatch](nav_lewm/visual_stride.sbatch)、[geometry_stop.sbatch](nav_lewm/geometry_stop.sbatch)、[local_goal_geometry.py](nav_lewm/local_goal_geometry.py) |
| 固定步长与自适应步长的配对对比 | [stride_stop.sbatch](nav_lewm/stride_stop.sbatch)、[summarize_stride_stop.py](nav_lewm/summarize_stride_stop.py) |
| 两个新增验证场景的配对复测 | [new_scene_stride_stop.sbatch](nav_lewm/new_scene_stride_stop.sbatch)、[eval_new_scene_stride_stop.py](nav_lewm/eval_new_scene_stride_stop.py) |
| DINOv2 与 LeWM 特征融合对照 | [goal_feature_policy.sbatch](nav_lewm/goal_feature_policy.sbatch)、[summarize_goal_feature_policy.py](nav_lewm/summarize_goal_feature_policy.py) |
| 全程短步长的 400 组配对复测 | [always_short_stride_stop.sbatch](nav_lewm/always_short_stride_stop.sbatch)、[collect_always_short_pnp.py](nav_lewm/collect_always_short_pnp.py)、[summarize_always_short_stride_stop.py](nav_lewm/summarize_always_short_stride_stop.py) |

[tests/](tests/) 收录独立数据转换和评估的辅助测试。[scripts/](scripts/) 收录前期报告绘图脚本。

## 复现

脚本按原始实验路径保存。需要本地组合完整模块树时，先把 [旧版 nav_lewm 目录](../archive/experiment_snapshot/nav_lewm/) 复制到临时工作目录，再将此处的 `nav_lewm/` 文件覆盖到该副本。旧版快照里有共享模块和配置。GPU 实验需要 LeWM 训练环境、Habitat、对应 MP3D 场景及导航网格、项目的数据拆分、模型权重和前序运行产物。

批处理脚本保留了原 Torch 提交中的 scratch 路径、作业编号和 Slurm 配置。复现时请映射到本地或集群上的对应路径，并从脚本参数读取需要的前序产物。全程短步长汇总可从完整的 outputs 目录复算，运行 `python xf/nav_lewm/summarize_always_short_stride_stop.py --outputs outputs --output always_short_summary.json`。新场景批处理使用数组下标 0 和 1 对应 Z6MFQCViBuw 和 sKLMLpTHeUy，`EPISODES=4` 用于短测，默认每个场景评估 100 个配对任务。

在有 PyTorch 的环境中，可以从仓库根目录运行多步预测测试。

```sh
python xf/nav_lewm/test_multistep_objective.py
```
