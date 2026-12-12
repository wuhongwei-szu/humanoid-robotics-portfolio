# 关键代码

复核已有结果用[离线检查脚本](../scripts/check_replays.py)。评估脚本仅在实际启动仿真时导入 MjLab 和 PyTorch。`summarize_segment` 接收仿真逐步记录，`summarize_columns` 负责计算实时和离线共用的统计量。使用相同名称的多段指令会按时间段分别计分，提前终止时保留最后一段实际观测到的步数。

- [pipeline](pipeline/)：原GVHMR→GMR→BeyondMimic管线的源码固定、环境及数据检查工具。

- `t800_asset.py`：25关节顺序、动作尺度、执行器与 Native SDK XML 接入。
- `steering_env_cfg.py`：T800 指令任务、官方足底 site/contact 传感与 MjLab 奖励项。
- `eval_t800_steering.py`：五段固定指令、seed42、平滑切换；每步显式刷新并核对actor指令，在首次终止前记录真实接触/速度/姿态与joint/root状态，拒绝将auto-reset后的姿态拼接进视频。GPU物理不承诺跨机器逐字节确定性。
- `steering_quality_task.py`：独立质量调参overlay，复用官方姿态/足底高度/肩部posture公式，不改动力学或失败条件。具体选中配置必须取自run参数，不能把这里的起始值当作最终结果。
- `retarget_g1_to_t800.py`：已有 G1 CSV→T800 关节映射；不是接触约束 IK。
- `eval_t800_tracking.py`：保留失败终止的完整固定起点动作验证，处理包装器 reset 后的参考缓存。
- `render_policy_states.py`：只渲染已记录的策略姿态与地面，不执行或替代策略。

### 批量验证

- [run_steering_panel.py](run_steering_panel.py) 固定命令和初始种子。单独启动每条轨迹，先核对 36991 权重与行走先验。`python code/run_steering_panel.py --panel squares --list` 可在本机离线列出路线。
- [waypoints.py](waypoints.py) 只负责生成世界坐标系的方向指令和记录按顺序进入的目标。默认评估仍沿用原来的五段指令。选择 `--square` 才启用方形路点实验。
- [steering_contact.py](steering_contact.py) 在环境自动复位前记录接触部位。普通回放不开启采样，起步诊断和方形路线使用这组记录解释提前终止。
- [audit_routes.py](../scripts/audit_routes.py) 用每步动作前的姿态复查指令，用执行后的姿态独立给路点计分。[run_panel.ps1](../scripts/run_panel.ps1) 提供配好数据挂载的运行入口。

转向配置依赖 T800 的基础环境、特征与事件实现。配套工作源码和依赖版本见[恢复说明](../docs/reproduce.md)。

训练/回放入口集中在仓库`scripts/`，Linux运行配方在`environment/`，实际选定参数及调用方式见[训练说明](../docs/training.md)。

`render_policy_states.py` 可在安装 MuJoCo、NumPy、ImageIO、Pillow 后独立使用；XML 从官方 Native SDK 获取。示例：

```bash
python code/render_policy_states.py --rollout policy_states.npz \
  --xml /path/to/serial_t800.xml --output replay.mp4 --label "T800 learned policy"
```

回放中的根部四元数顺序为 `wxyz`，关节名称必须与 XML 一致。`--web-preview` 去掉画面中的固定标签。相机距离和高度偏移只影响渲染。[网页镜头及同初态双画面示例](../docs/reproduce.md)使用已有的策略状态。
