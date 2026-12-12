# 视频到G1策略：原管线代码

从本人旧的`gvhmr-gmr-beyondmimic-reproducible`仓库迁入，原版本为
`c8bf217557f5ef5a33c0ba2de4a582cf6fd9eef9`。这里只保留源码固定、环境检查和
数据/回放检查工具，不搬入全部中间文件；旧Git历史及LFS资料进入私有备份。

实际流程是：视频 → GVHMR人体恢复 → GMR重定向 → CSV/NPZ → BeyondMimic训练
→ 固定起点策略验证。原算法及机器人资产保持上游许可；不是从零实现这些算法。

```powershell
pwsh -File code/pipeline/bootstrap_repos.ps1 -Root ./vendor
python code/pipeline/check_environment.py
```

Linux/WSL使用`bash code/pipeline/bootstrap_repos.sh ./vendor`。源码版本见
[versions.env.example](versions.env.example)。安装和模型下载仍遵循上游README，
受限人体模型不得随仓库分发。

在固定源码及拥有授权的输入上，调用上游自己的入口：

```bash
cd vendor/GVHMR
python tools/demo/demo.py --video="$INPUT_VIDEO" -s --output_root="$DATA_ROOT/gvhmr/demo"
cd ../GMR
python scripts/gvhmr_to_robot.py --gvhmr_pred_file="$GVHMR_RESULT" \
  --robot=unitree_g1 --save_path="$GMR_OUTPUT" --record_video
cd ../BeyondMimic
/isaac-sim/python.sh scripts/csv_to_npz.py --input_file="$GMR_CSV" \
  --input_fps=30 --output_name=motion --headless
/isaac-sim/python.sh scripts/replay_npz.py --motion_file="$MOTION_NPZ" --headless
```

`$INPUT_VIDEO`等变量是自行提供的授权文件绝对路径，不是本人的旧机器路径。
转换脚本默认参数不能代替实际run记录；所选参考复用了原GMR逐帧落地处理。
训练命令、最后500轮实际覆盖及GPU训练/CPU恢复区别见
[训练记录](../../docs/training.md)，验收见[结果](../../docs/results.md)。

## 检查参考动作和回放

在仓库根目录运行，下面的两个文件名换成自己的 NPZ 路径。检查只需要 Python 和 NumPy。

```bash
python code/pipeline/validate_motion_npz.py motion.npz
python code/pipeline/validate_rollout.py rollout.npz --out acceptance.json
python -m unittest discover -s code/pipeline -p "test_*.py"
```

两个命令都输出 JSON，`pass` 为真时返回 0。文件缺少必要数组、时间轴对不上或读到无效数值时，查看 `error` 字段。已有数据且指标越界时，可直接查看具体测量值。

| 输入 | 记录要求 | 默认判定 |
| --- | --- | --- |
| 参考动作 | 至少两帧，`joint_pos[T, J]`、`body_pos_w[T, B, 3]`、`body_quat_w[T, B, 4]` 共用帧数。若附带速度数组和帧率，也会检查。 | 单步关节变化 ≤ 0.5 rad，各刚体单步位移 ≤ 0.2 m。兼容旧参数名 `--max-root-step-m`，实际检查所有刚体。 |
| 策略回放 | `done`、至少一条带名称的 `termination_*`、`anchor_error_z` 和 `anchor_error_ori` 各占一条等长序列。误差分别用米和弧度记录。 | 连续 ≥ 200 帧，全程无终止，高度误差 < 0.30 m，姿态误差 < 30°。 |

回放从首帧算起，遇到 `done` 或任一终止信号就结束连续计数。若有回合计数器、指定起点、首次动作帧或训练随机化开关，程序也会核对这些记录。缺少的可选元数据仍需从实验记录确认。

[已公开的 G1 验收记录](../../evidence/badminton_acceptance.json)来自第 40 帧起的 236 帧回放。这里的阈值只适用于该 G1 管线，T800 有独立的[评估说明](../../docs/results.md)。
