# 从回放到策略运行

## 先用公开数据

仓库根目录内运行。以下五个检查只需要 Python 3.11 和 NumPy。它们读取已公开的轨迹和表格，不会启动模拟器。

```bash
python -m pip install "numpy>=1.24"
python scripts/check_replays.py --foot-speeds --export playback.json
python scripts/summarize_steering_panel.py evidence/steering_panel --from-csv
python scripts/summarize_starts.py --from-csv evidence/steering_panel/start-pairs.csv
python scripts/audit_routes.py evidence/route-eval --from-export
python scripts/audit_routes.py evidence/preview-eval --from-export --path-shape
```

- [速度和接触](../scripts/check_replays.py)重算 3 条历史轨迹的 2,500 步记录。默认导出保留原字段，`--foot-speeds` 另带左右脚接触时的水平速度。
- [转向和起步](../evidence/steering_panel/)按起点配对，分开报告走完和步态通过。
- [正方形路线](../evidence/route-eval/)核对 40 次结果、进圆次序、抽样位置和配对。只想看画面可以打开[交互回放](https://wuhongwei-szu.github.io/wuhongwei-szu/p/t800/#routes)。
- [提前转向](../evidence/preview-eval/)核对另一批 80 次结果和事先约定的候选条件。追加的边线、弯心误差用公开的 10 Hz 轨迹复算。完整的 50 Hz 原始轨迹可以用同一程序检查，见下表。

要重画训练曲线、运行全部脚本测试或更新预览，再安装展示依赖。

```bash
python -m pip install -r requirements-showcase.txt
python -m unittest discover -s scripts
python scripts/build_showcase.py
python scripts/build_showcase.py --previews-only
```

默认从公开 CSV 重画训练曲线。`--previews-only` 根据[索引](../evidence/artifact_index.json)核对[七段完整 MP4](../media/)，按原时间段重建七张动图和七张 12 帧拼图。只有四张动图用于首页。以上两条绘图命令会更新本地展示文件。`--collect` 供已有原始目录时收集训练日志和视频。

## 用已恢复的模型重新跑

下面的步骤需要相应数据的访问权限。恢复包 `restore-20261004-walk12` 保存了模型、动作先验、归一化文件、源码快照和日志。按恢复仓库的说明取回四个核心包，默认恢复到本仓库旁的 `robotics-restore`。个人归档另外保留早期模型和历史资料。上游模拟器、人体模型和第三方运行库需要单独安装并遵守各自许可。

| 实验 | 训练或验证环境 | 复跑时要匹配的内容 |
| --- | --- | --- |
| G1 羽毛球风格动作 | Linux、BeyondMimic、Isaac Lab。最终验证使用 CPU PhysX | [原管线版本](../code/pipeline/)、模型、参考动作、起始帧 40 和原终止条件 |
| T800 行走与转向 | Docker、SMP、MjLab。调参训练用 512 个并行环境 | 选定的 36991 模型、walk12 末端映射和归一化、25 个关节、动作尺度 |
| T800 庆祝与出拳 | Windows Native Isaac Sim 5.1。训练用 1,024 个并行环境 | EngineAI、Isaac Lab、PyTorch、RSL-RL 版本，参考动作和复位后的缓存刷新 |

行走基线由同伴从服务器提供。此处复现用本机 RTX 5060 Laptop GPU，每次只跑一个仿真环境。动作跟踪使用已有的固定起点回放做[逐帧复算](../evidence/tracking/)。重新跑跟踪策略时，从匹配的 EngineAI 根目录启动，T800 的 USD 资源依赖相对路径。[训练配置](training.md)保留了各任务的调用方式。

### 批量走路与跟踪路径

使用 PowerShell 7，在仓库根目录执行。Docker Desktop 需要能运行 Linux GPU 容器。已有匹配镜像时可以跳过构建并用 `-Image` 指定镜像名。启动器核对权重、先验和归一化文件，只读挂载模型和源码。首次使用会在恢复目录的 `new-evaluation/warp-cache` 编译并缓存仿真内核。

```powershell
docker build -t t800-smp-runtime:restore -f environment/Dockerfile.smp environment
$root = (Resolve-Path ../robotics-restore).Path
./scripts/run_panel.ps1 -RestoreRoot $root -Panel squares -PlanOnly
./scripts/run_panel.ps1 -RestoreRoot $root -Panel squares -OutputDir ../square-rerun
python scripts/audit_routes.py ../square-rerun/results --output-dir ../square-summary
```

`-PlanOnly` 只列出完整参数。实际运行需使用新目录。每个条件独立进程，先将计划写入 `results/plan.json`，之后保存第一次终止前的有效轨迹、首个终止事件和逐步指标。查看 `results/*.log` 可定位单次运行错误。输出汇总也使用新目录。相同初始状态可以配对，GPU 回放可能在后续动作中出现数值差异。

| 参数 | 次数 | 原始轨迹的复核脚本 |
| --- | ---: | --- |
| `turns` | 28 | `python scripts/summarize_steering_panel.py ../turns/results --output-dir ../turns-summary` |
| `start-check`、`starts` | 3、40 | `python scripts/summarize_starts.py ../starts/results --csv ../starts.csv` |
| `square-check`、`squares` | 8、40 | `python scripts/audit_routes.py ../square-rerun/results --output-dir ../square-summary` |
| `preview-check`、`previews` | 8、80 | `python scripts/audit_routes.py ../previews/results --output-dir ../preview-summary --path-shape` |
| `turn-repeats` | 18 | `python scripts/audit_turn_repeats.py ../repeat-turns/results --reference ../previews/results --output-dir ../repeat-summary` |

表中复核命令使用各组的完整计划，`-OutputDir` 取结果路径去掉末尾的 `/results`。短计划需把输入路径换成对应的检查目录。`turn-repeats` 在原始 80 次试验后选择了三条路线，每种方法各加三次独立运行。对比初始状态和两种方法第一次提前转向前的轨迹，结果单列。单条历史复验入口仍为 [run_steering.ps1](../scripts/run_steering.ps1)。

### 用记录的姿态渲染

使用单独的 Python 3.11 环境，准备配套 Native SDK 的 `serial_t800.xml` 及同版本几何文件。假设 XML 与模型文件夹在同一目录树，先把 `$xml` 指向 XML 的实际位置。下例用支持中文的本机字体。

```powershell
python -m pip install numpy pillow imageio imageio-ffmpeg mujoco==3.3.2
$xml = (Resolve-Path ../t800/xml/serial_t800.xml).Path
python code/render_policy_states.py --rollout evidence/steering_policy_states.npz --xml $xml --output turn.mp4 --width 768 --height 576 --fps 50 --camera-distance 2.90 --camera-height-offset -0.17 --web-preview
python scripts/render_route_pair.py --panel ../square-rerun/results --seed 3001 --direction ccw --xml $xml --font "$env:WINDIR/Fonts/msyh.ttc" --output paired.mp4
python scripts/render_route_pair.py --panel ../previews/results --preview --seed 4001 --direction cw --xml $xml --font "$env:WINDIR/Fonts/msyh.ttc" --output preview.mp4
```

`paired.mp4` 对照按时转向与按位置纠偏。`preview.mp4` 对照提前转向与进圆再转，输入需要是 `previews` 计划的原始结果。只取某个时刻时，加 `--step 162` 并将输出扩展名改为 `.png`。

网页步态视频按每秒 50 帧显示原始姿态。两条路线的回放共用视角和时间轴，先结束的一侧只在末帧定格，不拼接重置后的动作。此步骤只重画已记录的结果。在另一个物理引擎执行策略需要单独验证。
