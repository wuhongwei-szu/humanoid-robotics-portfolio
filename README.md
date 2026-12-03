# 人形机器人仿真实践

**Humanoid Robotics — Motion Retargeting, Policy Learning & Simulation Demos**

我在 Unitree G1 和 EngineAI T800 上完成了四项仿真实验，涵盖视频动作恢复、机器人重定向、策略训练和回放验收。这份作品集收录了我的适配代码、运行配置和实际回放。[吴鸿威的项目主页](https://github.com/wuhongwei-szu)

**OpenArm 双臂操作。** 我接入 PICO 示范和三路相机，让机器人从桌面抓管、插入指定方孔并松手。在同一组 50 个摆位上，原策略有 9 次在一次夹持内完成闭爪入孔，加入参考动作与图像纠偏后有 33 次。[实跑图、配对结果与我的贡献](projects/placetube/README.md)

## 视频与训练记录

| G1 羽毛球风格动作跟踪 | T800 行走与连续转向 |
| :---: | :---: |
| [![羽毛球动作](media/badminton.gif)](media/badminton.mp4) | [![行走转向](media/steering.gif)](media/steering.mp4) |
| [完整视频](media/badminton.mp4) · [训练曲线](media/badminton_training.png) | [完整视频](media/steering.mp4) · [训练曲线](media/steering_training.png) |

| T800 庆祝动作 | T800 快速出拳 |
| :---: | :---: |
| [![庆祝动作](media/celebration.gif)](media/celebration.mp4) | [![快速出拳动作](media/taunt.gif)](media/taunt.mp4) |
| [完整视频](media/celebration.mp4) · [训练曲线](media/celebration_training.png) | [完整视频](media/taunt.mp4) · [训练曲线](media/taunt_training.png) |

点击预览可打开原回放 MP4。T800 展示视频使用策略运行时记录的状态，并以官方机器人外观和地面重新渲染。文件页的 **View raw / Download** 可下载 MP4。

[训练配置、命令和曲线](docs/training.md) · [实际结果](docs/results.md) · [关键代码](code/README.md) · [实践心得](docs/lessons.md)

## 我的工作

| 项目 | 使用的基础 | 我完成的适配与验证 |
| --- | --- | --- |
| 视频到 G1 全身动作跟踪 | GVHMR、GMR、BeyondMimic | 串联单目动作恢复、重定向和策略训练。核对坐标与关节映射，校正参考动作的落地高度，完成固定起点验收并保存管线代码和末期训练日志。 |
| T800 行走与转向 | SUZ SMP、MjLab、同伴交付的 12 段行走基线和匹配 prior | 适配 25 个关节和指令方向，纠正 prior 的末端特征映射，复用姿态与足部奖励。我在 512 个并行环境中调参，完善回放与实际足底接触指标。 |
| T800 庆祝动作 | EngineAI tracking 和官方 `dance_t800` | 在 1024 个并行环境中完成 20,000 次更新。解决本机运行兼容性，修正回放初始化时序，保留原失败终止检查。 |
| T800 快速出拳 | G1 Moves `M_Move7 / Rapid Punch`、EngineAI tracking | 把 G1 参考动作重定向到 T800，校正肘部方向。沿用官方完整状态观测，调整 anchor 和 action-rate 奖励，在 1024 个并行环境中累计完成 8,000 次更新。 |

我在编码、配置与排障中使用了 AI 辅助。算法、参考动作、模型与资产的出处见 [致谢与许可](THIRD_PARTY.md)。

## 仿真验收

| 项目 | 实际结果 |
| --- | --- |
| G1 羽毛球风格动作 | `model_4493` 从参考第 40 帧起跟踪 236 帧（4.72 秒），未触发终止。验证内容为全身挥拍风格动作跟踪。 |
| T800 五段转向 | `model_36991` 使用修正后的 walk12 特征映射。三次回放均走完 1,000 步（20 秒），未触发终止。主视频已检查全部 1,000 帧，XML 静态关节越界为 0。转向后半段均速为 0.56–0.73 m/s，目标为 0.75 m/s，切换时观察到欠速和脚滑。 |
| T800 固定速度直行 | 同一策略沿 +x 跟踪 0.75 m/s，连续 500 步，全部 500 帧已检查，达到约定的固定直行门槛。实测均速 0.738 m/s，单脚支撑 89.6%，脚高相关 −0.814，左右接触脚滑 0.088／0.103 m/s，抬脚高度 P95 为 8.17／9.23 cm。[完整 10 秒视频](media/steering_fixed075.mp4) |
| T800 反向转弯 | 主视频含三次逆时针转弯。同一策略另完成三次顺时针转弯，连续 1,000 步未触发终止，已检查全部 1,000 帧。补充视频拉远镜头，完整展示双脚。[顺时针 20 秒视频](media/steering_clockwise.mp4) · [顺时针实测指标](evidence/steering_clockwise_metrics.json) |
| T800 庆祝动作 | `model_19999` 在 Isaac Sim 从参考第 0 帧起完成 1,054 帧（21.08 秒）。验收关闭随机扰动，保留原失败终止项。 |
| T800 快速出拳 | `model_7996` 在同样的固定起点验收规则下完成 1,190 帧（23.8 秒），全部帧已检查。全局 anchor 平均／最大位置误差约 0.168／0.435 m，相对身体平均误差约 0.116 m，水平漂移较旧候选减小。 |
| T800 历史行走基线变速试验 | `model_29999` 用于随机速度响应试验，启动段存在短暂 XML 静态关节限位超出，峰值约 0.093 rad。[独立视频](media/speed_response.mp4) · [试验记录](evidence/speed_response_summary.json) |

训练曲线来自 TensorBoard。浅线为原始值，深线为前 100 轮均值，虚线标出续训或配置切换，按各段配置分别平滑。每条曲线展示选定训练链的单个种子，奖励权重以段为单位标注。动作结果以实际回放和专项物理指标为准。[原始曲线 CSV](evidence/) · [绘图脚本](scripts/build_showcase.py)

## 代码与恢复

- T800 资产与动作尺度、转向、确定性评估、参考数据映射和策略状态渲染。 [关键适配代码](code/)
- 从视频到机器人的历史管线，包含源码版本锁、运行环境与数据检查。 [管线代码](code/pipeline/)
- 回放、重画曲线、恢复选定策略和重新训练的步骤。 [恢复与运行说明](docs/reproduce.md)
- 匹配源码、参考动作、模型与原始日志保存在私有 Release。四个核心包已实际从 GitHub 下载、核验 SHA256 并解压。恢复后的 `model_36991` 重跑了 1,000 步转向和 500 步固定直行，直行再次通过。SMP 使用由官方基础镜像重建的运行环境，Native Isaac 回放使用已安装的固定环境。 [本人恢复归档](https://github.com/wuhongwei-szu/humanoid-robotics-reproduction) · [恢复验收](https://github.com/wuhongwei-szu/humanoid-robotics-reproduction/blob/main/RESTORE_VALIDATION.md)

这些实验把数据、prior、关节顺序、reset、观测特征和验收规则放到同一个流程里核对。滑行策略、历史末端映射、脚滑定义和重复 reset 的排查记录见 [实践心得](docs/lessons.md)。

本人文档和辅助工具使用 [MIT 许可](LICENSE)。上游框架、动作、模型和资产沿用各自许可，模拟器、受限人体模型和第三方运行库按固定版本从官方渠道安装。
