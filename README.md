# T800 与 G1 · 行走、转向和全身动作跟踪

我做了两件事。让 T800 听懂速度和方向指令，走过一组指定的路点。再把视频或动作文件里的姿态重定向给机器人，看它能跟上哪些细节。

**[看 T800 走正方形](https://wuhongwei-szu.github.io/wuhongwei-szu/p/t800/#routes)** · [逐帧看脚底接触](https://wuhongwei-szu.github.io/wuhongwei-szu/p/t800/#replay) · [怎么复跑](docs/reproduce.md) · [其他作品](https://wuhongwei-szu.github.io/wuhongwei-szu/)

## 转三个弯，能回到起点吗？

一条边 3 米，速度给 0.75 米每秒。照着秒表每 4 秒转一次，机器人经常错过第二个弯。我保留了训练好的行走策略，改用仿真中的当前位置，每一步都重新算方向。

10 组起步姿态和速度，各走顺、逆两个方向。按时间转弯完成 **1/20** 条路线，按位置纠偏完成 **15/20** 条。点开[并排视频和轨迹图](https://wuhongwei-szu.github.io/wuhongwei-szu/p/t800/#routes)，切到 3004 号顺时针，还能看到按时间转弯快了 1.74 秒的那一次。

[全部 40 次试验](evidence/route-eval/) · [方向指令](code/waypoints.py) · [慢起步与不同转弯时长的对照](evidence/steering_panel/)

**早点转，还是进了目标圆再转？** 另换 20 组初态，提前转向时两种方向都完成的有 11/20 组，进圆再转为 9/20 组。两边都走完的 24 对路线中，提前转向的最大外偏按配对中位数少了 17.7 厘米。我把两种走法并排放在一起，可以看[正好赶上的一次](https://wuhongwei-szu.github.io/wuhongwei-szu/p/t800/?study=preview&seed=4005&direction=ccw#routes)和[提前转却超时的一次](https://wuhongwei-szu.github.io/wuhongwei-szu/p/t800/?study=preview&seed=4015&direction=ccw#routes)。[全部 80 次与转弯误差](evidence/preview-eval/)

接近 20 秒时限的结果能重复吗？我把三个特意选出的初态和方向各重跑两种走法、每种三次。原来用 19.88 秒走完的那条，重跑时只有 1/3 次按时回到起点。[看这 18 次重跑](evidence/turn-repeats/)

## 四项实验的策略回放

| G1 羽毛球风格动作跟踪 | T800 行走与连续转向 |
| :---: | :---: |
| [![G1 在无球仿真中挥拍和换脚](media/badminton.gif)](https://wuhongwei-szu.github.io/wuhongwei-szu/p/g1/#replay) | [![T800 在仿真中连续转弯](media/steering.gif)](https://wuhongwei-szu.github.io/wuhongwei-szu/p/t800/#replay) |
| [完整视频](media/badminton.mp4) · [训练曲线](media/badminton_training.png) | [完整视频](media/steering.mp4) · [训练曲线](media/steering_training.png) |

| T800 庆祝动作 | T800 快速出拳 |
| :---: | :---: |
| [![T800 交替迈步和抬手](media/celebration.gif)](https://wuhongwei-szu.github.io/wuhongwei-szu/p/celebration/#replay) | [![T800 出拳、转身和踢腿](media/taunt.gif)](https://wuhongwei-szu.github.io/wuhongwei-szu/p/punch/#replay) |
| [完整视频](media/celebration.mp4) · [训练曲线](media/celebration_training.png) | [完整视频](media/taunt.mp4) · [训练曲线](media/taunt_training.png) |

点动图可以跳到关键动作。T800 画面来自策略实际记录的姿态，按官方模型外观重新渲染。

**跑到最后一帧，还差在哪里？** G1 连续跟完了 236 帧，但最后 64 帧里，参考动作的双踝连线转了约 42°，仿真只转了约 0.2°。T800 的两段动作也各有一个值得停下来看的瞬间，一次是抬腿幅度，一次是转身后的水平偏移。[看三条轨迹和参考动作的对照](evidence/tracking/)

## 从原始轨迹复算三个回放

安装 Python 3.11 和 NumPy 即可离线复算三段步态和两组路线，不用下载模型。

```bash
python scripts/check_replays.py --foot-speeds --export playback.json
python scripts/audit_routes.py evidence/route-eval --from-export
python scripts/audit_routes.py evidence/preview-eval --from-export --path-shape
python -m unittest discover -s scripts -p "test_check_replays.py"
```

第一条从三段原始记录重建速度和双脚接触，共 2,500 步、11 段指令。第二条和第三条分别复核 40 次和 80 次正方形路线，比较按时转弯、按位置纠偏以及提前转向。第四条检查方向互换、重复指令、提前终止和数值损坏。

| 同一策略 · model_36991 | 连续控制步 | 单脚支撑 | 全程投影均速 |
| --- | ---: | ---: | ---: |
| [固定直行](media/steering_fixed075.mp4) | 500 | 448/500 | 0.738 m/s |
| [逆时针](media/steering.mp4) | 1,000 | 871/1,000 | 0.619 m/s |
| [顺时针](media/steering_clockwise.mp4) | 1,000 | 883/1,000 | 0.619 m/s |

转向轨迹包含两段直行、三段变向和指令切换。单脚支撑指这一帧恰好只有一只脚接触地面。

## 我的工作

| 项目 | 使用的基础 | 我完成的适配与验证 |
| --- | --- | --- |
| 视频到 G1 全身动作跟踪 | GVHMR、GMR、BeyondMimic | 串联单目动作恢复、重定向和策略训练。核对坐标与关节映射，校正参考动作的落地高度，完成固定起点验收并保存管线代码和末期训练日志。 |
| T800 行走与转向 | SUZ SMP、MjLab、同伴交付的 12 段行走基线和匹配 prior | 适配 25 个关节和指令方向，纠正 prior 的末端特征映射，复用姿态与足部奖励。我在 512 个并行环境中调参，完善回放与实际足底接触指标。 |
| T800 庆祝动作 | EngineAI tracking 和官方 `dance_t800` | 在 1024 个并行环境中完成 20,000 次更新。解决本机运行兼容性，修正回放初始化时序，保留原失败终止检查。 |
| T800 快速出拳 | G1 Moves `M_Move7 / Rapid Punch`、EngineAI tracking | 把 G1 参考动作重定向到 T800，校正肘部方向。沿用官方完整状态观测，调整 anchor 和 action-rate 奖励，在 1024 个并行环境中累计完成 8,000 次更新。 |

[关键适配代码](code/) · [视频动作管线](code/pipeline/) · [原始指标与历史对照](docs/results.md) · [训练参数和曲线](docs/training.md) · [排障记录](docs/lessons.md)

## 相关项目 · OpenArm 双臂操作

我将两套扩散策略、参考动作与视觉伺服接入三相机插管任务。在 50 个全新仿真摆位中，原版 C 完成 38 次同夹插入、松手和留孔。[查看 PlaceTube 的原始画面、配对实验与实现](projects/placetube/README.md)

我在编码、配置与排障中使用了 AI 辅助。算法、动作和模型的出处见[致谢与许可](THIRD_PARTY.md)。本人文档和辅助工具使用 [MIT 许可](LICENSE)。上游框架、动作、模型和资产沿用各自许可，模拟器、受限人体模型和第三方运行库按固定版本从官方渠道安装。
