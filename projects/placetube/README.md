# OpenArm 三相机自主插管

我在 AIRSEAI 的 W2M OpenArm 仿真平台上做了 PlaceTube。右手从桌面抓起直径 28 毫米的管，送进 30 毫米宽的指定方孔，再松手把管留下。机器人用机身和双腕的三路 RGB 判断何时合爪、怎样搬运，以及到了孔口还要往哪边调。

| 合爪前，右腕看到管帽和两指 | 下插时，左腕从侧面观察 | 松手后，右腕看到管留在方孔 |
| --- | --- | --- |
| ![管帽位于两指之间](media/grasp.png) | ![右手夹管下插，左腕侧视孔架](media/insert.png) | ![双指张开，白色管帽留在目标方孔](media/released.png) |

三张图来自配对试验 019 的同一次仿真。另有独立复测 071 的[三机位同步视频](https://wuhongwei-szu.github.io/wuhongwei-szu/p/placetube/#replay)和[150 条事件记录与复算方法](https://github.com/wuhongwei-szu/wuhongwei-szu/blob/main/evidence/placetube.md)。

## 我的工作

- **把演示录下来，也能重放。** 我为 PlaceTube 接入 PICO 录制，处理手柄没有新输入时机械臂应保持的目标，并用接触、抬升和松手测试核对仿真。PICO 录制与保持控制通过 [PR #9](https://github.com/zhouhongjun-cuhk/airseai-lab/pull/9) 合入。我的接触验证和资产整理两笔提交由负责人整合进了 [PR #14](https://github.com/zhouhongjun-cuhk/airseai-lab/pull/14/commits)。
- **让机器人根据当前画面调整动作。** 我把机身和双腕图像接入示范采集与 Mimic 环境，训练抓取模型的视觉编码器，并用搬运示范微调第二份扩散模型。控制程序沿一条成功的双臂轨迹起步，根据当前画面校正夹口与管的位置，随后交给搬运模型和近孔视觉控制器。三摄观测已通过 [PR #13](https://github.com/zhouhongjun-cuhk/airseai-lab/pull/13) 合入。
- **把“插进去了”和“放好了”分开测。** 我固定初始摆位做配对实验，逐回合核对管在孔内的深度、两指的实测开度和松手后的孔壁净空。这能分出抓空、到孔未插入，以及已经放进去但末态擦壁的情况。

## 两个模型如何交接

两套 LeRobot Diffusion Policy 都预测 8 步双臂动作。抓取时，程序根据画面校正参考动作，第一套模型的视觉特征用于判断抬升。确认闭爪和离桌后，第二套模型开始准备搬运动作，在参考段结束、需要重新规划时接手。到孔架附近后，左腕主动改变视角，右手依据管尖和管轴偏差小步调姿、下插和释放。

## 仿真结果

| 实验 | 怎么算成功 | 结果 |
| --- | --- | --- |
| 50 个布局，原 V9 对比加入参考动作与图像纠偏的 B | 从离桌到首次合格入孔保持同一次夹持，右爪闭合 | 9/50 → 33/50，增加 24 个布局 |
| 另 50 个布局，B 对比增加合爪图像复核的 C | 同夹插入目标孔超过 25 毫米，双指实开后连续 8 个控制步和末帧都留孔 | 37/50 → 45/50。C 有 19/50 在末帧仍满足严格几何判据 |
| 48 个新布局，检验抓起后误停车的补救 | 同上 | 原 C 在同一轨迹上可完成 31/48，补救实际完成 32/48 |
| 原版 C 独立复测，50 个新布局 | 同夹插过 25 mm，双指实开后连续 8 个控制步及末帧均留孔 | **38/50（76%）**，其中 37 次严格首入，16 次末帧实开且仍满足严格几何 |

正式 B/C 对照中，C 在 6 个布局实际启用了新增的合爪检查，其中 3 个布局只有 C 完成了放置。我另外保存了独立复测中松手留孔与持管到孔的真实末帧，供读者对照同一放管判据。[独立复测汇总与末帧](https://github.com/wuhongwei-szu/wuhongwei-szu/blob/main/evidence/placetube.md)

**项目入口**　[官方 AIRSEAI 平台](https://github.com/AIRSEAI/AIRSEAI-2.0) · [OpenArm 机器人资产](https://github.com/enactic/openarm_isaac_lab) · [负责人仓库](https://github.com/zhouhongjun-cuhk/airseai-lab) · [我的代码与评测归档](https://github.com/wuhongwei-szu/airseai-lab/tree/codex/placetube-rgb-reproduction/projects/placetube_rgb)。团队仓库、PR 和代码归档需项目访问权限。
