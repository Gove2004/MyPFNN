# MyPFNN

PFNN（Phase-Functioned Neural Network，相位函数神经网络）的独立重实现：
PyTorch 离线数据/训练管线 + Unity 6 实时角色控制 Demo。

项目不依赖 Sentis、ONNX 或任何推理插件。导出的 4 组专家权重在加载时烘焙成
N 个 phase bin（默认 50，可在 `DemoBootstrap` 的 Inspector 参数 `phaseBins`
里调整为 1–128），由自定义 ComputeShader 或 Burst 编译的并行 CPU 作业直接消费。
打开播放器就能用键鼠控制角色在 25×25 m 的山间盆地里行走、慢跑、蹲伏、跳跃、
撞开障碍和爬台阶山路，并实时查看相位、步态权重、推理耗时等遥测。默认显示
31 关节调试骨架，按 V 或点右侧按钮可在调试骨架、`XN_Character.fbx` 蒙皮角色
和黑塔（MMD）之间循环切换。

这份文档不仅说明“怎么运行”，还按文件、按方法解释“代码为什么这样写”。如果
你只想跑起来，读第 3、4 节即可；想改代码，建议从第 5、6、7 节顺着数据流读；
想重训练，直接看第 10 节。Python 管线的完整细节另见
[Python/README.md](Python/README.md)。

当前版本（2026-12）的关键状态：单张 25×25 m 封闭盆地、0.12 m 一级的密集台阶
山路、四道不可见空气墙、可调 phase bin 数、平行的 XN / 黑塔两套蒙皮角色视图
（31 关节与 12+ 骨映射）、自动测试共 15 张截图。

## 目录

- [1. 项目定位与设计取舍](#1-项目定位与设计取舍)
- [2. 技术栈与仓库结构](#2-技术栈与仓库结构)
- [3. 快速开始](#3-快速开始)
- [4. 操作说明](#4-操作说明)
- [5. 总体架构](#5-总体架构)
- [6. 运行时逻辑逐帧剖析](#6-运行时逻辑逐帧剖析)
- [7. Unity 代码解读](#7-unity-代码解读)
- [8. 数据资产格式](#8-数据资产格式)
- [9. 地形与场景生成](#9-地形与场景生成)
- [10. Python 离线管线与代码解读](#10-python-离线管线与代码解读)
- [11. 验证与测试](#11-验证与测试)
- [12. 性能与资源](#12-性能与资源)
- [13. 已知限制](#13-已知限制)
- [14. 常见问题](#14-常见问题)
- [15. 后续计划](#15-后续计划)
- [16. 参考与致谢](#16-参考与致谢)

## 1. 项目定位与设计取舍

### 1.1 一句话概括

用当前运动相位 `phase ∈ [0,1)` 对四组专家网络参数做三次插值，得到这一帧的
回归网络；再把用户输入、上一帧关节状态和地形高度映射成 342 维输入，输出
311 维的根运动、未来轨迹、关节位置/速度和相位增量，从而连续地产生走、跑、
蹲、跳等动作，而不是在离散动作片段之间硬切换。

### 1.2 本工程做了什么

1. **离线侧**：把原始 BVH 动作处理成训练库，用 PyTorch 复现原版 PFNN 的
   四专家网络与训练流程，并把结果导出成 Unity 可直接读取的二进制权重。
2. **实时侧**：在 Unity 6 中用固定 60 Hz 的控制器驱动 31 关节骨架，并把同一
   组关节位置重定向到可选的 XN 蒙皮角色与黑塔 MMD 角色；负责输入、轨迹预测、
   步态混合、相位推进、根节点碰撞、跳跃、地形贴合、相机、HUD 和自动测试。

远端的原版 PFNN Unity 2022 Demo 只用于对照算法与数据（不在本仓库内）；
`Python/Orignal/` 是原版 Python 代码与动作数据的只读参考副本，管线和 Unity
都不依赖它。

### 1.3 为什么不直接用 Sentis / ONNX

- 网络只有 4 组固定维度的全连接层，权重布局完全可控；自写 kernel 可以
  精确复现 Python 端的“参数级相位插值 + 归一化 + ELU”，避免模型转换误差。
- 需要同时提供 GPU 与确定性 CPU 两条路径，并用 CPU 结果给 GPU 做自检；
  推理框架通常不暴露这种逐 bin 的底层控制。
- 权重以 `NativeArray` 常驻，CPU Burst 作业和 GPU `ComputeBuffer` 共享同一份
  数据，生命周期和内存占用都清晰。

### 1.4 刻意保持的“原版行为”

- 四专家、三次参数插值、ELU、inverted dropout 0.7、L1 权重正则。
- 初始化使用 `np.random.RandomState(23456)`，抽取顺序与原版一致。
- 训练超参：Adam 1e-4、batch 32、20 macro epoch × 10 chunk。
- 运行时 111 点轨迹、6 路步态、`Damping`、0.5 姿态混合、`TrajectoryCorrection`
  等控制细节与原版 `BioAnimation` 控制器一致。

## 2. 技术栈与仓库结构

### 2.1 版本

| 项目 | 版本/配置 |
| --- | --- |
| Unity | 6000.3.25f1 |
| 渲染管线 | URP 17.3.0 |
| 输入 | Input System 1.20.2（仅新输入系统） |
| UI | UGUI 2.0.0 |
| 测试 | Test Framework 1.4.6 |
| Burst / Collections / Mathematics | 1.8.30 / 2.6.8 / 1.3.3 |
| 色彩空间 | Linear |
| 目标平台 | Windows x64 |
| Python | 3.13.7（`Python/.venv`） |
| 训练依赖 | torch 2.11.0+cu128、numpy 2.4.2、scipy 1.17.1 |

工程用 git 管理，`.gitattributes` 把 `Assets/StreamingAssets/PFNN/*.bin` 交给 Git
LFS。运行时权重现在只有 9.6 MB，LFS 已不是必需，保留规则是为了避免体积再次
膨胀。`Library/`、`Logs/`、
`UserSettings/`、`*.csproj`、`*.sln` 都是 Unity/IDE 生成的中间文件，可以安全
删除后重建。

### 2.2 顶层目录

```
MyPFNN/
├─ Assets/
│  ├─ PFNN/
│  │  ├─ Scripts/                 运行时 C#（程序集 PFNNDemo.Runtime）
│  │  ├─ Editor/                  编辑器工具（程序集 PFNNDemo.Editor）
│  │  ├─ Resources/               世界地形、GPU kernel、Characters/XN 与 Herta 角色资源
│  │  ├─ Materials/               Terrain/Sky
│  │  ├─ Terrain/                 Grass/Rock 贴图与 TerrainLayer
│  │  └─ Scenes/PFNN.unity        生成的 Demo 场景
│  └─ StreamingAssets/PFNN/       运行时权重、参考用例、manifest
├─ Build/                         Windows 播放器 + 验证/自动测试产物
├─ Python/                        离线管线（见 Python/README.md）
│  ├─ MyPFNN/                     代码包
│  ├─ Data/                       动作、patch、训练库（约 25 GB）
│  ├─ Output/                     日志与权重
│  ├─ Orignal/                    原版参考副本（不参与构建）
│  └─ .venv/                      Python 3.13 环境
└─ README.md
```

### 2.3 源码地图

| 文件 | 行数量级 | 角色 |
| --- | --- | --- |
| `Scripts/DemoBootstrap.cs` | 407 | 场景入口、启动装配、固定步循环、R 重置、角色列表切换 |
| `Scripts/PfnnController.cs` | 450 | 运动状态机：轨迹、步态、相位、根节点、姿态 |
| `Scripts/Trajectory.cs` | 103 | 111 点轨迹与左右地形采样 |
| `Scripts/PfnnNetwork.cs` | 263 | 推理门面、后端选择、GPU 自检、参考数据读取 |
| `Scripts/Inference/PfnnModelData.cs` | 327 | mmap 读四组专家权重、Burst 烘焙可调数量的 bin、`NativeArray` 存储、bin 映射 |
| `Scripts/Inference/BurstCpuBackend.cs` | 189 | 三层 Burst `IJobParallelFor` 前向 |
| `Scripts/Inference/ComputeGpuBackend.cs` | 138 | ComputeBuffer 上传与三 kernel dispatch |
| `Scripts/Inference/IPfnnInferenceBackend.cs` | 15 | 前向接口 |
| `Resources/PfnnInference.compute` | 72 | `Layer0/1/2` 三个 kernel |
| `Scripts/App/DemoCommandLine.cs` | 57 | `-pfnn*` 参数解析 |
| `Scripts/App/DemoKeyboardInput.cs` | 49 | 键盘到相机相对 `PfnnInput` |
| `Scripts/App/JumpMotion.cs` | 66 | 竖直跳跃积分 |
| `Scripts/App/BumpSensor.cs` | 52 | 前方障碍探测与短减速 |
| `Scripts/Input/PfnnInput.cs` | 17 | 每步用户意图 |
| `Scripts/SkeletonView.cs` | 161 | 31 关节球 + 骨骼线 |
| `Scripts/AvatarView.cs` | 124 | 蒙皮视图基类：模型实例化、骨骼查找、可见性与材质清理 |
| `Scripts/XnAvatarView.cs` | 275 | XN 蒙皮角色：31 骨映射、姿态重定向、URP 材质 |
| `Scripts/HertaAvatarView.cs` | 221 | 黑塔 MMD 角色：14 骨方向重定向、骨盆/腰椎跟随 |
| `Scripts/TrajectoryRenderer.cs` | 146 | 轨迹线、采样点、目标箭头 |
| `Scripts/FollowCamera.cs` | 81 | 第三人称环绕相机 |
| `Scripts/DemoHud.cs` | 500 | 运行时 UGUI、双语、遥测、蒙皮开关 |
| `Scripts/DemoAutoTest.cs` | 403 | 自动测试与截图 |
| `Editor/DemoBuilder.cs` | 783 | 地形、材质、光照、场景、打包 |
| `Editor/RuntimeValidation.cs` | 177 | 推理与地形校验 |

## 3. 快速开始

### 3.1 方式一：直接运行播放器（不需要 Unity）

要求：64 位 Windows 10/11，支持 DX11/DX12 的显卡。没有可用 GPU 时会自动
使用 CPU 推理，结果一致但速度较慢。

1. 双击 `Build/MyPFNN.exe`。
2. 用 WASD + 鼠标操作角色。
3. 右侧面板可调移动速度和渲染帧率，也可循环切换调试骨架 / XN / 黑塔；F1 隐藏
   HUD，F3 切换语言，F4 切换 GPU/CPU，V 切换角色显示。

`Build/` 约 307 MB，其中 `Assets/StreamingAssets/PFNN` 的运行时权重只有
9.6 MB（9.1 MiB）。默认 50 bin 时权重加载 + 烘焙约 73–80 ms（烘焙本身
45–51 ms），bin 越多烘焙越慢；加上 shader 初始化、GPU 上传和自检，第一次
进入场景通常在 0.5 s 左右。播放器日志在 Unity 默认的
`%USERPROFILE%\AppData\LocalLow\<公司>\<产品>\Player.log`。

可选命令行参数：

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `-pfnnAutotest` | 关闭 | 运行完整自动测试，结束后按结果返回 0/1 |
| `-pfnnRenderHz <30-120>` | 60 | 启动时的渲染目标帧率 |
| `-pfnnSpeed <0.1-10>` | 1 | 启动时的模拟速度倍率 |

示例：

```bat
Build\MyPFNN.exe -pfnnRenderHz 120
Build\MyPFNN.exe -pfnnAutotest
Build\MyPFNN.exe -pfnnSpeed 10
```

### 3.2 方式二：用 Unity 编辑器运行

1. 用 Unity Hub 安装 **6000.3.25f1**（其他版本会触发工程升级，不保证可用）。
2. Hub → Add → 选择本目录 `MyPFNN`，打开工程。
3. 打开场景 `Assets/PFNN/Scenes/PFNN.unity`（已加入 Build Settings）。
4. 点 Play。

首次导入需要编译着色器，通常几分钟。`Assets/StreamingAssets/PFNN/` 下的
`pfnn_runtime.bin`、`pfnn_reference.bin`、`pfnn_manifest.json` 是运行时数据，
不要删除或移动。场景本身只包含地形、天空、雾、光照和空气墙；
角色、骨架、蒙皮模型、相机 rig、HUD 和轨迹都在运行时由 `DemoBootstrap` 创建。

### 3.3 只关心运行 / 只关心训练

- 只运行 Demo：`Assets/`、`Packages/`、`ProjectSettings/`、`Build/` 即可，
  `Python/` 整个目录可以不要。
- 只改 Unity 代码、不训练：`Python/Data` 可以不要，但 `Python/MyPFNN` 和
  `Assets/StreamingAssets/PFNN` 仍需保留（后者是运行时权重）。
- 只训练/导出：`Python/` 的 `MyPFNN`、`Data`、`Output`、`.venv` 必需；
  `Orignal/` 只是参考。

## 4. 操作说明

### 4.1 键鼠

| 输入 | 功能 |
| --- | --- |
| W / A / S / D | 相机相对移动；速度自然过渡，短按为站立/起步 |
| Shift | 慢跑（Jog） |
| Ctrl（左/右） | 蹲伏（Crouch） |
| Space | 跳跃；触发后按抛物线运动，空中不能二段跳 |
| 鼠标右键拖动 | 环绕相机；水平灵敏度 0.22，垂直 0.16 |
| 滚轮 | 缩放；每格 0.6 m，范围 1.0–10 m，默认 5.5 m |
| T | 显示/隐藏轨迹 |
| V | 调试骨架 → XN → 黑塔 → 调试骨架 循环切换（也可点右侧按钮） |
| R | 传送回出生点，并清空跳跃、Bump、步进累加器和相机状态 |
| F1 | 显示/隐藏整个 HUD |
| F3 | 中/英切换 |
| F4 | GPU/CPU 后端切换（仅 GPU 可用时生效） |

相机俯仰限制为 −5°–72°，默认 10°；右键拖动和滚轮只影响视角，不改变角色
朝向。角色朝向由 PFNN 根节点和输入方向决定。

Bump 没有按键：角色朝障碍移动时，从根节点上方 0.55 m 向前做 0.75 m 的
raycast（只检测 `Obstacles` 层），命中后进入约 0.65 s 的 Bump 步态，冷却
约 1.4 s。两个时长都会按速度倍率缩放，避免高倍率下状态闪烁。

### 4.2 右侧设置面板

- **移动速度（0.1–10×）**：对数刻度，默认 1.00×。它缩放的是模拟时间，
  不是单纯放大位移；因此步频、步幅、跳跃节奏、Bump 时长会一起变化。
- **渲染帧率（30–120 Hz）**：只设置 `Application.targetFrameRate`。30 Hz 时
  每帧补跑两个 60 Hz 步，120 Hz 时在步之间插值；轨迹、相位和位移与 60 Hz
  基本一致（只差批处理边界的一两步），改变帧率不会改变网络本身。
- **蒙皮角色**：在调试骨架、`XN_Character.fbx` 和黑塔 MMD 模型之间循环切换；
  三者互斥显示。默认关闭，保持调试骨架的原始观感。某个模型缺失时它的那一档
  会被跳过。蒙皮模式只改变显示，控制器、步态、碰撞和自动测试的运动指标都不
  受影响。

HUD 顶部显示后端、推理耗时、FPS 和当前速度倍率；左侧遥测面板显示相位、
bin、速度、阻尼、贴地高度、离地高度和 6 路步态权重。底部是操作提示。

## 5. 总体架构

### 5.1 分层

```
┌────────────────────────────────────────────────────────────┐
│ 场景生成层（Editor only）                                  │
│ DemoBuilder：地形 / splat / 材质 / 天空 / 光照 / 场景          │
│ RuntimeValidation：推理与地形校验                           │
├────────────────────────────────────────────────────────────┤
│ 运行时编排层                                               │
│ DemoBootstrap：启动装配、固定步 accumulator、速度/帧率、重置 │
│ DemoAutoTest：脚本输入、指标、截图、退出码                  │
├────────────────────────────────────────────────────────────┤
│ 应用服务层                                                 │
│ DemoCommandLine · DemoKeyboardInput · JumpMotion · BumpSensor│
├────────────────────────────────────────────────────────────┤
│ 领域控制层                                                 │
│ PfnnController：轨迹、步态、相位、根节点、姿态               │
│ Trajectory：111 点目标轨迹                                  │
├────────────────────────────────────────────────────────────┤
│ 推理层                                                     │
│ PfnnNetwork（门面）→ BurstCpuBackend / ComputeGpuBackend     │
│ PfnnModelData：权重与归一化参数                             │
├────────────────────────────────────────────────────────────┤
│ 表示层                                                     │
│ SkeletonView · AvatarView（XnAvatarView / HertaAvatarView） │
│ TrajectoryRenderer · FollowCamera · DemoHud                 │
└────────────────────────────────────────────────────────────┘
```

依赖方向是单向的：表示层只读控制器状态，控制器只依赖 `PfnnNetwork` 的
`Infer`，推理层不知道 Unity 场景，编辑器层只被菜单/批处理调用。

### 5.2 程序集边界

- `Assets/PFNN/Scripts/PFNNDemo.Runtime.asmdef`：运行时程序集，只引用
  Burst、Collections、Mathematics、Input System、UGUI。
- `Assets/PFNN/Editor/PFNNDemo.Editor.asmdef`：编辑器程序集，额外引用 URP
  Core/Runtime 和 `PFNNDemo.Runtime`。

这样编辑器代码不会混进玩家包，运行时也不会意外引用 `UnityEditor`。

### 5.3 数据流

```
键盘/鼠标（或自动测试脚本）
        │  DemoKeyboardInput / ScriptedInput -> PfnnInput
        ▼
DemoBootstrap（固定 60 Hz accumulator、速度倍率）
  ├─ DemoCommandLine（-pfnnRenderHz / -pfnnSpeed / -pfnnAutotest）
  ├─ JumpMotion（竖直速度/重力）
  └─ BumpSensor（前方障碍 raycast）
        │
        ▼
PfnnController.Step(input)
  ├─ 目标方向/速度平滑
  ├─ 未来轨迹预测（12 采样点 / 111 点可视化）
  ├─ 6 路 gait 平滑
  ├─ BuildInput（342 维）
  ├─ Network.Infer（311 维）
  ├─ 相位推进（Damping）
  ├─ 根节点前进 + 障碍 Linecast
  ├─ 未来轨迹回写 + 地形贴合 + 碰撞
  └─ 姿态 0.5 混合
        │
        ▼
SkeletonView / XnAvatarView / HertaAvatarView / TrajectoryRenderer / FollowCamera / DemoHud
```

### 5.4 启动时序

`DemoBootstrap` 带 `[DefaultExecutionOrder(-100)]`，保证它的 `Awake` 早于
HUD、相机等组件：

```
Awake
 ├─ 解析 -pfnnRenderHz / -pfnnSpeed，设置 targetFrameRate、关闭 vSync
 ├─ EnsureMaps        确认/创建 Terrain，生成 maps[0]
 ├─ LoadData          读 manifest + 四组专家权重，烘焙 phaseBins 个 bin，AttachGpu
 ├─ BuildActor        new PfnnController → Initialize → SkeletonView → AvatarTypes 列表里的蒙皮视图 → Trajectory
 ├─ BuildCamera       Camera + FollowCamera.Initialize
 ├─ BuildInput        DemoKeyboardInput(camera, controller)
 ├─ BuildHud          DemoHud.Initialize（运行时建 Canvas/EventSystem）
 ├─ _ready = true
 └─ 若带 -pfnnAutotest，挂 DemoAutoTest 并启动协程
```

任何一步抛异常都会被 `Awake` 捕获，写入 `StatusLine = "ERROR: ..."`，HUD 会
显示错误而不是静默黑屏。

### 5.5 帧生命周期

```
Update（每个渲染帧）
 ├─ T / V / R 快捷键
 ├─ 读输入（脚本输入或键盘）
 ├─ 跳跃上升沿 -> JumpMotion.Request
 ├─ accumulator += min(deltaTime, 0.25) * MovementSpeed
 ├─ while accumulator >= 1/60 且未超过 maxSteps:
 │    ├─ stepInput.Jump |= 空中
 │    ├─ JumpMotion.BeginStep
 │    ├─ PfnnController.Step(stepInput)
 │    ├─ JumpMotion.Integrate(1/60)
 │    └─ accumulator -= 1/60
 ├─ alpha = accumulator / (1/60)
 ├─ 根节点/朝向 = Lerp(Previous, Current, alpha) + 跳跃偏移
 ├─ SkeletonView.UpdatePose(alpha, jumpOffset)
 ├─ foreach (AvatarView avatar in _avatars) avatar.UpdatePose(alpha, jumpOffset)
 └─ TrajectoryRenderer.UpdateVisual
```

`LateUpdate` 只属于相机：先平滑跟随目标，再根据俯仰/距离求相机位置，并用地形
高度做下限。HUD 的 `Update` 读取控制器状态刷新文本。

### 5.6 线程与内存模型

- 主线程：输入、控制器、渲染、HUD。
- Burst CPU：`NormalizeJob`、三个 `DenseJob`、`DenormalizeJob` 通过
  `JobHandle` 串联，`Schedule(...).Complete()` 在 `Infer` 内同步完成。
- GPU：三个 kernel 顺序 `Dispatch`，最后一次 `GetData` 同步读回 311 个 float。
- 权重：`PfnnModelData` 用持久 `NativeArray` 持有；GPU 后端额外持有一份
  `ComputeBuffer`。`Dispose` 在 `OnDestroy` 调用，避免编辑器重载泄漏。

## 6. 运行时逻辑逐帧剖析

### 6.1 为什么固定 60 Hz

PFNN 训练数据来自 60 Hz 动作（BVH 原始 120 Hz，在数据库生成时 `anim[::2]`
降到 60 Hz）。相位、根速度、关节速度都以“每帧”为单位，因此推理必须固定
`StepDt = 1/60 s`。渲染帧率只决定每帧执行多少个固定步，以及步之间如何插值。

### 6.2 输入映射

`DemoKeyboardInput.Read` 把 WASD 组合成相机水平基下的方向：

```csharp
Vector3 move = _camera.PlanarForward * z + _camera.PlanarRight * x;
if (move.sqrMagnitude > 1f) move.Normalize();
```

Shift 映射 `Jog`，Ctrl 映射 `Crouch`，Space 映射 `Jump`，Bump 由
`BumpSensor.Evaluate` 自动给出。Bump 命中时输入方向乘以 0.35，让角色在
障碍前明显减速。

`PfnnController.Step` 内部再做一次平滑：

- `TargetDirection` 向输入方向 `Lerp(..., TargetBlending=0.25)`；
- 若 `Turn != 0`，先绕 Y 轴旋转 `Turn * 60°`；
- `TargetVelocity` 同样按 0.25 平滑；
- 6 路 `Styles` 按 `GaitTransition=0.25` 向目标 one-hot 平滑。

目标步态规则：

| 索引 | 步态 | 条件 |
| --- | --- | --- |
| 0 | Stand | 不移动、不蹲、不跳、不 Bump |
| 1 | Walk | 移动且不按 Shift/Ctrl/空格 |
| 2 | Jog | 移动且按 Shift |
| 3 | Crouch | 按 Ctrl（优先于 Walk/Jog） |
| 4 | Jump | 空格或空中 |
| 5 | Bump | BumpSensor 命中 |

### 6.3 控制器 `Step` 的十三个阶段

`PfnnController.Step` 是整个项目最核心的方法，顺序不能随意调整：

1. **快照**：`PreviousRootPosition/Yaw`、`PreviousPositions` 保存上一步状态。
2. **输入展平**：去掉 y，归一化；计算 `moving`。
3. **目标方向/速度**：Turn、`TargetDirection`、`TargetVelocity` 平滑。
4. **步态目标**：按上表写 `_targetStyles`，再平滑到 `Styles`。
5. **轨迹步态**：把 6 路权重写入 `Trajectory.Styles[RootIndex]`。
6. **预测未来轨迹**：`PredictFutureTrajectory` 用当前轨迹、目标速度和步态
   偏置外推 50 个未来点，并做地形贴合与碰撞。
7. **构造输入**：用当前/上一根节点矩阵把轨迹、关节、地形写成 342 维。
8. **前向**：`Network.Infer(_x, Phase, _y)`。
9. **相位/阻尼**：`rest = Pow(1 - Styles[0], 0.25)`，
   `Damping = 1 - (rest*0.9 + 0.1)`，
   `Phase = Repeat(Phase + (1-Damping) * y[3], 1)`。
10. **轨迹左移**：`ShiftPastPoints` 把 0..59 号点整体左移一位。
11. **根节点前进**：`rootDelta = rest * (y[0], 0, y[1]) / 100`，
    下一朝向 = 当前朝向 − `rest * y[2]`；`ClampRootAgainstObstacles` 防穿墙。
12. **未来轨迹回写**：把网络输出的 6 个未来采样点按 `TrajectoryCorrection`
    混合回 111 点轨迹，再做地形贴合和 `CollisionChecks`。
13. **姿态混合**：上一帧局部位置 + 网络输出速度，与网络预测的局部位置做
    0.5 混合，再变换回当前根节点空间；最后提交 `Speed`、`RootPosition`、
    `RootYaw`。

其中第 9 步的 `rest` 是“站立程度”：站立时 `Styles[0] → 1`，`rest → 0`，
根位移和转向被冻结，相位推进也变慢；行走/跑步时 `rest → 1`，网络输出全额
生效。

### 6.4 342 维输入与 311 维输出

运行时 `BuildInput` 的布局与训练侧 `process_data` 完全一致：

| 输入范围 | 维度 | 内容 |
| --- | --- | --- |
| `0..11` | 12 | 12 个轨迹采样点的 x（当前根空间，cm） |
| `12..23` | 12 | 12 个采样点的 z |
| `24..35` | 12 | 12 个采样点方向 x |
| `36..47` | 12 | 12 个采样点方向 z |
| `48..119` | 72 | 6 路步态 × 12 采样点 |
| `120..212` | 93 | 31 关节位置（上一根空间，cm） |
| `213..305` | 93 | 31 关节速度（上一根空间，cm/s） |
| `306..341` | 36 | 右/中/左三排地形高度（相对当前根，cm） |

注意：训练时相位作为第 343 列拼在输入末尾；运行时 `Infer(x, phase, y)` 把
相位单独传入，`x` 仍是 342 维，避免相位被归一化。

输出 311 维：

| 输出范围 | 维度 | 内容 | 运行时用途 |
| --- | --- | --- | --- |
| `0..1` | 2 | 根速度 x/z | 根节点前进 |
| `2` | 1 | 根角速度 | 根节点转向 |
| `3` | 1 | 相位增量 | 推进 `Phase` |
| `4..7` | 4 | 左右脚 heel/toe 接触 | 当前版本不使用 |
| `8..31` | 24 | 未来 6 个采样点的位置/方向（x,z ×4） | 回写轨迹 |
| `32..124` | 93 | 31 关节位置 | 姿态混合 |
| `125..217` | 93 | 31 关节速度 | 姿态混合 |
| `218..310` | 93 | 31 关节旋转 log | 当前版本不使用 |

`8..31` 的 24 维对应 6 个未来采样点（每 10 帧一个），所以轨迹里 60 个过去点
+ 根点 + 50 个未来点，但网络只预测未来 6 个稀疏采样点，其余由插值补齐。

### 6.5 根节点、障碍与地形

- 根节点位移来自网络输出，单位是 cm，除以 `UnitScale = 100` 得到米。
- `ClampRootAgainstObstacles` 从旧根到新根、抬高 0.55 m 做 `Physics.Linecast`，
  只检测 `Obstacles` 层；命中则停在碰撞点前 0.04 m，y 仍取新根的地形高度。
- 根节点写入轨迹后，`Trajectory.Postprocess` 重新采样地形高度，并更新左右
  0.5 m 处的侧向采样点。
- `CollisionChecks` 对未来轨迹逐点做 0.5 m 安全距离的 raycast，命中时把点
  拉回到旧点一侧，避免预测轨迹穿进空气墙。
- `SampleHeight` 用 `TerrainData.GetInterpolatedHeight(u, v)`，与地形渲染的
  双线性插值一致；超出地形范围时返回地形原点高度。

### 6.6 姿态混合

网络输出的是“当前根空间”的关节位置和速度。控制器先把上一帧世界位置变换回
当前根空间，再加上速度：

```csharp
Vector3 localPosition = new Vector3(_y[opos + i*3 + 0],
                                    _y[opos + i*3 + 1],
                                    _y[opos + i*3 + 2]) / UnitScale;
Vector3 localVelocity = new Vector3(_y[ovel + i*3 + 0],
                                    _y[ovel + i*3 + 1],
                                    _y[ovel + i*3 + 2]) / UnitScale;
Vector3 previousLocal = inverseCurrent.MultiplyPoint3x4(Positions[i]) + localVelocity;
Vector3 blendedLocal = Vector3.Lerp(previousLocal, localPosition, 0.5f);
Positions[i] = currentRoot.MultiplyPoint3x4(blendedLocal);
```

`currentRoot` 是**前进前**的根矩阵，所以姿态先留在旧根空间，下一步再一起
被新根带动。0.5 混合相当于一个一阶低通，降低单帧噪声，但会带来轻微延迟，
这是原版控制器的行为。

### 6.7 跳跃

PFNN 本身不预测跳跃高度，只接收 `Jump = true` 来选择空中步态。真正的竖直
运动由 `JumpMotion` 叠加：

- 起跳速度 `4.6 m/s`，重力 `9.81 m/s²`，理论最高 `v²/(2g) ≈ 1.078 m`，
  实测约 `1.04 m`（固定步长离散误差）。
- `BeginStep` 在控制器步之前消耗起跳请求；`Integrate` 在控制器步之后积分。
- 空中时 `stepInput.Jump` 被强制为 true，落地后恢复输入步态。
- 根节点仍贴地，跳跃偏移只加到骨架/蒙皮角色的显示姿态和 actor 变换上，
  这样相位、轨迹和地形采样不会被竖直运动污染。
- `Reset` 清空偏移、速度和着地状态，但保留 `MaxHeight` 供自动测试报告。

### 6.8 轨迹

`Trajectory` 固定 111 个点：

- 索引 `0..59`：过去 60 帧；
- 索引 `60`：当前根；
- 索引 `61..110`：未来 50 帧；
- 每 10 个点是一个网络采样点，共 12 个（0,10,...,110）；
- 每个点还带 `LeftSamples` / `RightSamples`，在垂直于前进方向的 ±0.5 m 处
  采样地形高度，供网络判断脚下地形。

`PredictFutureTrajectory` 的外推不是简单直线：

```csharp
float p = (i - RootIndex) / (float)RootIndex;
float scalePos = 1f - Mathf.Pow(1f - p, 0.75f);
float scaleDir = 1f - Mathf.Pow(1f - p, 1.25f);
_blend[i] = _blend[i-1] + Vector3.Lerp(segment,
    velBoost * rescale * TargetVelocity, scalePos);
```

`velBoost` 来自 6 路步态加权（`StyleBias` 让 Jog 的预测量更大），`scalePos`
让越远的点越偏向目标速度，`scaleDir` 让方向逐渐转向 `TargetDirection`。
之后按密度点做地形贴合，再线性插值回每帧点。

### 6.9 渲染插值

固定步之后，`accumulator` 里剩下的时间比例就是 `alpha`：

```csharp
float alpha = Mathf.Clamp01(_accumulator / stepDt);
Vector3 root = _controller.GetInterpolatedRoot(alpha) + Vector3.up * _jump.Offset;
_actor.transform.rotation = Quaternion.Euler(
    0f, _controller.GetInterpolatedYaw(alpha) * Mathf.Rad2Deg, 0f);
_skeleton.UpdatePose(alpha, _jump.Offset);
foreach (AvatarView avatar in _avatars) avatar.UpdatePose(alpha, _jump.Offset);
```

`GetInterpolatedYaw` 用 `Mathf.LerpAngle`，避免 359°→1° 时反向旋转。30 Hz 时
一帧通常跑 2 步，`alpha` 很小；120 Hz 时多数帧跑 0 步，`alpha` 在 0..1 之间
平滑移动。

### 6.10 重置

`DemoBootstrap.ResetActor()`：

1. `PfnnController.Reset` 重新 `Initialize`：根位置、朝向、相位、速度、关节、
   轨迹全部回到出生点；
2. `JumpMotion.Reset`、`DemoKeyboardInput.Reset`（清 Bump 计时）、
   `_previousJump = false`、`_accumulator = 0`；
3. actor 位置、相机 rig、轨迹可视化重新初始化。

自动测试会验证重置后的水平距离 `< 0.75 m`，当前实测 `0.00 m`。

## 7. Unity 代码解读

### 7.1 `DemoBootstrap.cs`：启动装配与主循环

**字段与属性**。`[SerializeField]` 的 `viewCamera`、`sceneTerrain`、`maps`、
`trajectoryCorrection` 和 `phaseBins` 由 `DemoBuilder` 在生成场景时写入（`phaseBins`
也可在 Inspector 里直接改，范围 1–128，默认 50）；`UseScriptedInput` /
`ScriptedInput` 是给自动测试用的公开入口；只读属性把控制器、相机、骨架、
蒙皮视图列表、网络、地图、出生点、状态行暴露给 HUD 和测试。

**`Awake`**。先解析命令行并设置帧率，然后按“地图 → 数据 → 角色 → 相机 →
输入 → HUD”的顺序装配。异常被捕获后写入 `StatusLine`，这样即使权重缺失，
HUD 也能显示原因。

**`EnsureMaps`**。正常场景里 `maps[0].terrain` 已序列化；如果场景被手动改坏，
会依次尝试 `sceneTerrain`、`GameObject.Find("Terrain")`、
`Resources.Load<TerrainData>("WorldTerrain")`，最后在 `(-12.5,0,-12.5)` 创建
地形。这个回退让“只放一个空场景 + PFNN 脚本”也能跑起来。

**`LoadData`**。要求 `StreamingAssets/PFNN` 下 manifest 和 runtime bin 都存在；
先 `PfnnManifestLoader.Load` 校验格式/维度/关节块，再 `PfnnNetwork.Load` 读四组
专家权重并烘焙 `phaseBins` 个 bin（`phaseBins <= 0` 时退回 manifest 里的值，
并钳到 1–128），最后 `Resources.Load<ComputeShader>("PfnnInference")` 并
`AttachGpu`。GPU 失败不会中断启动，只是保持 CPU。

**`BuildActor`**。创建 `PfnnController`，把序列化的 `trajectoryCorrection`
（0.75）写进去，`Initialize(terrain, network, joints, spawn, yaw)`；然后创建
`PFNN Actor` 空物体、`SkeletonView`、`TrajectoryRenderer`。蒙皮角色由
`static readonly Type[] AvatarTypes = { typeof(XnAvatarView), typeof(HertaAvatarView) }`
统一驱动：遍历列表、为每个类型建 `GameObject` 并按该视图的 `ResourcePath`
加载 prefab，`view.Build(...)` 成功才加入 `_avatars`；模型缺失只记一条
`optional avatar not found in Resources` 警告，不影响骨架 Demo。两个角色是对等
实现，新增角色只需继承 `AvatarView` 并加进这个列表。这些对象都不是场景
prefab，避免场景文件膨胀。

**`Update`** 是运行时逻辑的主干（见 5.5 节）。两个细节：

```csharp
if (CurrentInput.Jump && !_previousJump) _jump.Request();
_previousJump = CurrentInput.Jump;
```

只在按键上升沿请求起跳，避免按住空格连续起跳。

```csharp
int maxSteps = Mathf.Clamp(
    Mathf.CeilToInt(0.25f * MovementSpeed / stepDt), 6, 64);
```

每帧最多补 64 步，防止卡顿或 10× 速度下 accumulator 爆炸；`dt` 也限制在
0.25 s，避免编辑器暂停后恢复时一次补几万步。

**`SetRenderHz` / `SetMovementSpeed` / `ToggleBackend` / `SetAvatarMode` /
`ToggleSkinnedAvatar` / `SetLanguage`** 都是 HUD 的回调。渲染帧率只改
`Application.targetFrameRate`；速度只改 accumulator 的乘数；后端切换只在
`GpuAvailable` 时生效；`SetAvatarMode(mode)` 里 0 是骨架、1..N 是
`Avatars[mode - 1]`，会拒绝不可用的视图并把骨架与所有蒙皮视图设为互斥；
`ToggleSkinnedAvatar`（V 键与按钮）按 `Skeleton → XN → 黑塔 → Skeleton`
循环并跳过不可用项。

**`OnDestroy`** 调用 `_network?.Dispose()`，释放 `NativeArray` 和
`ComputeBuffer`，编辑器停止播放时不会留下泄漏警告。

### 7.2 `PfnnController.cs`：运动状态机

**常量**。`JointCount = 31`、`StyleCount = 6`、`UnitScale = 100`、
`SimulationHz = 60`、`StepDt = 1/60`；`StyleBias = {1,1,2.5,1,1,1}` 让 Jog 的
轨迹外推更强。

**`Initialize`**。把出生点 y 贴到地形，根位置/朝向、`Previous*`、`Phase=0`、
`Speed=0`、`Damping=0`；用 manifest 的 `rest_pose_flat` 把 31 个关节放到出生
点周围；`TargetDirection = Forward(spawnYaw)`；`Styles[0]=1` 表示站立；
最后创建 `Trajectory` 并 `Initialize`，把所有点设到出生点、所有步态设为站立。

**`Step`**。见 6.3 节的十三阶段。值得单独说明的几点：

- `Trajectory.Matrix(RootIndex)` 和 `Matrix(RootIndex-1)` 分别给出当前/上一根
  的 TRS 矩阵，`inverseCurrent` / `inversePrevious` 用于把世界坐标变换到根
  空间。轨迹用当前根，关节用上一根，这是为了与训练数据的时间对齐。
- `Network.Infer` 是唯一的推理调用点，控制器不关心 CPU/GPU。
- `rest` 同时影响相位推进、根位移、根转向和未来轨迹回写；站立时这些量趋近
  0，角色不会“原地滑步”。
- `Speed` 用 `(nextRootPosition - currentRootPosition).magnitude / StepDt`
  计算，HUD 显示时会再乘速度倍率。

**`BuildInput`**。这是训练/运行时契约的核心：

```csharp
for (int s = 0; s < Trajectory.SampleCount; s++)
{
    int idx = s * Density;
    Vector3 p = inverseCurrent.MultiplyPoint3x4(Trajectory.Positions[idx]);
    Vector3 d = inverseCurrent.MultiplyVector(Trajectory.Directions[idx]);
    _x[12 * 0 + s] = p.x * UnitScale;
    _x[12 * 1 + s] = p.z * UnitScale;
    _x[12 * 2 + s] = d.x;
    _x[12 * 3 + s] = d.z;
}
```

`SampleCount = 12`、`Density = 10`，所以 `idx = 0,10,...,110`。位置乘 100
变成 cm，方向保持无量纲。关节位置/速度用 `inversePrevious`，地形高度用
`Trajectory.RightSamples/Positions/LeftSamples` 的 y 减去当前根 y，再乘 100。

**`PredictFutureTrajectory` / `ApplyPredictedFutureTrajectory` /
`PostprocessFutureTrajectory`** 三件套：

- 预测：从根点开始，按目标速度和方向外推，按 10 点密度贴合地形；
- 回写：把网络输出的 6 个未来采样点（`8,14,20,26` 起始的四组通道）插值到
  每个未来点，按 `TrajectoryCorrection` 混合；
- 后处理：再次贴合地形、插值侧向采样、做碰撞检查。

**`ClampRootAgainstObstacles` / `CollisionChecks`** 都用 `Obstacles` 层，
所以地形本身不会被当成墙；空气墙在这一层，因此根节点和预测轨迹都会被它们
挡住。

### 7.3 `Trajectory.cs`：111 点轨迹

- `PointCount = 111`、`RootIndex = 60`、`Density = 10`、`SampleCount = 12`、
  `Width = 0.5`。
- 平行数组 `Positions`、`Directions`、`LeftSamples`、`RightSamples` 和
  `Styles[111, 6]`，避免每步分配。
- `Postprocess(index, height)`：设置 y、归一化方向、计算右向量
  `Quaternion.Euler(0,90,0) * dir`，再在 ±0.5 m 处采样左右高度。
- `Matrix(index)`：`Matrix4x4.TRS(pos, LookRotation(dir), one)`。
- `Initialize` 把所有点放在出生点，`PostprocessAll` 贴合地形；控制器随后把
  `Styles[*,0]` 设为 1（站立）。

### 7.4 `PfnnNetwork.cs` 与 `PfnnModelData.cs`

`PfnnNetwork` 是门面：

- `Load(path, bins = 0)`：`PfnnModelData.Load` + `BurstCpuBackend`，记录
  `LoadMilliseconds`，打印 bin 数、专家切片数、文件大小和烘焙耗时。`bins = 0`
  表示用文件头里的值；`LoadedBins` 暴露实际烘焙数量，`BinForPhase` 是实例方法。
- `AttachGpu(shader)`：检查 `SystemInfo.supportsComputeShaders`，创建
  `ComputeGpuBackend`，然后 `SelfTestGpu`。
- `SelfTestGpu`：用 `x[i] = XMean[i] + 0.25*XStd[i]*sin(i*0.37)`、`phase=0.37`
  同时跑 CPU/GPU，记录最大绝对差 `GpuSelfTestError`。
- `Infer`：优先 GPU，任何异常都会 `ReleaseGpu()` 并回退 CPU；记录
  `LastInferenceMilliseconds`。
- `PfnnManifestLoader`：校验 `format == 3`、31 关节、名称/父级/静止姿态长度、
  bins 在 1–128、4/342/512/311 维度。
- `PfnnReference.Load`：读 `pfnn_reference.bin`，magic `0x50524D31`、版本 1、
  每条包含 phase + 342 输入 + 311 期望输出。

`PfnnModelData`：

- `Load(path, bins = 0)` 用 `MemoryMappedFile` 只读打开，先读 7 个 int 头，校验
  magic `0x50464E4E`、版本 3、`1 <= bins <= 128`（`bins = 0` 时取头里的值）、
  342/512/311/4。`Bins` 是实例属性而不是编译期常量。
- 归一化参数各读成 `NativeArray`；四组专家权重按 slice-major 顺序读进
  `S0/B0/S1/B1/S2/B2`，每次只分配一个临时 `float[]`（最大 512×512），
  托管峰值内存约 1 MB。
- `BakeBins` 用 Burst `IJobParallelFor` 把四组切片按相位烘焙成 `bins` 个 bin
  的 `W0/B0/W1/B1/W2/B2`，然后释放切片。cubic 在 float64 下求值、只做一次
  float32 取整，因此结果与预计算导出的权重逐位相同。
- `Validate` 检查 `XStd/YStd > 1e-12` 且均值不是 NaN；损坏文件直接抛异常。
- `BinForPhase`：`phase -= Floor(phase)`，`bin = (int)(phase * Bins)`，NaN 返回 0，
  越界钳到 `0..Bins-1`。GPU 与 CPU 后端都通过 `PfnnModelData` 实例调用它。

### 7.5 `BurstCpuBackend.cs`：确定性 CPU 前向

- 构造函数分配 6 个持久 `NativeArray`：输入、归一化输入、H0、H1、H2、Y。
- `Infer`：
  1. `BinForPhase` 选 bin；
  2. `NormalizeJob`（342 个索引，batch 32）做 `(x-mean)/std`；
  3. `DenseJob` 算 `512×342` + bias + ELU；
  4. 第二个 `DenseJob` 算 `512×512` + bias + ELU；
  5. 第三个 `DenseJob` 算 `311×512` + bias，线性；
  6. `DenormalizeJob` 做 `y*std+mean`；
  7. `handle.Complete()` 后 `CopyTo` 到托管数组。
- `WeightBase = bin * rows * cols`，`BiasBase = bin * rows`，所以同一个
  `DenseJob` 可以服务三层不同维度。
- ELU 实现为 `sum > 0 ? sum : exp(sum) - 1`；CPU 端没有额外 `min`，因为
  `sum <= 0` 时 `exp` 不会溢出。

它是 GPU 自检的基准，也是无 GPU 环境的回退路径。

### 7.6 `ComputeGpuBackend.cs` 与 `PfnnInference.compute`

- 构造函数 `FindKernel("Layer0/1/2")`，把所有权重、归一化参数、中间缓冲
  绑定到三个 kernel；权重只上传一次。
- `Infer`：`_x.SetData(x)`、`SetInt("_Bin", _data.BinForPhase(phase))`，然后依次 dispatch：
  - `Layer0`：`ceil(512/64)=8` 组；
  - `Layer1`：8 组；
  - `Layer2`：`ceil(311/64)=5` 组；
  - `_y.GetData(y, 0, 0, 311)` 同步读回。
- `Layer0` 每个线程重新归一化输入（512 个线程各算 342 次），省一个 kernel，
  但多了重复计算；当前规模下可接受。
- `Layer2` 直接 `sum * YStd[j] + YMean[j]`，所以输出已经是反归一化值。
- 任何 dispatch/读回异常都会冒泡到 `PfnnNetwork.Infer`，由门面释放 GPU 并
  回退 CPU。

### 7.7 应用服务

**`DemoCommandLine`**：`HasFlag`、`Int`、`Float`、`String` 四个静态方法，
大小写不敏感，`Float` 用 `InvariantCulture`，避免逗号小数点问题。

**`DemoKeyboardInput`**：每帧读取 `Keyboard.current`，把 WASD 映射到相机
`PlanarForward/PlanarRight`；`Read` 还调用 `BumpSensor.Evaluate`，命中时把
移动向量乘 0.35。`Reset` 只清 Bump 计时。

**`JumpMotion`**：`Request` 只在着地时接受；`BeginStep` 消耗请求并给初速度；
`Integrate` 做半隐式欧拉，落地时清零；`MaxHeight` 记录本次会话最高点，
`Reset` 不重置它（自动测试需要）。

**`BumpSensor`**：`Range=0.75`、`ProbeHeight=0.55`、`Duration=0.65`、
`Cooldown=1.4`。命中后 `_until = now + Duration/speed`，
`_cooldownUntil = now + Cooldown/speed`，所以高倍率下 Bump 不会持续太久。

### 7.8 表示层

**`AvatarView`**：两套蒙皮视图共享的抽象基类，负责与具体骨架无关的部分：
按子类的 `ResourcePath` 实例化模型、移除 `Animator`/`Animation`、建立
名字→骨骼字典、`Visible` 开关、`Build(controller, parent, prefab)` 装配流程，
以及销毁时清理自建材质。子类只需声明元数据（`Id`、双语名、`ResourcePath`、
`MinBoneCount`、自动测试截图参数）并实现 `OnModelReady`、`PrepareMaterials`、
`ApplyPose` 三个钩子。`UpdatePose(alpha, lift)` 在基类里统一判断可用性和
可见性后调用 `ApplyPose`。XN 和黑塔是平级的两个子类，`DemoBootstrap` 只通过
基类接口工作。

**`XnAvatarView`**：可选的 XN 蒙皮显示。模型来自
`Resources/Characters/XN/XN_Character.fbx`（约 3.0 MB），是 Blender 导出的 Generic 骨骼，
没有动画片段；31 根骨骼的名称、父子关系和骨长与 PFNN manifest 基本一致，
另有 30 个 `SkinnedMeshRenderer`、25 个材质和 2 张外部 base-colour 贴图
（裙子和上衣）。因此不需要运行时 humanoid retargeting，按名字直接映射即可。
`Id = "XN"`、`MinBoneCount = 31`。

`OnModelReady` 按
`controller.JointNames` 建立骨骼数组；同时记录每根骨骼相对 avatar 根节点的
绑定旋转，以及“指向语义子骨”的绑定方向。`PreferredChild` 表避免了
Hips→腿、Spine1→肩、手→指根等歧义：例如 Hips 选 LowerBack 而不是左腿，
Spine1 选 Neck 而不是 LeftShoulder。

`ApplyPose` 读取与骨架完全相同的插值关节位置，加跳跃偏移后逐根
设置世界位置。根骨骼用网络朝向乘绑定旋转；其余骨骼用
`Quaternion.FromToRotation(bindDirection, targetDirection)` 把绑定方向对准
目标子骨，再左乘根朝向和绑定旋转。没有子骨的叶子骨骼保留绑定局部旋转。
这样只靠位置就能恢复肢体朝向，代价是沿骨骼轴的 twist 不可观测，快速摆臂时
可能出现轻微袖口滚动；对当前演示动作足够稳定。

材质不直接使用 FBX 导入结果，而是在运行时按 25 个材质的颜色/金属度/光滑度
重新创建 `Universal Render Pipeline/Lit`，并设置 `_Cull=0` 以保留 Blender
中的双面布料和发片。头发和虹膜在 glTF 里没有 baseColorFactor，代码按参考
配色转换成线性值（头发 `#BC9069`、虹膜 `#8A6A4E`）；裙子和上衣加载
`Resources/Characters/XN/Textures/` 下的贴图；眼睛高光保留自发光。骨架和蒙皮通过
`SkeletonView.Visible` / `AvatarView.Visible` 互斥切换，V 键和右侧
“蒙皮角色”按钮都调用 `DemoBootstrap.ToggleSkinnedAvatar`，HUD 直接用
`CurrentAvatar.LocalizedName()` 显示当前名称。

蒙皮只是显示层，不参与物理、轨迹或步态；没有足部 IK、手指独立动画和布料
模拟。若换成其他体型或非 T-pose 绑定，需要重新做绑定方向/比例适配。

**`HertaAvatarView`**：与 XN 对等的第二套可选蒙皮显示，模型来自
`Resources/Characters/Herta/Herta.fbx`（约 4.8 MB，PMX 转换的 MMD 模型，
共 563 根骨骼、7 张外部贴图）。它的骨架与 PFNN 完全不同名、不同层级、不同
骨长，无法按名字批量映射，因此只驱动 14 根真正带蒙皮权重的骨：
足 D / ひざ D / 足首 D / 足先 EX 四条腿链，上半身 / 上半身 1 / 上半身 2 /
首 / 頭 的脊柱链，以及腕 / ひじ / 手首 的两条手臂链。

映射表 `Mapping` 每行是 `{MMD 骨, 模型内的瞄准骨, PFNN 关节, PFNN 子关节}`。
左右腿是有意交叉的（PFNN `RightUpLeg` 驱动 MMD `左足D`）：PFNN 的骨架把
解剖右侧放在 -X（XN 模型就是按这个布局做的），而 MMD 惯例是左侧在 -X，不交叉
的话两条腿会镜像。改动这一列之前先确认这一点，否则腿会反。

`OnModelReady` 记录每根骨相对模型原点的绑定旋转，以及“指向瞄准骨”的绑定方向；同时
记下 `下半身` 与 `上半身` 两根骨的引用。`ApplyPose` 用与骨架、XN 完全相同的
插值关节位置驱动：

- 物体原点跟随 `RootPosition` 和 yaw，跳跃偏移整体加上；
- `下半身`、`上半身` 的世界位置直接取自 PFNN `Hips`、`LowerBack` 关节，这样
  蹲伏和落地会真正降低身体，而不只是把腿弯在空中；
- 其余 14 根骨把目标方向先转进模型空间（`inverseRoot × direction`），用
  `FromToRotation(bindDirection, local)` 求出相对绑定姿态的增量，再左乘根朝向
  与绑定旋转；位置由骨长自然传播。必须在模型空间对齐：`FromToRotation` 只返回
  最短弧，绕骨骼轴的 twist 不在解里，而脊柱骨近乎竖直、yaw 恰好就是这个 twist。
  在世界空间直接对齐的话，上半身会一直朝着绑定方向，而没被驱动的下半身靠父级
  继承拿到了 yaw，看上去就是“只有下半身转身”。

保留 MMD 骨长的代价是脚的位置由“髋位置 + MMD 腿长”决定，与 PFNN 的脚位
必然有偏差。启动日志打印的实测值是 `pelvis 1.08 m, toe 0.05 m`，即腿长
1.03 m，而对齐到 PFNN 的 0.98 m 髋高后脚底约低 4.5 cm —— 想要贴地就按
`0.98/1.08 ≈ 0.91` 给模型做一次统一缩放。MMD 的 IK 骨在转换后的 FBX 里
不存在，所以腿只能驱动 D 链。

材质只在运行时修正 FBX 导入丢失的两件事：`髪`、`眉睫`、`目光` 三张卡片的
alpha clip（否则发丝和睫毛是实心方块），以及关闭 `receiveShadows`（宽檐帽
否则会把整张脸压黑）。骨架、XN、黑塔三者通过各自的 `Visible` 互斥切换。

**`SkeletonView`**：为 31 个关节各建一个球，索引 0 没有骨骼线，其余每个关节
一条 `LineRenderer` 连到父关节。颜色按部位：脊柱金、左腿蓝、右腿青、左臂绿、
右臂橙、头部白。`UpdatePose(alpha, lift)` 用插值后的关节位置加跳跃偏移，
每帧更新球和线的端点；线段长度接近 0 时禁用，避免 NaN。隐藏时把整个
GameObject 失活，`UpdatePose` 也会提前返回。

**`TrajectoryRenderer`**：一条 111 点 `LineRenderer`，渐变从灰到白到青；
12 个采样点小球（过去灰、未来青）；一个橙色目标箭头和箭头头。`T` 键切换
`Visible`，`UpdateVisual` 每帧从控制器轨迹读取位置。

**`FollowCamera`**：右键拖动改 `_yaw/_pitch`，滚轮改 `_distance`
（每格 0.6 m，clamp 到 1.0–10 m）；目标点 `_target.position + up*1.05` 用
指数平滑；相机位置用 `1 - Exp(-18*dt)` 平滑；最后用地形高度 +0.35 m 做下限，
防止相机钻进山体。

**`DemoHud`**：

- `BuildCanvas` 创建 `Canvas`（ScreenSpaceOverlay、sortingOrder 10）、
  `CanvasScaler`（1280×720、MatchWidthOrHeight 0.5）、`GraphicRaycaster`，
  以及带 `InputSystemUIInputModule` 的 `EventSystem`。
- 布局按 1600×900 设计，`LayoutScale = 0.8` 映射到 1280×720；字号再乘 1.08，
  保证 12 单位字在 1280 参考分辨率下是原生 12 px。
- 字体按 `Microsoft YaHei UI → Microsoft YaHei → PingFang SC →
  Hiragino Sans GB → Noto Sans CJK SC → Arial` 创建，失败回退
  `LegacyRuntime.ttf`。
- 左侧遥测：phase/bin、speed/damping、后端/推理耗时/FPS/加载耗时、位置/地形、
  离地/最高、6 路步态条。
- 右侧设置：后端按钮、蒙皮角色按钮、语言按钮、速度滑条（对数 0.1–10×）、
  渲染帧率滑条（30–120）、输入提示。蒙皮按钮文字取
  `CurrentAvatar.LocalizedName`，没有可用角色时置灰并显示“不可用”，只有一套
  可用时按钮直接跳到那一套。bin 计数按 `_network.LoadedBins` 显示。
- 底部操作提示和状态行；`F1/F3/F4` 与 V（蒙皮切换）在 `Update` 里处理。

### 7.9 `DemoAutoTest.cs`：无人值守验证

协程流程：

1. 等 `IsReady`，隐藏 HUD，设 1280×720 窗口；
2. 记录起点、相位、截图目录（`Build/Screenshots`）；
3. 走 1.5 s → 斜向慢跑 1.5 s → 蹲 1 s → 跳 0.38 s → Bump 0.6 s →
   站立 0.9 s；
4. 记录位移，关闭脚本输入，执行 R 重置，量重置距离；
5. 遍历 `Avatars`，对每个可用角色：隐藏轨迹，切过去按其 `CaptureInput` /
   `CaptureSeconds` 播一段，拍背后 `07_{id}_back`，再把相机移到角色正前方
   `CaptureDistance` 米、`CaptureEyeHeight` 高度看向 `CaptureLookHeight`，
   拍正面 `07_{id}_front`，然后切回骨架（XN：`07_xn_back` / `07_xn_front`；
   黑塔：`07_herta_back` / `07_herta_front`）；
6. 关雾、禁用相机 rig，俯视拍整张地图（`(0,24,-17)`，欧拉 55°）；
7. 恢复雾，打开 HUD 拍中文/英文；
8. 关雾拍台阶路特写（`(10.5,4.5,-13.5)` 看向 `(-2,1.6,-9.9)`）；
9. `CountBoundaryWalls` 在 ±12.45 m 四处 `OverlapBox` 找名为 `Air Wall`
   的碰撞体；
10. 生成 `autotest_report.json`，按 PASS/FAIL 退出 0/1。

`Track` 每帧累计相位、最大速度、最大地形误差、最大关节水平漂移、6 路步态
峰值、非有限值检测。报告字段包括 backend、GPU 自检误差、模拟/渲染频率、
截图数、边界墙数、`avatars` 数组（每个角色的 `id` / `available` / `bones` /
`minBones`）、失败列表等。

判定阈值：

| 指标 | 失败阈值 |
| --- | --- |
| 非有限关节状态 | 任一 |
| 相位推进 | `< 2.0` 周期 |
| 位移 | `< 3.5 m` |
| 最大速度 | `< 1.0 m/s` |
| 地形误差 | `> 0.15 m` |
| 关节漂移 | `> 8 m` |
| 截图数 | `< 11 + 2×可用角色数` |
| 跳跃高度 | `< 0.30 m` |
| 重置距离 | `> 0.75 m` |
| 边界墙 | `< 4` |
| 蒙皮角色 | 任一不可用，或骨骼数 `< MinBoneCount`（XN 31、黑塔 12） |
| 步态峰值 | 任一路 `< 0.5` |
| GPU | 不可用 / 未启用 / 自检 `> 2e-3` |

当前结果见第 11 节。

### 7.10 `DemoBuilder.cs`：场景生成

`BuildDemo`（菜单 `PFNN/Rebuild Demo Scene`）的顺序：

1. `EnsureFolders`、`EnsureObstacleLayer`（在 TagManager 里找空层命名为
   `Obstacles`）；
2. `BuildWorldTerrainData`：513 高度图、25×25×10 m、逐像素 `WorldHeight`；
3. `BuildTerrainMaterial`、`BuildSkyMaterial`；
4. 新建空场景；
5. `BuildTerrain`（位置 `(-12.5,0,-12.5)`，`heightmapPixelError=0.25`）；
6. `BuildBoundary`：四道 25.6×20×0.3 / 0.3×20×25.6 的空气墙，放在
   `(0,10,±12.45)` 和 `(±12.45,10,0)`；
7. `BuildLighting`（方向光 46°/-38°、强度 1.5、软阴影）、`BuildCamera`
   （FOV 55、远裁剪 80、SMAA、后处理）、`BuildVolume`；
8. 创建空的 `Obstacles` 根节点；
9. `BuildBootstrap` 序列化 `viewCamera`、`sceneTerrain`、`maps[0]`、
   `trajectoryCorrection=0.75` 和 `phaseBins=50`；
10. 设置雾（指数平方、密度 0.035、颜色灰蓝）、天空、环境光；
11. 保存场景、写 Build Settings、设置 PlayerSettings（1280×720 窗口）。

`BuildAll` 是批处理入口：默认只重建场景，带 `-pfnnBuildPlayer` 时再打包。

`BuildPlayer` 输出 `Build/MyPFNN.exe`，Development Build，Windows x64。

### 7.11 `RuntimeValidation.cs`：数值校验

- 读 manifest、网络、参考用例；
- 校验关节数 31、静止姿态长度 93 且有限；
- 用 manifest 里的 bin 数（当前 50）加载网络，逐条 `network.Infer` 与 `Expected`
  比较，记录最大绝对误差；
- 校验 `BinForPhase(0)=0`、`(0.999)=bins-1`、`(1)=0`、`LoadedBins == manifest.bins`；
  再以一半 bin 数重新加载一次，确认 `LoadedBins == half`、
  `BinForPhase(0.999) == half-1` 且输出有限；
- `ValidateTerrain`：在 `Assets/PFNN/Resources/WorldTerrain.asset` 上创建临时
  Terrain，用 24 个确定性 `(u,v)` 点比较 `GetInterpolatedHeight` 与向下
  raycast；
- 写 `Build/runtime_validation.json`，batchmode 下用退出码表示结果。

## 8. 数据资产格式

`Assets/StreamingAssets/PFNN/` 三个文件缺一不可：

| 文件 | 大小（约） | 内容 |
| --- | --- | --- |
| `pfnn_runtime.bin` | 9.6 MB（9.1 MiB） | 4 组专家权重与归一化参数 |
| `pfnn_reference.bin` | 152 KB | 58 组 Python 参考输入/输出 |
| `pfnn_manifest.json` | 40 KB | 网络元信息、关节层级、静止姿态、文件 SHA-256 |

`pfnn_runtime.bin` 为小端格式：

```
int32 magic = 0x50464E4E ("PFNN")
int32 version = 3
int32 bins = 50, xdim = 342, hdim = 512, ydim = 311, slices = 4
float32 xmean[342], xstd[342]
float32 ymean[311], ystd[311]
重复 4 次（每组专家切片）：
    float32 W0[512*342], b0[512]
    float32 W1[512*512], b1[512]
    float32 W2[311*512], b2[311]
```

每行按 C-order 存储，`W0[row, col]` 的 `col` 是输入特征。文件里只存四组专家
权重；文件头的 `bins` 是导出的默认值（50），运行时实际烘焙的 bin 数由
`DemoBootstrap.phaseBins` 决定（1–128，默认 50，`PfnnNetwork.Load(path, bins)`
显式传入）。`PfnnModelData.BakeBins` 用 Burst 并行烘焙：对 `i=0..bins-1` 取
`pscale = 4*(i/bins)`、`mu = pscale - floor(pscale)`、`k1 = floor(pscale) % 4`，
对四组切片做三次插值。插值在 float64 下求值、只做一次 float32 取整，与导出
侧的 `export_unity._cubic` 运算顺序一致，因此烘焙结果与预计算导出逐位相同。
运行时用 `floor(phase*bins)` 选择所属 bin，属于速度优先的近似（误差约为半个
bin 的相位偏移），bin 越多误差越小但烘焙耗时和内存按比例增加。

`pfnn_reference.bin`：

```
int32 magic = 0x50524D31 ("PRM1")
int32 version = 1
int32 count, xdim, ydim
重复 count 次：
    float32 phase
    float32 input[342]
    float32 expected[311]
```

前 50 条是每个 bin 中心、输入等于 `Xmean` 的合成用例；后 8 条来自验证库
（`Xun/Pun` 的等距抽样），相位对齐到 bin 中心，避免 float32 序列化把参考
推到相邻 bin。

`pfnn_manifest.json` 除网络/关节信息外，还记录了归一化参数和两个数据文件的
字节数与 SHA-256；Unity 的 `PfnnManifestLoader` 只校验它需要的字段，哈希用于
人工核对导出一致性。

## 9. 地形与场景生成

场景只有一张 25×25 m 的地形，高度图分辨率 513，垂直高差 10 m，原点在
`(-12.5, 0, -12.5)`，出生点 `(0, 0, 0)`，面向 +z。整体是“北、西、南三面
高山围合，中央和东侧低”的山间盆地：

| 区域 | 位置 | 内容 |
| --- | --- | --- |
| 北侧山脊 | z > +6 | 西北高峰约 9 m，向东经过三个鞍部，降到东北约 2–3 m 的低峰 |
| 西侧山体 | x < −6 | 约 5–9 m 的大斜坡，台阶山路沿山腰折返向上 |
| 南侧山脊 | z < −6 | 西南高、向东南“起点”降到约 1 m，山路切进坡脚 |
| 中央盆地 | 中心 | 约 0.45 m 的出生点平台，北侧和南侧各有一片中坡，东南有小坡 |
| 东侧低地 | x > +4 | 约 0.4 m 的低平台，整个右侧最低 |
| 外圈 | 四边 | 可见高山边缘 + 四道不可见空气墙，防止走出地图 |

### 9.1 `WorldHeight` 的计算顺序

1. **基础高度**：`0.42 + 0.07 * Perlin(x*0.25, z*0.25)`，再加四个高斯峰
   （北侧 1.55/0.90、南侧 0.85、东南 0.55）。
2. **三面山脊**：用 `NorthRidgeX/H`、`WestRidgeZ/H`、`SouthRidgeX/H` 控制点
   线性插值，乘 `Smooth(5.8, 10.8, ...)` 掩码向盆地过渡；东侧用
   `Smooth(10.8, 12.5, x)` 压出低矮边唇。
3. **脊线噪声**：`0.35 + 0.9 * Ridged(x, z, 0.42, 3)`，给山脊增加密集凹凸。
4. **东侧低平台**：`x ∈ 3.2..10.2`、`z ∈ -6.8..8` 用平滑窗口压到约 0.42 m。
5. **出生点广场**：径向 `r = sqrt(x²+z²)`，`Smooth(1.8, 4.6, r)` 从 0.45 m
   过渡到周围地形。
6. **山路起点平台**：距 `(9.2, -10.2)` 1.4–3.0 m 内压到 0.50 m。
7. **台阶山路**：计算到 9 点折线的最近距离和路径高度。距路心 0.95 m 内
   完全平整，向外到 1.85 m 平滑过渡回山体；把高度量化到
   `0.50 + round((pathHeight-0.50)/0.12)*0.12`，形成 0.12 m 一级的平踏面和
   踢面，共约 60 级，从 0.50 m 升到 7.70 m。
8. **西北观景台**：距路径终点 1.2–2.4 m 内压到 7.70 m。
9. 最终 `Clamp(h, 0, 9.9)`。

### 9.2 地形材质

- `ConfigureWorldTerrainData` 设置 2 层 TerrainLayer：Grass（tile 1.5 m）和
  Rock（tile 1.0 m），alphamap 1024。
- 每个 alphamap 像素按坡度 `1 - normal.y`、归一化高度和山路距离计算
  `rockWeight`：坡度 0.10–0.28、海拔 0.35–0.55、山路 0.95。
- 对 rockWeight 做两遍半径 4 的盒式模糊（先水平后垂直），避免高频山脊
  变成迷彩状噪点，同时保留大块岩石区域。
- Grass/Rock 贴图是 256×256 的程序化 Perlin 噪声，首次生成时写 PNG 并
  `SaveAndReimport`。

### 9.3 边界

- 四道空气墙在 `±12.45 m`，尺寸 25.6×20×0.3（南北）和 0.3×20×25.6
  （东西），层为 `Obstacles`，无 Renderer，所以看不见但会挡住根节点和轨迹。
- `Obstacles` 根节点下没有任何建筑或障碍物，盆地中央完全开放。

### 9.4 重建与打包

菜单：

| 菜单 | 作用 |
| --- | --- |
| `PFNN/Rebuild Demo Scene` | 重建地形、材质、天空、雾、光照、空气墙、相机和 Build Settings |
| `PFNN/Build Windows Player` | 打包到 `Build/MyPFNN.exe` |
| `PFNN/Validate Runtime` | 运行 58 组推理 + 24 个地形点校验 |

命令行：

```bash
"<Unity 安装目录>/6000.3.25f1/Editor/Unity.exe" -batchmode -quit \
  -projectPath "<MyPFNN 工程目录>" \
  -executeMethod PFNNDemo.EditorTools.DemoBuilder.BuildAll \
  -pfnnBuildPlayer
```

注意：如果同一工程的 Unity 编辑器正开着，命令行构建会争用 `Library`。经验
做法是把 `Assets`、`Packages`、`ProjectSettings` 复制到临时目录，在临时目录
里 batch 构建，完成后再把 `Build/`、`Assets/PFNN/Scenes`、
`Assets/PFNN/Resources` 等生成物同步回来。不要直接杀掉正在运行的编辑器。

改地形常量（山脊控制点、路径点、台阶高度、东侧低地范围、雾密度、相机远裁剪）
都在 `DemoBuilder.cs` 顶部或 `WorldHeight` 附近；改完执行重建。换网络时只要
关节结构不变，重新导出 `StreamingAssets/PFNN` 后直接 Play 即可，不必重建
场景。

## 10. Python 离线管线与代码解读

只有重新训练或重新导出权重时才需要 Python。完整训练细节、数据规模和原版
差异见 [Python/README.md](Python/README.md)，这里给出代码地图和最常用的
流程。

### 10.1 命令

```bash
cd Python

# 地形 patch（13 张高度图 → Data/patches/patches.npz）
.venv/Scripts/python.exe -m MyPFNN.generate_patches

# 全量训练库（80 clip，流式写盘 + memmap 侧车）
.venv/Scripts/python.exe -m MyPFNN.generate_database \
    --stream --jobs 6 --no-compress --keep-npy

# 训练（默认读 Data/database/database.npz，写 Output/network/pfnn）
.venv/Scripts/python.exe -m MyPFNN.train_pfnn \
    --macro-epochs 20 --chunks 10

# 导出到 Unity
.venv/Scripts/python.exe -m MyPFNN.export_unity \
    --out ../Assets/StreamingAssets/PFNN
```

- `-m MyPFNN` 要求当前目录是 `Python/`，或把 `Python/` 加入 `PYTHONPATH`。
- 训练中断后加 `--resume`，从 `Output/network/pfnn/checkpoints/last.pt` 继续。
- 导出会覆盖 `pfnn_runtime.bin`、`pfnn_reference.bin` 和
  `pfnn_manifest.json`；当前导出结果与 Unity 工程内文件 SHA-256 一致。

### 10.2 模块地图

| 模块 | 作用 |
| --- | --- |
| `paths.py` | 默认数据/输出路径、`default_clips()`、`clip_type()` |
| `skeletondef.py` | 31 关节常量：SDR/HIP/FOOT/HEAD、`JOINT_WEIGHTS`、`JOINT_SCALE` |
| `motion/BVH.py` | BVH 解析为 `Animation` |
| `motion/Animation.py` | 全局变换、FK |
| `motion/Quaternions.py` / `Pivots.py` | 四元数、轴角 |
| `preprocess_footstep_phase.py` | 从脚部速度检测落脚点，生成 `.phase` 和 `_footsteps.txt` |
| `gait_v3.py` | 解析 `_gait.txt` 段，生成 8 列 `.gait` |
| `generate_patches.py` | 从高度图随机裁剪 128×128 patch，去均值、限幅 |
| `generate_database.py` | 核心特征构造、地形拟合、流式合并 |
| `data.py` | 读库、分块均值/方差、归一化掩码 |
| `model.py` | 四专家 PyTorch 网络、确定性初始化 |
| `training/` | `TrainConfig`、`Trainer`、`CheckpointStore`、指标、日志 |
| `train_pfnn.py` | argparse 门面 |
| `export.py` | `network.npz` 与 50 组原始 bin |
| `export_unity.py` | `pfnn_runtime.bin`（四组专家权重）、参考用例、manifest |
| `tests/` | 模型与动作测试 |

### 10.3 动作预处理与特征

`generate_database.build_database` 对每个 clip：

1. `BVH.load`，`filter_joints`（当前 31 关节没有过滤项）；
2. `anim.offsets/positions *= JOINT_SCALE`（5.644），`anim = anim[::2]`
   把 120 Hz 降到 60 Hz；
3. 读 `.phase` 和 `.gait`，同样 `[::2]`；
4. 把 8 列原始步态中的 run 合并进 jog、crawl 合并进 crouch，压成 6 列
   （stand/walk/jog/crouch/jump/bump）；
5. `process_data` 生成 `(Pc, Xc, Yc)`；
6. 用 `_cycle_slices` 找到每个步态周期的窗口；
7. `process_heights` 为每个周期拟合地形，得到右/中/左三排高度；
8. 把高度拼进 X，把 `hmean` 从关节 y 中减掉，保持输入/输出尺度一致。

`process_data` 的关键步骤：

```python
# 前向：肩/髋横向向量的叉积，再高斯平滑
forward = ndimage.gaussian_filter1d(np.cross(across, [0,1,0]), 20, axis=0)
root_rotation = Quaternions.between(forward, [0,0,1])
# 局部位置/速度/旋转
local_positions = root_rotation[:-1] * (global_positions[:-1] - root_xz)
local_velocities = root_rotation[:-1] * (global_positions[1:] - global_positions[:-1])
# 根速度/角速度
root_velocity = root_rotation[:-1] * (global_positions[1:,0] - global_positions[:-1,0])
root_rvelocity = Pivots.from_quaternions(root_rotation[1:] * -root_rotation[:-1]).ps
```

每个窗口 `i`（步长 1 帧）生成：

- X：12 个轨迹点的位置/方向、6 路步态、31 关节位置/速度；
- Y：根速度/角速度、相位增量、4 个脚接触、未来 6 个轨迹点、下一帧关节
  位置/速度/旋转 log。

X 和 Y 的维度正好是 342 和 311，与 Unity 端一致。

### 10.4 地形拟合

`process_heights` 的目标是：给一段步态周期找到最匹配的高度图 patch，并把
脚部接触点拟合到该地形上。

1. 对每帧计算左右脚 heel/toe 的全局位置和接触布尔值；
2. 取“脚下”点和“抬起”点，减去平均高度；
3. 对每个 patch 计算：
   - `terr_down_err`：接触点与 patch 高度的偏差；
   - `terr_up_err`：抬起点不应低于地形；
   - `terr_over_err`（jumpy）：跳跃时不能过高；
   - `terr_beam_err`（beam）：横梁两侧远处应低于横梁；
4. 选误差最小的 `nsamples=10` 个 patch；
5. 用 RBF（`smooth=0.1`, `linear`）拟合脚部残差；
6. 在根点、右侧 25、左侧 25 处采样高度，按窗口取 12 个采样点，输出
   `(3, nsamples, 12)` 的地形高度和平均值。

这些高度最终变成 X 的最后 36 维，以及 Y 中未来轨迹的地形参考。

### 10.5 模型

`model.py` 的 `PhaseFunctionedNetwork`：

- 参数形状：`W0(4,512,342)`、`W1(4,512,512)`、`W2(4,311,512)`，
  `b0/b1/b2` 对应 4 组。
- `_phase_indices`：`pscale = 4*phase`，`mu = pscale % 1`，
  `k1 = floor(pscale) % 4`，`k0/k2/k3` 是前后邻居。
- `_mix_parameter`：对每组参数做三次插值
  `c3*mu³ + c2*mu² + c1*mu + y1`；**在参数级混合**，不是输出级。
- 前向：`W0@x + b0 → ELU → dropout → W1@h + b1 → ELU → dropout →
  W2@h + b2`，输出线性。
- dropout：训练时 `mask.bernoulli_(0.7)`，推理时关闭；使用三个独立
  `torch.Generator`，种子来自原版 `RandomState` 的前三次抽取。
- `weight_cost`：`gamma * mean(|W|)` 对 W0..W2 求和，再除以 6（原版六层
  的平均口径）。

`build_network(seed=23456)` 严格按原版顺序抽取：3 个 dropout 种子、W0、
W1、W2、trainer 种子；bias 初始化为 0。

### 10.6 训练

`Trainer.run`：

1. `config.validate()`；
2. `_load_database`：优先 `database_npy/` memmap，否则读 npz；
3. `_prepare_normalisation`：`compute_normalisation` 计算并保存
   `Xmean/Xstd/Ymean/Ystd`，同时做分块有限性检查；
4. `_build_model`：`build_network` + `Adam(lr=1e-4, betas=(0.9,0.999))`；
5. `_restore_if_requested`：`--resume` 时恢复模型、优化器、RNG 和 stats；
6. 每个 macro epoch：`rng.shuffle(index)`，切成 `chunks=10` 份；
7. `_train_chunk`：把 chunk 拷到设备、原地减均值除标准差、拼上相位列
   （343 维）、按 batch 32 计算 `MSE + weight_cost`、反向、Adam；
8. 每个 chunk 后可 `save_network_npz`；
9. 每 `checkpoint_every=5` 个 macro epoch 保存 `checkpoint.pt`；
10. 结束后导出 `network.npz`、`last.pt`、`norm.npz`、`phase_bins/`。

数值契约：固定种子、固定 shuffle 顺序、固定 batch 顺序；dropout mask 无法
与 Theano GPU RNG 逐位一致，但种子和统计行为一致。

### 10.7 导出

`export_unity` 的两个步骤：

- `write_runtime_bin`：读 `network.npz` 的 `L000_W..L005_b`，按第 8 节布局把
  四组专家切片原样写成小端（9.6 MB）。
- `phase_bins` + `write_reference`：对 `i=0..49` 取 `pscale = 4*(i/50)`、
  `mu = pscale % 1`、`k1 = floor(pscale) % 4`，对 W0/W1/W2/b0/b1/b2 做三次
  插值转 float32，再用这批 bin 生成 50 个 bin 中心用例 + 8 个验证库抽样。
  这一步只为参考值服务，不再写进运行时文件；参考用例的相位固定在 50 等分
  的中心，与运行时实际用多少个 bin 无关。

manifest 记录维度、专家切片数、关节、静止姿态、文件 SHA-256。

`export.py` 另外保留原版风格的 `network.npz` 和 300 个 `*.bin`，方便与
`Python/Orignal` 对照。

### 10.8 数据规模与训练状态

| 内容 | 规模 |
| --- | --- |
| `Data/raw` | 80 clip + mirror、362 个文件、1.1 GB |
| `Data/patches/patches.npz` | 16,848 × 128 × 128，621 MB |
| `Data/database/database.npz` | 4,353,570 行，11.4 GB |
| `Data/database/database_npy/` | memmap 侧车，11.4 GB |
| `Data/validation` | 8-clip 验证库，37 MB |

当前全量网络训练了 3 个 macro epoch（原版为 20），macro 均值
0.3899 → 0.3384 → 0.3245；继续训练用
`--resume --macro-epochs 20`，预计还需 25–30 小时。`Python/Orignal/` 是
原版代码与数据的只读参考副本，管线和 Unity 都不依赖它。

## 11. 验证与测试

### 11.1 运行时校验

Unity 菜单 `PFNN/Validate Runtime`，或命令行：

```bash
"<Unity 安装目录>/6000.3.25f1/Editor/Unity.exe" -batchmode -quit \
  -projectPath "<MyPFNN 工程目录>" \
  -executeMethod PFNNDemo.EditorTools.RuntimeValidation.Run
```

检查项：

- 58 组 Python 参考输入/输出，最大推理误差应 < 5e-3（当前远低于）；
- 24 个地形采样点，`GetInterpolatedHeight` 与 `Physics.Raycast` 一致性；
- 网络加载、维度、归一化参数、bin 映射有效性。

当前结果（`Build/runtime_validation.json`）：**PASS**，58 组，推理误差
`3.29e-5`，地形误差 `0.0000019 m`，权重加载 + 烘焙 `80 ms`（烘焙 `48 ms`）。
推理误差与改动前逐位相同（`0.000032901763916015625`），说明加载期烘焙出的
权重与原先预计算的 bin 一致。

### 11.2 播放器自动测试

```bash
Build/MyPFNN.exe -pfnnAutotest
```

流程：站立 → 行走 → 斜向慢跑 → 蹲伏 → 跳跃 → Bump → 站立 → R 重置 →
每个可用蒙皮角色背后/正面（`07_{id}_back` / `07_{id}_front`）→ 俯视拍整张
地图 → 中/英 HUD → 台阶路特写。检查数值有限性、相位推进、位移、速度、贴地、
关节漂移、跳跃高度、gait 覆盖、重置误差、四道边界空气墙、`avatars` 里每个
角色的可用性与骨骼数、GPU 可用性与自检误差，并把截图和 `autotest_report.json`
写到 `Build/Screenshots/`。截图数固定 11 张，每个可用的蒙皮角色再加 2 张
（全开 15 张）；两套蒙皮模型都按必需项断言，缺失会让报告 FAIL。退出码 0 为
PASS，1 为 FAIL。

最近一次 60 Hz 实测（`Build/Screenshots/autotest_report.json`）：**PASS**

| 指标 | 当前值 |
| --- | --- |
| 总时长 | 10.01 s |
| 相位推进 | 7.335 周期 |
| 位移 | 5.501 m |
| 最大速度 | 1.683 m/s |
| 最大地形误差 | 0.0335 m |
| 最大关节水平漂移 | 0.564 m |
| 最大跳跃高度 | 1.040 m |
| 重置距离 | 0.00 m |
| 边界墙 | 4/4 |
| GPU 自检最大差 | 7.63e-6 |
| 步态峰值 | 6 路均约 1.0 |
| `avatars` | XN 可用 31 骨；黑塔可用 14 骨映射（pelvis 1.08 m、toe 0.05 m） |
| 截图 | 15 |
| failures | `[]` |

截图包括 `01_walk` 到 `07_reset`、XN 背后 `07_xn_back`、正面 `07_xn_front`、
黑塔背后 `07_herta_back`、正面 `07_herta_front`、`08_overview`、`09_hud_zh`、
`10_hud_en`、`11_stairs`。截图的角色命名由各视图的 `Id` 小写决定，新增角色
不需要改测试代码。
仓库不保存截图，运行测试会自动重建目录。

### 11.3 渲染帧率一致性

分别用 30/60/120 Hz 跑完整自动测试：

| 渲染帧率 | 位移 | 相位 | 结果 |
| --- | --- | --- | --- |
| 30 Hz | 5.492 m | 6.227 | PASS |
| 60 Hz | 5.407 m | 6.220 | PASS |
| 120 Hz | 5.396 m | 6.212 | PASS |

差异仅来自固定步长批处理的时间边界，说明改变渲染帧率不会改变网络预测。

### 11.4 速度倍率冒烟

`-pfnnSpeed 10` 跑同一条路线：位移 12.1 m、相位 42.5 周期，地形误差
0.035 m，**PASS**。角色会撞到 25 m 盆地四周的空气墙，所以位移不是简单的
10 倍；相位和动作速度仍然明显加快，倍率本身工作正常。

### 11.5 Python 测试

```bash
cd Python
.venv/Scripts/python.exe -m MyPFNN.tests.test_motion
.venv/Scripts/python.exe -m MyPFNN.tests.test_model
```

当前 `test_motion` 通过；`test_model` 中 PyTorch 前向与独立 NumPy 实现的
max abs diff `5.8e-8`，反向 + Adam 在固定 batch 上从 1.0496 降到 0.0644，
初始化/洗牌确定性和 dropout 行为均通过。更完整的验证记录见
[Python/README.md](Python/README.md)。

## 12. 性能与资源

- 权重加载约 73–80 ms（9.6 MB 内存映射读取 + 校验 + Burst 烘焙默认 50 个
  bin，烘焙本身 45–51 ms）；完整启动约 0.5 s。烘焙期峰值内存比常驻多一份四组
  切片（约 9 MB），烘焙结束后立即释放。bin 数可调：数量翻倍时烘焙时间和常驻
  权重内存也大致翻倍。
- GPU 路径每步同步读回 311 个输出，当前规模下足够实时，但还不是异步流水线；
  HUD 会显示 `LastInferenceMilliseconds`。
- CPU 路径是 Burst 多线程，无 GPU 环境可用；速度较慢，但结果与 GPU 自检
  差值在 `1e-5` 量级。
- 渲染帧率只影响画面刷新，不影响模拟；30 Hz 批量补步，120 Hz 插值。
- 自动测试在 RTX 5060 Laptop 上约 10.0 s 完成完整动作序列、重置、两套蒙皮
  正反面、俯视与台阶路特写，全开时共 15 张截图。
- `Build/` 约 307 MB；`Assets/StreamingAssets/PFNN` 约 9.6 MB；
  XN 模型与贴图约 4 MB；黑塔模型与贴图约 19 MB；`Python/Data` 约 25 GB。

## 13. 已知限制

- 全量网络只训练了 **3 个 macro epoch**（原版 20），动作幅度和速度弱于
  完整训练；可以继续训练后重新导出。
- 不提供通用的运行时 GLB/FBX 导入与自动 humanoid retargeting。内置的
  `XN_Character.fbx` 因为骨骼名称/层级/骨长与 PFNN 一致，可以按名字直接驱动；
  黑塔 MMD 模型靠一张 14 行的手写映射表，这两者都不可推广到任意模型，换角色
  需要重新做骨骼映射、比例和绑定姿态适配。
- 蒙皮显示只用关节位置重建旋转，没有沿骨骼轴的 twist 信息，也没有足部 IK、
  手指独立动画或布料模拟；快速摆臂时袖口可能有轻微滚动。黑塔模型骨盆高
  1.08 m、腿长 1.03 m，对齐到 PFNN 的 0.98 m 髋高后脚底约低 4.5 cm，行走时
  会有轻微入地；要么接受，要么按 `0.98/1.08` 给模型统一缩放。
- gait 权重不强制归一化（原 Demo 同样允许和 >1），HUD 显示原始值。
- GPU 后端使用同步 `GetData` 读回，不是异步流水线。
- 地图只有一张 25×25 m 的封闭盆地，没有切图/流式加载；10× 速度下会很快
  撞到外围空气墙。
- 运行时只使用网络输出的根运动、未来轨迹、关节位置/速度和相位增量；
  接触通道和关节旋转 log 目前未参与控制。
- `Build/Screenshots`、Unity `Logs` 和 `Library` 属于可再生成产物；
  权重使用 Git LFS，克隆时需先安装 `git lfs`，否则只会得到指针文件。
- 本仓库未单独声明许可证；二次分发时请同时遵守 `Python/Orignal/LICENSE.md`
  中原版代码与数据的许可条款。

## 14. 常见问题

**双击 exe 没反应或闪退？**

确认 `Build/` 目录完整（`MyPFNN.exe`、`UnityPlayer.dll`、`MyPFNN_Data/`、
`D3D12/` 等），不要只拷贝 exe。查看 Unity 播放器日志
`%USERPROFILE%\AppData\LocalLow\<公司>\<产品>\Player.log`。

**进入场景后角色不动 / 黑屏？**

确认 `Assets/StreamingAssets/PFNN/` 下三个文件存在且未被杀毒软件隔离；
Console 若出现 `missing .../pfnn_runtime.bin` 就是数据缺失。场景里本来没有
预制角色，角色由 `DemoBootstrap` 运行时创建，这是正常的。

**HUD 中文显示成方块？**

系统缺少中文字体。安装微软雅黑、苹方或 Noto Sans CJK 任意一种；HUD 会按
`Microsoft YaHei UI` → `Microsoft YaHei` → `PingFang SC` → `Noto Sans CJK`
回退。

**F4 没有反应？**

只有 GPU 初始化成功时才允许切换；HUD 的 Backend 显示 `CPU` 说明当前是
回退路径。检查显卡是否支持 DX11/DX12，以及 `PfnnInference.compute` 是否
被正确导入。

**为什么 10× 很快停住？**

25 m 的盆地四周在 ±12.45 m 处有空气墙，10× 下几秒就会撞墙；这是预期行为，
按 R 回到出生点即可。自动测试用 10× 验证倍率，撞墙后仍会继续推进相位和
动作。

**为什么 30/60/120 Hz 的位移略有不同？**

网络固定 60 Hz，渲染帧率只改变每帧执行/插值的步数；批处理边界会让总步数
差一两步，所以位移和相位有极小差异，不是网络随帧率变化。

**为什么输出是 311 维而不是 31×3？**

311 维包含根速度/角速度/相位增量/脚接触、未来 6 个轨迹点、31 关节的位置、
速度、旋转 log。关节位置只占 93 维；运行时还会用到速度和轨迹，所以不能只
输出 93 维。

**为什么运行时输入 342 维，训练时却是 343 维？**

训练时相位作为最后一列拼进网络输入；运行时 `Infer(x, phase, y)` 把相位
单独传入，避免它被归一化。342 维特征本身完全一致。

**为什么文件里只存四组专家，运行时还要烘焙 50 个 bin？**

四组切片只有 9.6 MB，50 个 bin 是 114 MB。烘焙一次性花 45–48 ms，换来包体和
仓库缩到十分之一，权重仍只上传 GPU 一次。如果改成每帧在相邻 bin 之间插值，
每帧要多算约 60 万个权重，60 Hz 下不划算。默认的 50 也不是写死的常量：
`DemoBootstrap` 的 `phaseBins`（Inspector 可调，1–128）决定加载时烘焙多少个
bin，改大可以减少最近 bin 近似的相位误差，代价是烘焙耗时和内存线性增长。

**可以删除 Library、Logs、UserSettings、csproj 吗？**

可以，Unity 会重建；删除后首次打开会重新导入并编译着色器。不要删除
`Assets`、`Packages`、`ProjectSettings` 和 `Assets/StreamingAssets/PFNN`。

**可以删除 Python/Data 吗？**

只运行 Demo 或只改 Unity 代码时可以，能省约 23 GB；重新训练时需要重新
生成训练库（82 分钟量级）或从备份恢复。

**骨骼视图能换成真实角色吗？**

工程已内置两套可切换的蒙皮角色：按 V 或点右侧“蒙皮角色”按钮，在调试骨架、
`XN_Character.fbx`（31 关节，名称与 manifest 一致）和黑塔 MMD 模型（14 骨
方向重定向）之间循环。它们只替换显示，不改变网络、步态和碰撞。

换成其他角色仍需自己做蒙皮/重定向。当前网络输出的是固定 31 关节、固定比例
的关节位置和速度；直接把成人数据模型套到其他体型上会出现脚滑、穿地、关节
极限不自然。常见做法是均匀缩放做快速验证，或在目标骨架上用 IK/retargeting
适配脚部接触。

**按 V 没有出现蒙皮角色？**

先看 Console：`[PFNN] optional avatar not found in Resources: ...` 表示某个
FBX 没导入或路径不对；`XN avatar is missing bone ...`、
`Herta avatar mapping failed for ...` 表示模型骨骼名与映射表不一致；模型被
拒绝时对应视图会被销毁、HUD 按钮会跳过它。也要确认
`Resources/Characters/XN/XN_Character.fbx` 和 `Resources/Characters/Herta/Herta.fbx`
及其 `Textures/` 存在。两个模型都缺失时 HUD 按钮会显示“不可用”并置灰。

**成人数据训练的模型能用在小孩角色上吗？**

可以“近似”用，但不能指望比例正确。BVH 只是动作格式；PFNN 学到的是固定
31 关节骨架和固定体型比例下的关节位置/速度分布，输入还包含以 cm 计的绝对
关节量与步长。均匀缩放能让角色大体动起来，但头身比、腿长/躯干比不会改变，
仍会出现脚底打滑、穿地、关节极限不自然。可信结果需要在儿童数据上重训练/
微调，或用 IK/retargeting 适配儿童骨骼并处理脚部接触。

**构建时提示场景不在 Build Settings？**

`PFNN/Rebuild Demo Scene` 会自动写入；如果手动改过，检查
`ProjectSettings/EditorBuildSettings.asset` 中是否包含
`Assets/PFNN/Scenes/PFNN.unity`。

**为什么不用 Sentis/ONNX？**

权重只有 4 组固定维度的全连接层，自己写 ComputeShader 可以完全控制权重
布局、归一化和同步读回，避免引入推理框架和模型转换误差；CPU 路径也便于
逐位对照 Python 参考。

**Python 命令提示 `No module named MyPFNN`？**

必须在 `Python/` 目录下执行，或设置 `PYTHONPATH` 指向该目录；包名是
`MyPFNN`，不是 `pfnn`。

**Orignal/ 需要保留吗？**

它是原版 PFNN 的代码与动作数据参考副本，管线和 Unity 都不依赖；保留便于
对照算法和许可证，删除不影响运行或训练。它内部的英文 README/文档保持原版
原文，不属于本项目文档；本项目自己的根 `README.md` 和
`Python/README.md` 均为中文。

## 15. 后续计划

1. **继续训练**：从当前 3 macro checkpoint 续跑到 20 macro，提升动作幅度
   和速度；预计 25–30 小时。
2. **运行时模型导入**：评估 glTFast/Assimp + humanoid retargeting，支持
   GLB/FBX 角色和儿童比例。
3. **蒙皮细化**：给两套蒙皮角色加足部 IK、手指姿态和更好的 twist 估计，
   减少快速摆臂时的袖口滚动，并把黑塔模型的髋高按身高缩放对齐。
4. **异步 GPU 读回**：用 ComputeBuffer 异步回读或双缓冲，减少同步等待。
5. **更多地形/障碍**：在保持 60 Hz 的前提下增加地图内容或流式加载。
6. **测试扩展**：增加不同地形坡度、连续跳跃、长时间稳定性测试。

## 16. 参考与致谢

- Daniel Holden, Ikhsanul Habibie, Ikuo Kusajima, Taku Komura.
  *Phase-Functioned Neural Networks for Character Control*, SIGGRAPH 2017.
- 项目主页：<http://theorangeduck.com/page/phase-functioned-neural-networks-character-control>
- 原版代码与数据参考副本：`Python/Orignal/`（来自公开的 PFNN 仓库）
- 原版 PFNN Unity 2022 Demo（远端参考，不在本仓库内，未修改）
- Unity 6、URP、Input System、UGUI 及 ComputeShader 文档
