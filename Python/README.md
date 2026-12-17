# MyPFNN Python 离线管线

> 项目总览、Unity 运行方式、操作与构建见 [../README.md](../README.md)。

`Python/` 是 MyPFNN 的独立离线项目：原始动作数据处理、PFNN 训练库生成、
PyTorch 训练，以及 Unity 运行时所需推理资产的导出。代码全部在 `MyPFNN/`
包里，用 `python -m MyPFNN.<module>` 调用；数据与产物分别在 `Data/`、
`Output/`，环境在 `.venv/`。`Orignal/` 只是原版代码与动作数据的参考副本，
不参与构建或训练。

## 目录

```
Python/
├─ pyproject.toml          项目元数据（可选 pip install -e .）
├─ README.md               本文件（唯一的管线说明）
├─ MyPFNN/                 代码包
│  ├─ paths.py             路径常量 + 80 clip 的精确顺序
│  ├─ skeletondef.py       31 关节骨架
│  ├─ motion/              BVH、Animation、Quaternions、Pivots、Learning (RBF)
│  ├─ gait_v3.py           *_gait.txt -> .gait（pandas 改为 NumPy）
│  ├─ preprocess_footstep_phase.py   BVH -> _footsteps.txt + .phase
│  ├─ generate_patches.py  heightmaps -> patches.npz
│  ├─ generate_database.py clips + labels + patches -> database.npz
│  ├─ data.py              训练库加载、统计、归一化
│  ├─ model.py             4 专家 phase-functioned 网络（PyTorch）
│  ├─ export.py            network.npz / 50 phase bins / demo .bin 导出
│  ├─ export_unity.py      Unity 运行时资产（runtime/reference/manifest）
│  ├─ training/            训练分层：config、Trainer、checkpoint、metrics、日志
│  ├─ train_pfnn.py        CLI 入口（argparse + 装配，命令保持兼容）
│  └─ tests/               test_motion.py、test_model.py
├─ Orignal/                原版 PFNN 代码与数据（只读参考）
├─ Data/
│  ├─ raw/animations/      362 个文件：81 BVH（80 clip + rest）+ gait/phase/footsteps
│  ├─ raw/heightmaps/      13 张地形高度图
│  ├─ patches/patches.npz  16,848 × 128 × 128（621 MB）
│  ├─ database/            全量训练库 database.npz + database_npy/
│  └─ validation/          8-clip / 22,350 行验证库
├─ Output/
│  ├─ logs/                运行日志与对比报告
│  └─ network/pfnn/        3-macro 全量权重、norm、phase_bins、checkpoints
└─ .venv/                  Python 3.13 独立环境
```

## 快速开始

所有命令都在 `Python/` 目录下执行，使用仓库自带的 `.venv`：

```bash
cd Python

# 1) 地形 patch（13 张高度图 -> Data/patches/patches.npz）
.venv/Scripts/python.exe -m MyPFNN.generate_patches

# 2) 全量训练库（80 clip，流式写盘 + memmap 侧车）
.venv/Scripts/python.exe -m MyPFNN.generate_database \
    --stream --jobs 6 --no-compress --keep-npy

# 3) 训练（默认读 Data/database/database.npz，写 Output/network/pfnn）
.venv/Scripts/python.exe -m MyPFNN.train_pfnn \
    --macro-epochs 20 --chunks 10
```

训练中断后加 `--resume` 从 `checkpoints/last.pt` 继续。默认路径全部由
`MyPFNN/paths.py` 解析成绝对路径；但 `-m MyPFNN` 要求当前目录是 `Python/`
（或把 `Python/` 加入 `PYTHONPATH`）。

## 环境

`Python/.venv` 是独立环境，不是共享 venv：用本机 Python 3.13.7 解释器新建，
再从另一个已有虚拟环境的 `Lib/site-packages`（约 5.6 GB，其中 torch 约 4.1 GB）
复制已安装包，避免重新下载数 GB 的 wheel。具体解释器与来源环境路径因人而异，
重建时按下面步骤操作即可。
已验证 numpy 2.4.2、scipy 1.17.1、torch 2.11.0+cu128，
`torch.cuda.is_available() == True`（RTX 5060 Laptop GPU）。

环境丢失时可重建：

```bash
cd Python
py -3.13 -m venv .venv
.venv/Scripts/python.exe -m pip install -e .
# 需要 CUDA 时按 PyTorch 官网安装对应版本
```

当前状态：全量 `Data/database/database.npz` 已构建完成（80 clip，
4,353,570 行，11.4 GB，82 分钟；`database_npy/` 为 memmap 侧车），全库
统计/归一化冒烟通过；8-clip 验证库上的 20 macro 训练已完成并核对损失下降。
全量库已按 3 个 macro 正式训练（macro 均值 0.3899 → 0.3384 → 0.3245，
共 5 小时 2 分），产物在 `Output/network/pfnn/`；继续到 20 macro 用
`--resume --macro-epochs 20`，预计还需约 25–30 小时。

## 数据管线

所有生成数据写入 `Python/Data`，不会写回原始动作文件。默认参数：

```bash
# 1) 标签（仅重建时使用；仓库自带标签直接用于训练）
.venv/Scripts/python.exe -m MyPFNN.gait_v3 --out-dir Output/checks/labels

# 2) 地形 patch（13 张高度图，seed 2，size 128，sparsity 15）
.venv/Scripts/python.exe -m MyPFNN.generate_patches

# 3) 验证库子集（8 clip，每 clip 最多 4 个 cycle）
.venv/Scripts/python.exe -m MyPFNN.generate_database \
    --clips LocomotionFlat01_000 LocomotionFlat12_000 \
            WalkingUpSteps01_000 WalkingUpSteps06_000 \
    --max-cycles 4 \
    --out Data/validation/database.npz

# 4) 全量库（流式 + 6 进程 + memmap 侧车）
.venv/Scripts/python.exe -m MyPFNN.generate_database \
    --stream --jobs 6 --no-compress --keep-npy
```

要点：

- `.gait` 重建已对全部 80 个文件验证：
  `Output/logs/gait_compare.txt` 为 `files=80 bad=0 max_abs_diff=0`。
- 全量 patch：X `(16848, 128, 128) float32`、C `(16848, 4)`，
  全部有限且 `|X| <= 50`（`Output/logs/patches_check.txt`）。
- `preprocess_footstep_phase.py` 可以运行，但其 `.phase` 输出与随仓库
  提供的标签**不一致**（LocomotionFlat01_000：max abs diff 1.0，
  mean 0.083，175 vs 183 个 footstep；见 `Output/logs/phase_compare.txt`）。
  训练以随仓库的 `.phase`/`.gait` 为准。
- 全量库：80 clip、4,353,570 行，X `(N,342)` / Y `(N,311)` /
  P `(N,)` float32，11.39 GB 未压缩，另有同尺寸 `database_npy/`
  （`Xun.npy` / `Yun.npy` / `Pun.npy`）。检查记录
  `Output/logs/full_database_check.txt`；全库统计 33 s
  （`Output/logs/full_db_stats.log`）。

## 训练

与原 Theano 实现保持一致的部分：

- 四组专家参数：`(4,512,342)`、`(4,512,512)`、`(4,311,512)`、
  `(4,512)`、`(4,512)`、`(4,311)`，共 2,391,260 个参数。
- 相位 `phi`（输入最后一列，343 维）→ `pscale = 4*phi`，对四个相邻参数集
  做三次插值：`W = sum_k w_k W_k`、`b = sum_k w_k b_k`（逐层）。
- `H1 = ELU(W0 drop(H0) + b0)`、`H2 = ELU(W1 drop(H1) + b1)`、
  `H3 = W2 drop(H2) + b2`。
- H0/H1/H2 使用 inverted dropout，keep 0.7。
- loss = MSE + `0.01 * sum(mean|W|) / 6`。
- Adam alpha 1e-4、beta 0.9/0.999、eps 1e-8、常数学习率；batch 32，
  每个 chunk 一遍，20 macro × 10 chunk，优化器动量跨 chunk 保留。
- 初始化与 `I = arange(N)` 洗牌沿用原版 `RandomState(23456)` 的抽取顺序
  （dropout 种子、W0/W1/W2、trainer 种子）；`tests/test_model.py`
  的 `test_original_rng_draw_order` 会校验。
- 每个 chunk 后写 `network.npz`，键名保持原版
  `L000_W`、`L001_W`、`L002_W`、`L003_b`、`L004_b`、`L005_b`。
- 代码结构分层但不改变数值行为：`training/config.py` 是不可变配置，
  `trainer.py` 负责数据/模型生命周期与 epoch 循环，`checkpoint.py` 负责
  续跑状态，`metrics.py` 汇总 batch/chunk 指标，`logging_utils.py` 处理
  日志与设备选择；`train_pfnn.py` 只保留 argparse 和装配。

常用命令：

```bash
# 验证训练（8-clip 库，20 macro × 10 chunk）
.venv/Scripts/python.exe -m MyPFNN.train_pfnn \
    --data Data/validation/database.npz \
    --out-dir Output/network/verify \
    --macro-epochs 20 --chunks 10

# 全量训练（自动使用 database_npy 侧车）
.venv/Scripts/python.exe -m MyPFNN.train_pfnn \
    --out-dir Output/network/pfnn \
    --macro-epochs 20 --chunks 10

# 断点续跑
.venv/Scripts/python.exe -m MyPFNN.train_pfnn ... --resume
```

每次运行的产物在 `Output/network/<run>/`：`network.npz`、`norm.npz`、
`Xmean.bin`/`Xstd.bin`/`Ymean.bin`/`Ystd.bin`、`phase_bins/W*_###.bin`、
`checkpoints/last.pt` 与 `checkpoints/macro_XXX.pt`。

## 导出到 Unity

Unity 不读 `network.npz` 或 300 个独立 bin，而是读一个包含四组专家权重切片
的二进制文件、一个参考输入输出集合和一个 manifest（phase bin 由 Unity
在加载时烘焙，默认 50，可在 `DemoBootstrap` 的 `phaseBins` 调整）：

```bash
cd Python
.venv/Scripts/python.exe -m MyPFNN.export_unity \
    --out ../Assets/StreamingAssets/PFNN
```

默认网络为 `Output/network/pfnn/network.npz` 与 `norm.npz`，参考用例来自
`Data/validation/database.npz`。会覆盖 Unity 工程里的
`pfnn_runtime.bin`、`pfnn_reference.bin`、`pfnn_manifest.json`；回到
Unity 重新 Play 即可（关节顺序未变时不需要重建场景）。

运行时格式（小端）：

```
int32 magic = 0x50464E4E ("PFNN")
int32 version = 3
int32 bins = 50, xdim = 342, hdim = 512, ydim = 311, slices = 4
float32 xmean[342], xstd[342], ymean[311], ystd[311]
repeat 4 times: W0, b0, W1, b1, W2, b2
```

Unity 侧从四组切片烘焙出 N 个 bin（默认 50；float64 三次插值、单次 float32
取整），之后按 `floor(phase * N)` 选择最近的 bin，做归一化 → W0 → ELU →
W1 → ELU → W2 → 反归一化。

## 验证

```bash
cd Python
.venv/Scripts/python.exe -m MyPFNN.tests.test_motion
.venv/Scripts/python.exe -m MyPFNN.tests.test_model
```

- `test_motion`：`motion tests OK`。
- `test_model`：PyTorch 前向与独立 NumPy 实现（原 Theano 公式）对比，
  max abs diff `5.8e-8`；反向 + Adam 在固定 batch 上从 1.0496 降到
  0.0644；初始化/洗牌确定性、dropout train/eval 行为均通过。
- `.gait` 对比：80/80 文件一致。
- 归一化（`MyPFNN/data.py`）与原版逐行转写对比：Xmean/Xstd/Ymean/Ystd
  的 max abs diff 为 0.0（`Output/logs/norm_compare.txt`）。
- 数据库构建：serial、streaming、`--jobs 4`、`--resume` 在 2-cycle
  构建上产生逐位一致的 X/Y/P。
- 验证训练（20 macro × 10 chunk，2,391,260 参数，RTX 5060）：
  首 chunk loss 1.4499；macro 均值 0.9090 → 0.1402（-0.7688，每个 macro
  都低于前一个）；1075.6 s。导出检查见 `Output/logs/training_check.txt`，
  日志 `Output/logs/train_pfnn_verify_stdout.log`。
- 断点续跑：从 macro-1 checkpoint 继续，macro 2 均值 0.517878 vs 连续
  0.518301；残差来自 GPU kernel 非确定性，不是状态丢失。
- 全量库（80 clip）：4,353,570 行，X/Y/P 形状与行数一致，全部有限，
  P ∈ [0,1]；`--macro-epochs 0` 在 33 s 内完成 memmap 统计且未把 11.4 GB
  读入内存。`JOINT_WEIGHTS` 的 1e-10 会让部分 masked `Xstd` 约为 9e11，
  这是原版公式（验证集为 8.6e11），归一化后这些关节通道为 0。
- 全量训练 3 macro × 10 chunk：chunk loss 0.509658 → 0.320440；
  macro 均值 0.389859 → 0.338350（-0.051509）→ 0.324480（-0.013870），
  共 18,105.6 s。`last.pt`（优化器、RNG、3 个 dropout 生成器、
  macro_epoch=3）、`network.npz`、norm、300 phase bins 检查见
  `Output/logs/training_3macro_check.txt`。

## 与原版的差异

- Theano → PyTorch：dropout mask 无法逐位一致。三个 torch 生成器使用原版
  三个 Theano `RandomStreams` 抽到的相同整数作为种子；初始权重与洗牌顺序
  完全一致。
- NaN：原版 `AdamTrainer.train` 会静默中途返回；本移植版会先保存
  `checkpoints/last.pt` 再抛异常。
- 50 × 6 个 phase-bin `.bin` 文件在训练结束时统一导出，而不是每个 chunk
  都导出（demo 格式的布局一致）。
- `network.npz` 原子写入（临时文件 + replace）。
- `generate_database --clips <name>` 使用子串匹配，因此精确基名也会选中
  对应的 `_mirror` clip。
- 全库 mean/std 使用分块 float64 累加（流式阈值 512 MB）；小库仍走原版
  `np.mean`/`np.std` 路径。
- `preprocess_footstep_phase.py` 的输出与随仓库标签不同（见上），训练使用
  随仓库标签。

## 后续工作

1. 继续全量训练到 20 macro：`--resume --macro-epochs 20`。3 个 macro
   端到端 5.0 h（平均 1.7 h/macro，chunk 460–930 s），剩余约 25–30 h。
2. `preprocess_footstep_phase.py` 是可运行的移植，但未做到与随仓库
   `.phase` 逐位一致；若必须重建标签，需要找回原版工具版本。
