# MinSR 的 PyTorch 移植说明

[`quantax_torch/`](../quantax_torch/) 是本仓库 `quantax` 的 PyTorch 实现。[`examples_torch/`](../examples_torch/) 的普通训练、对称训练和固定权重测量可独立运行，也可由 `run_pipeline` 串联。原 JAX 入口继续保留。10×10 方格的端到端验收已覆盖 RTX 4070 Ti 和 RTX 5060 Ti，初始权重和验收统计见[完整验收结果](#完整验收结果)。

## 安装和运行

先同步 PyTorch 环境。需要精确对角化等功能时，再单独安装本机编译的 QuSpin wheel。以下命令从仓库根目录运行。[安装说明](../README.md#python-311--pytorch-2100)

常用配置都在 [`examples_torch/run_pipeline.py`](../examples_torch/run_pipeline.py)。`PIPELINE_CONFIG` 设置共享的晶格和网络，`STAGES` 设置阶段长度，也可单独覆盖 `nsamples`、`max_parallel`、批量、`thermal_steps` 和 `sweep_steps`。保持三阶段的晶格和网络一致。编辑后直接运行：

```bash
.venv/bin/python -m examples_torch.run_pipeline
```

也可以用命令行指定设备、种子、网络、样本数和三个阶段的长度。以下命令使用较小的网络复现早期配置：

```bash
.venv/bin/python -m examples_torch.run_pipeline \
  --device cuda --seed 2347 --depth 16 --channels 16 --nsamples 1000 \
  --steps 2000 --symm-steps 1000 --measure-steps 100
```

流水线默认使用 10 × 10 周期方格，$J_1=1$、$J_2=0.5$，`msr=True`，网络为 30 层、64 通道、3 × 3 卷积核的 ResNet，设置 `use_sinh=True`。每阶段 1000 个样本，`max_parallel=32768`，交换采样使用第一和第二近邻。

| 阶段 | 默认长度 | 对称约束 | `reweight` | 热化 / 交换 | 参数步长 |
| --- | ---: | --- | ---: | ---: | --- |
| 普通训练 | 4000 步 | `TotalSz(0)` | 1.0 | 2000 / 200 | 0.001 |
| 对称训练 | 2000 步 | `TotalSz(0) + SpinInverse() + C4v()` | 1.0 | 2000 / 200 | 0.001 |
| 测量 | 100 轮 | `TotalSz(0) + SpinInverse() + C4v()` | 2.0 | 10000 / 1000 | — |

普通训练默认随机初始化。ResNet 在目标设备上生成权重，CUDA 的初始化和采样各自使用以 `--seed` 设置的生成器。传入 `--initial-weights` 可从指定的 ResNet `.eqx` 或 `.pt` 权重起跑，执行全部阶段。已有普通训练最终权重时，用 `FROM_CHECKPOINT` 或 `--from-checkpoint` 直接开始对称训练。单独运行对称训练或测量时，用 `examples_torch.train_symm --param-file` 或 `examples_torch.measure --param-file`。测量也可用 `--network-idx` 选择内置 ResNet 预设。[对称训练入口](../examples_torch/train_symm.py) · [测量入口](../examples_torch/measure.py)

普通训练和对称训练默认启用尖峰保护。算术能量均值与重加权均值相差超过 3 个加权标准差时，用重加权均值构造 MinSR 求解右端。重加权因子低于 1 的样本，其求解残差幅度上限为 3 个加权标准差乘以样本数的平方根。训练统计使用原局域能量，两阶段沿用原版的 Jacobian 中心化、伪逆和固定步长。训练遇到非有限值或求解失败时停止。固定权重测量直接由局域能量计算能量和中心方差。直接构造 `MinSR` 时可传 `energy_spike_guard=True` 启用这两项处理。[普通训练故障快照](minsr-training-instability.md#普通训练的尖峰修复) · [对称训练故障快照](minsr-training-instability.md#11-月-30-日验证对称训练)

训练入口及流水线可传 `--reweight 2.0`，让训练按 $|\psi|^2$ 采样。默认 `--reweight 1.0` 沿用公开训练示例。对称性短跑可用 `--reweight 2.0 --diagnostics --param-file` 从指定权重开始，采样链会重新热化。两个采样指数使用同一 MinSR 求解流程，固定权重测量使用 2.0。[训练入口](../examples_torch/train_symm.py) · [采样器](../quantax_torch/sampler/metropolis.py)

### CUDA ResNet 批量默认值

| 阶段 | 采样前向（输入/批） | 局域能量前向（输入/批） | 雅可比样本/批 |
| --- | ---: | ---: | ---: |
| 普通训练 | 4096 | 4096 | 1000 |
| 对称训练 | 4096 | 4096 | 1000 |
| 测量 | 4096 | 4096 | — |

对称训练和测量的前向输入按轨道成员计。可用 `--projected-forward-batch` 覆盖这两个阶段的采样前向批量。局域能量前向和训练雅可比分别用 `--local-energy-forward-batch` 和 `--jacobian-batch` 覆盖。局域能量默认批量受 `max_parallel` 限制并向下取整到完整轨道。局域能量和雅可比计算遇到显存不足时会用原样本缩批重试。首步日志记录前向上限和实际局域能量及雅可比批量。[RTX 4090 实测耗时](pytorch-cuda-benchmark.md#rtx-4090-实测) · [训练和测量实现](../examples_torch/workflows.py)

普通和对称训练分别在计算首批局域能量后规划 GPU 雅可比缓存。二维实值 ResNet 在 `external` 模式下使用 Ozaki 时，可按参数组或参数列构造 Gram。显存更紧时，`stream=True` 按样本批重算各组输入，直接填充 GPU 上的 FP64 Gram 工作区，不再另存整块 FP32 导数。每个参数列块仍包含所有样本。固定权重测量无需雅可比。[缓存规划代码](../quantax_torch/optimizer/minsr.py) · [参数分块代码](../quantax_torch/optimizer/_device_jacobian.py)

显存不足时保留原样本和求解右端。若求解时首组导数占用整块显存，先释放该缓存并在求解后重算。其余 GPU 重试依次减少缓存、缩小参数分块或求导批量。默认允许最后使用主机缓存；传入 `--no-host-jacobian-cache` 或设置 `MinSR(..., host_jacobian_cache=False)` 后，显存不足会明确报错，不会把雅可比移到主机。这不限制驱动分页、日志及检查点读写。

### 求解器精度对照

默认求解器为 FP64 `eigh`。实验选项 `--experimental-lanczos` 只用于 1000 或 10000 样本，不能和 `--diagnostics` 同时启用。1000 样本从 256 维开始检查，最多 999 维；10000 样本从 1024 维开始，最多 3072 维。基底和 Gram 留在原设备，投影三对角系数传到 CPU 求解。移位残差和相邻投影解的变化只用于判断收敛，不能保证最终参数误差。未收敛时回退完整分解，训练日志逐步记录实际后端、维数和原因。[实验求解器](../quantax_torch/optimizer/_lanczos.py)

以下两条命令各跑两次，一次保持默认，另一次追加 `--experimental-lanczos`。使用同一设备、环境和种子，分开保存输出。16 × 16 比较全流程测量均值、分块误差和中心方差。30 × 64 短测用于比较运行时间和早期训练轨迹，10 轮测量不用于判断最终收敛。另用相同权重和构型比较单步更新；1000 样本的速度不能外推到 10000 样本。

```bash
.venv/bin/python -m examples_torch.run_pipeline --depth 16 --channels 16 --nsamples 1000 --seed 2347 --steps 2000 --symm-steps 1000 --measure-steps 100 --no-host-jacobian-cache
.venv/bin/python -m examples_torch.run_pipeline --depth 30 --channels 64 --nsamples 1000 --seed 2347 --steps 100 --symm-steps 50 --measure-steps 10 --no-host-jacobian-cache --output-dir runs/benchmarks/resnet-3064-short
```

### CUDA 训练后端

两个训练阶段的中心化和求解使用全部样本。CUDA 实值 ResNet 训练默认使用项目依赖中的 cuBLAS 13.11.0.59，通过逐块 Ozaki FP64 `DSYRK` 构造 Gram。环境缺少兼容库时沿用原生路径。特征分解默认使用 PyTorch `default`，训练日志记录实际采用的 Gram 后端。[CUDA 开关](#cuda-开关)

独立调优命令可继续读写历史调优记录，默认目录为 `~/.cache/minsr/torch-cuda-tuning/`，设置 `XDG_CACHE_HOME` 后以该目录为根。正式训练和测量直接使用配置值。[独立调优记录](../examples_torch/_cuda_tuning.py)

可以用独立入口为指定网络和样本数生成调优记录。任选 `train`、`train_symm` 或 `measure`，按阶段配置热化并取一批样本，权重固定。没有匹配的局域能量记录时，独立入口会实测前向候选批量。以下用仓库附带的权重为测量阶段提前调优。省略 `--param-file` 时在 CUDA 上随机初始化，也可以传入自己的检查点。

```bash
.venv/bin/python -m examples_torch.tune_cuda measure --depth 30 --channels 64 --nsamples 1000 \
  --param-file params/square10x10_3064.eqx --output-dir runs/benchmarks
```

需要比较雅可比和局域能量批量的组合时，用独立的 [CUDA 矩阵基准](../scripts/benchmark_torch_training.py)。默认每组使用固定样本预热 2 次、计时 5 次，再将每阶段最快的两组各用 2 步/轮预热和 10 步/轮计时做完整复测。以下命令将 `benchmark.log` 和 `summary.json` 写入 `runs/benchmarks/<system>/<timestamp>/`。加上 `--save-tuning` 时，复测通过的胜者可供独立调优命令读取。

```bash
.venv/bin/python -m scripts.benchmark_torch_training --matrix --depth 30 --channels 64 --nsamples 1000 --save-tuning \
  --output-dir runs/benchmarks
```

ResNet 可加 `--separable`，用同一批样本分别筛选局域能量和 MinSR 的批量，再复测组合。`--warmup` 和 `--steps` 设置初筛次数，完整复测仍使用 2 次预热和 10 次计时。配合 `--save-tuning` 时，脚本会重放一批样本验证记录。RTX 4090 两组网络的实测参数见[批量实测与选择](pytorch-cuda-benchmark.md#rtx-4090-实测)。

对比采样指数时，单独运行训练基准两次，分别传入 `--reweight 1.0` 和 `--reweight 2.0`。用同一个 `--param-file`、随机种子、样本数和批量设置。加上 `--symmetric` 可测投影后的训练。终端逐步输出采样、局域能量、MinSR 和完整更新的耗时，以及能量、中心方差、参数更新范数和重加权有效样本数。耗时中位数排除预热和热化，重加权有效样本数只反映权重集中程度。[训练基准](../scripts/benchmark_torch_training.py)

已有候选时，可以按 [批量实测与选择](pytorch-cuda-benchmark.md) 交替短测，记录逐步的分配峰值、预留峰值和驱动空闲量。WSL 下也可同时采样 Windows 的专用及共享 GPU 内存。

单进程 CUDA MinSR 更新遇到显存分配错误时，用原样本缩减导数缓存或批量后重试。中心化、Gram 矩阵和求解始终使用全部样本。 [MinSR 实现](../quantax_torch/optimizer/minsr.py)

正式流水线结果默认写到 `runs/<system>/<timestamp>/`。训练输出日志、PDF 和权重，流水线的默认最终权重为 `params_4000.pt` 和 `params_symm_2000.pt`。测量输出 `measurement.log`、`measurement.csv` 和 `summary.json`。各阶段在热化开始、每完成 100 次交换提议以及热化结束时写入进度，后两列分别为距上次报告的区间耗时和阶段累计耗时，单位均为秒。

独立测量默认写入 `runs/measurements/<system>/<timestamp>/`。故障排查用 `--output-dir runs/diagnostics`，临时测试用 `--output-dir runs/.tmp/<测试名>`。

### 训练检查点与续训

普通训练和对称训练均永久保留每 100 步和最后一步的权重。对称训练另存每 10 步的滚动权重，仅保留最近 3 份。先原子替换新文件，再清理明确标记为滚动的旧文件。绘图频率不变。[保存与恢复逻辑](../examples_torch/training_checkpoints.py)

确认原进程已退出后，给 `--resume-latest` 传入包含 `training.log` 或 `training_symm.log` 的单个阶段目录。以相同网络、采样和求解配置启动，`--steps` 和 `--symm-steps` 是累计目标步数，不是剩余步数。恢复普通训练后会自动接续对称训练和测量；恢复对称训练则跳过普通训练。不支持与 `--diagnostics` 同用。

```bash
.venv/bin/python -m examples_torch.run_pipeline --resume-latest "$RUN_DIR" \
  --depth 30 --channels 64 --nsamples 10000 --max-parallel 4096 --jacobian-batch 64 \
  --projected-forward-batch 4096 --local-energy-forward-batch 4096 --no-host-jacobian-cache \
  --steps 5000 --symm-steps 1000 --measure-steps 100
```

按步号从大到小核验已写入日志的检查点。损坏或含非有限值的权重跳过，配置不匹配时报错。续训追加日志，曲线只恢复到所选检查点，采样链重新热化，不是随机数级精确回放。旧的 `--resume-in-place` 仍要求显式指定对称检查点和剩余步数。

### 固定权重测量的热化检查点

PyTorch 固定权重测量在热化结束后保存 `thermalized.pt`，包含全部采样链状态和随机数生成器状态。使用相同权重、种子、采样和计算配置时，可在测量命令中追加 `--thermal-checkpoint <归档目录>/thermalized.pt`，从该状态开始第 1 轮测量。换种子时重新热化。[测量入口](../examples_torch/measure.py) · [检查点实现](../examples_torch/thermal_checkpoint.py)

### ResNet 内置对称性

实值 ResNet 在周期方格上可用 `--ressum-symmetry` 选择下表的结构。外部轨道成员数对应对称训练和测量，每个外部成员再经过表中的内部方向数。[网络实现](../quantax_torch/nn/_symmetric_res_sum.py) · [训练与测量的对称分派](../examples_torch/workflows.py)

| 选项 | 网络中的变换 | 外部轨道成员数 | 内部方向数 |
| --- | --- | ---: | ---: |
| `external` (默认) | ResNet 的点群和自旋反演由外部投影实现 | 16 | 1 |
| `spin` | 输入是右邻和下邻的自旋乘积，全局翻转前后输入相同。 | 8 | 1 |
| `a1` | 8 个旋转/镜像共用同一套完整卷积核，通过所有残差块后再平均有符号振幅。 | 2 | 8 |
| `both` | 对 8 个旋转/镜像版本采用 `spin` 的输入，再用 `a1` 的读出平均振幅。 | 1 | 8 |

内置对称性从初始化起生效，检查点须匹配 `ressum_symmetry` 和 `ressum_symmetry_version`。默认 ResNet 的权重使用 `external`，可在对称阶段直接加入外部投影。选 `a1` 时，普通阶段已有 $A_1$，对称阶段再加入自旋反演投影。选 `both` 时，两个训练阶段使用同一对称扇区。加载早期内置对称性检查点时加 `--ressum-symmetry-version 1`，其结构使用首层方向平均、按点群轨道共享卷积系数或无偏置卷积后取绝对值。[流水线](../examples_torch/run_pipeline.py) · [对称分派](../examples_torch/workflows.py)

#### 网络如何保证这些对称性

自旋翻转会同时改变两个相邻自旋的符号，乘积保持不变。周期方格连通，右邻和下邻的乘积确定了构型相对于任一格点的自旋方向。点群变换会重新排列内部的 8 个方向，最后平均的振幅保持不变。新版每个 3 × 3 卷积核保留 9 个独立系数，`spin` 和 `both` 的首层使用两个输入通道。周期卷积和全格点平均实现零动量读出，交换采样保持总 $S^z=0$。[内置结构](../quantax_torch/nn/_symmetric_res_sum.py) · [全局读出](../quantax_torch/nn/nqs_layers.py#L18) · [交换采样](../quantax_torch/sampler/metropolis.py)

#### 原论文为何使用外部投影

原论文的 CNN 已内置平移对称性，点群和自旋反演由式 (29) 对已训练的波函数做外部投影。外部投影可复用主干权重，通过投影权重选择扇区。论文未交代为何采用外部投影。`a1 v2` 在固定权重下给出相同的点群投影，`spin v2` 用相邻自旋乘积作为网络输入。[论文 Methods 式 (28)–(29)](Chen-2024-MinSR/paper.pdf#page=8) · [投影开销](Chen-2024-MinSR/paper.pdf#page=18) · [内置对称性基准](pytorch-cuda-benchmark.md#内置对称性的分项耗时)

### Transformer 波函数

用 `--architecture conv-transformer` 或 `--architecture transformer` 在同一个 10 × 10 周期方格上运行三阶段管线。两种模型的结构、对称性、批量设置和验收步骤见[方格自旋模型的神经量子态架构](transformer-nqs-architectures.md)。

### CUDA 开关

可在 `Config` 设置。命令行参数使用小写连字符，布尔开关可加 `--no-` 前缀关闭。

| 配置 | 用途 |
| --- | --- |
| `projected_forward_batch` | 按展开后的对称轨道成员设置采样前向批量，受 `max_parallel` 限制。压缩采样按完整轨道向下取整。CUDA ResNet 默认用 4096。 |
| `local_energy_forward_batch` | 单独设置局域能量前向批量，按轨道成员计，须为轨道大小的整数倍且至多为 `max_parallel`。Transformer 启用局域能量重放时，自动批量至多为 512。 |
| `projected_periodic_conv` / `ordinary_periodic_conv` | 分别控制对称阶段和普通训练中 ResNet、卷积 Transformer 的专用周期卷积前向。注意力融合独立分派。 |
| `MINSR_LUT_CONV` (环境变量) | 10 × 10 格点上的居中 3 × 3 CUDA 周期卷积默认仅 64 通道查表。设为 `1` 同时启用 16、32 通道，设为 `0` 关闭。64 通道下 `MINSR_WIDE_CONV=1` 优先选择不查表的宽分块版本。见[实现说明](implementation-improvements.md)。 |
| `projected_local_energy_graph` | 控制对称训练、测量及两种 Transformer 普通训练中的局域能量 CUDA Graph 重放，也覆盖内置 $A_1$ 的 ResNet 普通训练。 |
| `projected_exchange_graph` | 控制 ResNet 和卷积 Transformer 在对称训练、测量中的采样 CUDA Graph 重放，也控制内置 $A_1$ 的 ResNet 普通训练的整批前向重放。 |
| `eigh_backend` | 训练进程的 CUDA 线性代数后端偏好。省略或传入 `default` 时采用 PyTorch 默认分派，`cusolver` 和 `magma` 分别优先使用 cuSOLVER 和 MAGMA。日志显示当前偏好。大型 FP64 求解在可用显存偏低时可释放空闲缓存，显式选择 MAGMA 时跳过这一步。 |
| `ozaki_cublas` | 默认 `"auto"`，由训练入口使用项目安装的 `nvidia-cublas`。可用 `--ozaki-cublas /path/to/libcublas.so.13` 显式指定 cuBLAS 13.10 或更新的共享库，也可用 `--no-ozaki` 或在配置中设为 `None` 选择原生 Gram。Ozaki 在独立句柄上用 FP64 `DSYRK` 累加各雅可比块的下三角，再补齐矩阵。 |

专用前向核在支持 Triton 的 NVIDIA CUDA 设备（计算能力 8.0 起）上按网络形状和精度启用。局域能量重放需要兼容的前向实现，整批复用 CUDA Graph，尾批直接求值。ResNet 的压缩采样会先尝试用一张图处理所有链，显存不足时再分组重放。卷积 Transformer 通常重放固定批量的采样前向，部分普通训练配置可以重放完整提议。实际路径可查训练日志和测量摘要。[CUDA 分派](../examples_torch/workflows.py) · [采样重放](../quantax_torch/sampler/metropolis.py)

### Ozaki 所用的 cuBLAS 版本

Windows 原生短测使用独立的 Python 3.11 环境，不直接套用仅覆盖 Linux 的根目录锁文件。在已装 `torch==2.10.0+cu128` 和其余项目依赖的测试环境中，用 `uv pip install --python <测试环境>/Scripts/python.exe triton-windows==3.6.0.post26 nvidia-cublas==13.11.0.59` 添加优化依赖。未指定 `CC` 时由 Triton 选择主机编译器，包括随包提供的 TinyCC。`auto` 在 NVIDIA 包内查找 `nvidia/cu13/bin/x86_64/cublas64_13.dll`，不替换 PyTorch 自带的 CUDA 12 库。用同一解释器运行 `-m scripts.check_torch --cuda-fast-paths`；若输出跳过 Ozaki 或周期卷积检查，不能算对应优化验证通过。[运行时检测](../quantax_torch/nn/_cuda_support.py) · [库选择](../quantax_torch/optimizer/minsr.py) · [数值检查](../scripts/check_torch.py)

CUDA Toolkit 13.5 基础版的 cuBLAS 13.10.0.20 已支持 FP64 `DSYRK` 的 Ozaki-II。已在 RTX 5060 Ti 上验证 PyTorch `+cu128` 单独加载 13.5 Update 1 的 cuBLAS 13.11.0.59。新版库用于 Gram 构造，完整特征分解和伴随雅可比乘法使用 PyTorch 的 FP64 路径。[基础版发布说明](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-toolkit-release-notes/index.html) · [Update 1 发布说明](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) · [Ozaki 原理](implementation-improvements.md#ozaki-矩阵乘法) · [训练与测量分项实测](pytorch-cuda-benchmark.md#ozaki-在训练和测量中的适用范围)

`uv sync --locked --inexact` 将 NVIDIA 的 `nvidia-cublas==13.11.0.59` 及其 NVRTC 依赖装进项目 `.venv`，即可运行默认的 Ozaki 路径。PyTorch `2.10.0+cu128` 自带的 CUDA 12.8 路径用于其余运算。训练无需另装 Toolkit 或手工复制共享库。旧环境没安装 `nvidia-cublas` 时仍可从 `.venv/lib/minsr-cublas/` 加载手工安装的库。[项目依赖](../pyproject.toml) · [锁文件](../uv.lock)

RTX 4090 的 ResNet 30 × 64 的普通和对称阶段各用 10,000 个固定样本复测。直接加载 Python 包时，Gram 与参数更新均和 Toolkit 13.5 Update 1 内的同版本 cuBLAS 逐元素一致。RTX 5060 Ti 的训练入口已验证默认加载、显式指定与关闭 Ozaki 三种配置。[4090 固定输入](../runs/benchmarks/pytorch-locked-cublas.n3SpMw/run-console.log) · [5060 Ti 入口检查](../runs/benchmarks/pytorch-locked-cublas.n3SpMw/entry-console.log)

## 数值验收

在仓库根目录用 JAX 导出固定权重和构型，再用 Torch 读取同一份输入。[数值对照脚本](../scripts/check_torch.py)

```bash
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 \
  environments/py311-jax062/.venv/bin/python -m scripts.check_torch --export-jax runs/.tmp/torch-reference
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 \
  .venv/bin/python -m scripts.check_torch --reference runs/.tmp/torch-reference
```

4×4 方格的 JAX 和 PyTorch 固定输入对照以及 PyTorch CUDA 检查均通过。比对范围包括波函数、局域能量、Jacobian、Gram 矩阵和 MinSR 更新。两个训练入口、测量入口和三阶段流水线也通过了短测。

PyTorch 环境中的 QuSpin 接口也通过了 4×4 方格的 CPU 检查，覆盖对称基底上的稠密态转换、精确对角化、精确采样和 `TDVP_exact` 更新。

### 完整验收结果

10×10 方格的 16 通道配置依次执行 2000 步普通训练、1000 步对称训练和 100 轮固定权重测量。对称训练和测量各自读取上一阶段的最终权重，PyTorch 各组使用种子 2347。表中每格依次列出 Pauli 总能量和中心方差，训练取末 200 步均值。[权重和日志归档](reproduction-results.md#已完成的复现) · [耗时对比](implementation-improvements.md#jax-与-pytorch-耗时对比)

| 设备 | 实现 | 初始权重 | 普通训练 | 对称训练 | 最终测量 |
| --- | --- | --- | ---: | ---: | ---: |
| RTX 4070 Ti | JAX | JAX 随机初始化 | −197.61995 / 20.39306 | −198.69231 / 6.21788 | −198.78751226 / 6.20959269 |
| RTX 4070 Ti | PyTorch | PyTorch 随机初始化 | −197.61237 / 23.40521 | −198.75008 / 6.80532 | −198.80542778 / 5.82108771 |
| RTX 5060 Ti | JAX | JAX 随机初始化 | −198.08309 / 21.61546 | −198.79243 / 7.52806 | −198.81543814 / 5.23723064 |
| RTX 5060 Ti | PyTorch | PyTorch CUDA 随机初始化 | −197.79088 / 20.12901 | −198.72981 / 5.55081 | −198.79906050 / 4.94921107 |

两组 PyTorch 运行均通过。普通训练和对称训练以两组 JAX 结果的区间为准，总能量分别向两端扩展 0.5 和 0.2，中心方差均向两端扩展 30%。最终测量以 RTX 5060 Ti 的 JAX 归档为准，总能量绝对差须在 0.10 以内，中心方差绝对差须在 1.5 以内。

PyTorch 早期在 CPU 上随机生成初始权重的部分运行曾出现非有限值。固定故障权重和构型后，JAX 和 PyTorch 通用路径也能复现异常更新。表中的 RTX 5060 Ti PyTorch 运行由 PyTorch 在 CUDA 上以种子 2347 生成初始权重。[训练不稳定性排查](minsr-training-instability.md)

## 功能边界

- Torch 保留 `Variational` 的批量求值和态组合、算符组合及可替换求解器。原来的 JAX 转换协议以及 NetKet/jVMC 适配留在 JAX 侧。主流程通过短测不代表所有教程、对称扇区或多设备配置均已验收。
- 历史 Flax ResNet1、未随本仓库发布的入口和数据，以及单步 Lanczos、零方差外推、能隙拟合、结构因子和关联比，不在这次移植的验收范围内。

[原 JAX 流程](../examples/run_pipeline.py) · [项目总览](project-overview.md) · [教程指南](tutorial-guide.md)
