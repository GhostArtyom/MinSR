# MinSR 实现改进

## 数值一致性验证

PyTorch 优化沿用原版的 Heisenberg 算符、Metropolis 采样和 MinSR 更新公式。固定权重与构型的数值对照已通过。浮点运算顺序仍可能影响采样的接受判定，长期训练的能量和方差按统一容差验收。[完整验收结果](pytorch-migration-plan.md#完整验收结果)

## JAX 与 PyTorch 耗时对比

下表使用 10×10 方格、16 层、16 通道、3×3 卷积和 1000 个样本的完整运行。单步或单轮耗时取第 11 步或第 11 轮起的中位数，训练另排除绘图和存盘的步。总耗时为三阶段的实测耗时之和，含热化、训练绘图和存盘。JAX 基线来自启用设备端局域能量前的归档，PyTorch 版本为 `2.10.0+cu128`。[各阶段日志](reproduction-results.md#已完成的复现) · [各阶段实测与全流程估算](pipeline-runtime-estimates.md)

| 设备 | 实现 | 普通训练（秒/步） | 对称训练（秒/步） | 测量（秒/轮） | 总耗时 |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX 4070 Ti | JAX | 1.44 | 18.47 | 49.44 | 7.5 小时 |
| RTX 4070 Ti | PyTorch | 0.79 | 8.07 | 13.95 | 3.1 小时 |
| RTX 5060 Ti | JAX | 2.44 | 30.20 | 83.28 | 12.4 小时 |
| RTX 5060 Ti | PyTorch | 0.93 | 8.72 | 20.14 | 3.6 小时 |

## PyTorch 实现优化

| 环节 | 改动 |
| --- | --- |
| [交换采样](../quantax_torch/sampler/metropolis.py) | 用 CUDA Graph 重放交换提议。支持的普通训练、对称训练和测量在热化及采样时都在 GPU 上筛出异向自旋的提议，跳过同向交换的波函数求值。支持动态有效输入数的前向可捕获所有采样链，捕获时遇到显存分配失败则分组复用图，保留原随机数生成顺序。 |
| [局域能量](../quantax_torch/operator/common_operators.py) | 在设备上分块筛选有效交换，分批求波函数并累加。对称性路径按设备计时选择前向批量，复用整批的 CUDA Graph 和缓冲区，余下交换走即时计算。 |
| [卷积前向](../quantax_torch/nn/_periodic_cuda.py) | 普通训练采用 `channels_last` 存储布局。专用内核用 IEEE FP32 直接按周期坐标取值，省去显式填充，并在支持的层合并激活、残差加法或末端归约。64 通道的 3 × 3 卷积在各通道分块间复用周期坐标，覆盖局域能量和压缩采样。 |
| [局域能量末端归约](../quantax_torch/nn/_periodic_cuda.py) | 10 × 10 方格上的 16 通道 ResNet 对称局域能量把 1600 个特征分成三个有效区间。平移权重均为 1 且缩放后特征和指数偏移的绝对值均不超过 300 时，用一个 FP64 指数和倒数计算每项的双曲正弦，再在归约后乘公共指数。超出范围时使用原始的双指数公式和归约。 |
| [卷积反向](../quantax_torch/optimizer/_res_sum.py) | 对支持的 ResNet 块批量计算逐样本导数。训练示例直接采用支持的周期卷积反向，对称性专用反向直接归约同一样本的轨道成员。 |
| [MinSR 导数中心化与缓存](../quantax_torch/optimizer/minsr.py) | 支持的实值导数块用 [融合内核](../quantax_torch/optimizer/_cuda_center.py) 在 FP64 中心化、缩放并按需计算加权均值。训练首步按设备显存预算选定缓存。整组导数超预算时，使用外部投影的 ResNet 可用 [GPU 参数分块](../quantax_torch/optimizer/_device_jacobian.py) 每次只生成所需的参数列，求解后重算未保存的导数。 |
| [MinSR Gram 矩阵](../quantax_torch/optimizer/_cuda_gram.py) | CUDA 实值 ResNet 训练在找到兼容的本地 cuBLAS 库时，使用逐块 Ozaki FP64 `DSYRK` 累加下三角再补齐。原生路径可在当前设备计时比较全矩阵乘法、三角分块和 cuBLAS `SYRK`。大块 Ozaki 乘法在显存余量不足时回收 PyTorch 的空闲缓存，为 cuBLAS 腾出工作区。 |
| [MinSR 特征值求解](../quantax_torch/optimizer/solver.py) | 对大型 FP64 矩阵用归约检查有限值，省去同尺寸布尔掩码。可用显存偏低时，按需释放空闲的 CUDA 分配器缓存。训练可指定 cuSOLVER 或 MAGMA 后端偏好。 |

RTX 5060 Ti 上固定 16 × 16 权重和 10000 个样本，按基线、优化、优化、基线的顺序计时，对称局域能量及 MinSR 右端的平均耗时从 55.95 降到 51.92 秒/步，缩短 7.2%。右端和 MinSR 更新的相对范数差分别为 $3.88\times10^{-14}$ 和 $1.95\times10^{-10}$。对称训练第 135/136 步的故障快照重放后，两步的更新和全部 1000 个样本振幅均为有限值。[固定样本计时](../runs/benchmarks/torch-5060ti-symm-speed.ZzDxJn/production.jsonl) · [故障快照重放](../runs/benchmarks/torch-5060ti-symm-speed.ZzDxJn/snapshots.jsonl)

专用 CUDA 内核按网络形状和 Triton 的设备及运行环境要求启用。周期卷积反向也会在 Triton 编译失败时回退。训练日志在同一行记录导数后端、缓存和每批样本数。Gram 日志记录实际调用的矩阵乘法后端。混用多个后端时，另列各雅可比块的列数和对应后端。[CUDA 开关](pytorch-migration-plan.md#cuda-开关)

只内置 $A_1$ 和两种都内置的 ResNet 可对采样的完整前向批次重放 CUDA Graph，尾批沿用实际批量。两种配置也支持普通训练的局域能量图重放。整数 CUDA 内核在一次启动中完成交换构型的读取与更新，波函数仍按原来的 cuDNN 批量和精度计算。[采样实现](../quantax_torch/sampler/metropolis.py) · [局域能量实现](../quantax_torch/operator/common_operators.py)

`nsamples` 是采样链数。`max_parallel` 限制单次前向的输入数，按展开后的对称轨道成员计数。设置 `projected_forward_batch` 可在该上限内固定对称性前向批量。`jacobian_batch` 按求导的样本构型计数，中心化、Gram 矩阵和求解都使用全部样本。

直接调用 PyTorch MinSR 且未指定 `jacobian_batch` 时，先用 GPU 空闲显存和分配器可复用缓存估算预算，再按进程上限截断，并预留设备总显存的 10%。整批求导逐参数块产出导数，按同时存在的激活、当前块的工作区和可能累积的导数缓存估算。整批预算不足时，按拆批模型选择起始批量。有至少两个样本时，底层估算的起始批量至少为 2。PyTorch CUDA 训练示例默认采用 1000 个样本/批。计划的 GPU 缓存遇到显存不足时，使用原样本优先在显存内重算、分块和缩批，必要时把求导批量降至一个样本。`--no-host-jacobian-cache` 禁止最终转用主机雅可比缓存。[PyTorch MinSR 实现](../quantax_torch/optimizer/minsr.py) · [训练示例的默认批量与缓存规划](pytorch-migration-plan.md#cuda-resnet-批量默认值)

### ResNet 宽分块推理试验

[CUDA 周期卷积](../quantax_torch/nn/_periodic_cuda.py)在 10 × 10 格点、输入输出均为 64 通道、居中 3 × 3 卷积时，默认用查找表 (LUT) 计算邻居地址，每块处理 128 个输出位置。每张卡缓存 900 字节的有符号整数偏移，权重和激活不做量化，仍以 IEEE FP32 累加。其他形状保留原路径。若未预热就开始 CUDA Graph 捕获，表尚未建立时沿用原路径。

启动进程前设置 `MINSR_LUT_CONV=1` 可让 16 和 32 通道的同形状周期卷积也使用查表，保留原来的分块大小。设置 `MINSR_LUT_CONV=0` 可关闭查表。对 64 通道，显式设置 `MINSR_WIDE_CONV=1` 优先选择不查表的宽分块版本；两者均为 `0` 时使用原版。切换后重启进程，以免复用已有的 CUDA Graph。此设置不改变求导、MinSR 或采样规则。

64 通道的默认查表和宽分块按卷积形状选择，不绑定 GPU 型号。卷积内核每块处理的位置数与前向批量是两个独立参数。30 × 64 ResNet 的 1000 样本冻结对称训练短测同时调整采样和局域能量的前向批量，以下为原版卷积两项耗时中位数之和，单位为秒。

| GPU | 4096 首测 | 3200 | 4096 复测 |
|---|---:|---:|---:|
| RTX 4090 | 29.81 | 30.37 | 30.62 |
| RTX 5060 Ti | 113.35 | 100.73 | 112.93 |

4090 的 3200 落在两次 4096 结果之间；5060 Ti 的 3200 较快，但每组仅两步。该测试没有覆盖 10000 样本、查表宽分块和完整测量的组合，因此保留 4096 默认值，不按显卡型号硬编码批量。

### Ozaki 矩阵乘法

#### 4090 对称训练的显存压力

第 20 步后从检查点重新热化，同时启用下述两项限制。第 2–20 步平均耗时 859.55 秒，第 21–32 步平均耗时 352.58 秒，范围为 350.46–359.22 秒，仍使用 Ozaki FP64 DSYRK。恢复后同一虚拟机进程在该适配器的共享内存计数合计约 113 MiB。结果支持显存压力的解释，但两次内存快照不一定对应相同计算阶段，且同时更改了分块和分配上限，未单独验证换页。

30 × 64 ResNet 在 10000 样本对称训练中，首步耗时 414 秒，第 2–5 步增至 839–935 秒。Windows 的一次采样显示，4090 对应的虚拟机进程使用约 23.4 GiB 专用显存和 12.4 GiB 共享内存。该计数属于虚拟机进程，不是训练进程的换页计数，不能据此确认换页是唯一原因。此前约 350 秒/步的短测采用不同的分配上限和 Gram 分块，不能直接当作无上限配置的基准。

为复核这两个差异，可在启动 [PyTorch 训练](../examples_torch/workflows.py)前设置 `MINSR_SYMM_MEMORY_FRACTION=0.82` 和 `MINSR_SYMM_GRAM_COLUMNS=4096`。前者限制 PyTorch CUDA 分配器，并影响 Jacobian 缓存规划，不是整个进程的硬显存上限。后者将 [Ozaki FP64 Gram](../quantax_torch/optimizer/_cuda_gram.py) 按列拆分后累加，不改变采样规则或求解精度，但浮点求和次序可能不同。两项仅用于对称训练，默认不设置。应比较热化后连续多步和共享内存用量；同时调整两项无法区分各自贡献。

Ozaki 将一次高精度矩阵乘法拆成多次低精度矩阵乘法，再重构输出。Ozaki-I 将缩放后的操作数拆成定点分片，计算所需的分片乘积再按权重累加。Ozaki-II 用多个模数分别表示缩放后的整数，以 INT8 Tensor Core 计算各组乘积，再用中国剩余定理重构整数结果并恢复尺度。只要定点精度和模数范围足够，就能保留高精度结果所需的信息。输入缩放、数据转换、低精度乘法和输出重构都有成本，收益取决于矩阵形状和数值范围。[Ozaki-II 论文](https://arxiv.org/abs/2504.08009) · [NVIDIA cuBLAS 实现说明](https://developer.nvidia.com/blog/faster-scientific-simulations-with-new-fp64-algorithms-in-nvidia-cublas/)

算法可以用于不同的目标精度，hipBLASLt 的 Ozaki-II 支持 FP32 和 FP64。当前 RTX 5060 Ti 上验证的是 cuBLAS 13.11 的 FP64 定点仿真。cuBLAS 另有用于 FP32 的 BF16x9，它把每个 FP32 操作数拆成三个 BF16 分量再组合乘积。cuBLAS 的支持表只列出计算能力 10.0 和 10.3。5060 Ti 的计算能力为 12.0，实际请求该模式时仍执行原生 FP32 内核。[hipBLASLt 精度仿真](https://rocm.docs.amd.com/projects/hipBLASLt/en/develop/how-to/fp-emulation.html) · [cuBLAS 精度仿真](https://docs.nvidia.com/cuda/cublas/index.html#floating-point-emulation) · [内核记录](../runs/benchmarks/5060ti-ozaki-pipeline.zzFDF7/graph-dispatch.jsonl)

MinSR 的逐块 Gram 乘法复用每个雅可比块，生成大量样本对的点积。实数 Gram 矩阵对称，`DSYRK` 只累加下三角，最后补齐一次。完整特征分解后的投影和 $J^\mathsf{T}v$ 每次只乘一个向量，实测 Ozaki 的转换和重构在这类形状上明显增加耗时。[RTX 4090 三规格实测](pytorch-cuda-benchmark.md#10000-样本的三种-resnet-与-ozaki-gram) · [RTX 5060 Ti 分项实测](pytorch-cuda-benchmark.md#ozaki-在训练和测量中的适用范围)

### 局域能量的构型复用

一批 10,000 样本的对称训练中，2,227,668 个相连构型及其对称代表均无重复。3 × 3 周期卷积中，交换两处自旋会影响首层 12–14 个格点，在 10 × 10 方格上最迟到第 5 层即可覆盖全格点，局部重算的收益主要限于浅层。[相连构型统计](../runs/benchmarks/torch-symm-local-energy.dc3YNM/trained.jsonl) · [周期卷积与读出](pytorch-migration-plan.md#网络如何保证这些对称性)

## JAX：设备端局域能量

三个 JAX 训练和测量示例默认启用 `Heisenberg(device_local=True)`。通用路径在 CPU 上用 QuSpin 生成交换后的构型。启用设备端路径后，筛选可交换的键、生成构型、分批计算波函数振幅和累加贡献都在 JAX 当前设备上完成。用 GPU 运行时，这省去了每次计算局域能量时在 CPU 和 GPU 之间搬运构型的开销。设备端路径沿用原版的局域能量和 MinSR 更新公式，适用于符合条件的单设备 `Variational` 自旋态。[Heisenberg 实现](../quantax/operator/common_operators.py)

## JAX 导数分批

单 GPU 上的 JAX 对称训练在未指定 `jacobian_batch` 时，先按分配器余量估算导数批量，为完整 Gram 矩阵、特征分解和导数输出预留显存。导数执行遇到显存不足时可缩小批量，中心化和求解仍使用全部样本。若分配初始 Gram 矩阵时显存不足，直接报错，因为矩阵尺寸由总样本数决定。 [JAX MinSR 实现](../quantax/optimizer/minsr.py)

## 验证命令

[JAX 检查脚本](../scripts/check_jax.py) · [PyTorch 检查脚本](../scripts/check_torch.py)

```bash
JAX_PLATFORMS=cpu environments/py311-jax062/.venv/bin/python -m scripts.check_jax
JAX_PLATFORMS=cuda environments/py311-jax062/.venv/bin/python -m scripts.check_jax
```

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m scripts.check_torch --cuda-fast-paths
```
