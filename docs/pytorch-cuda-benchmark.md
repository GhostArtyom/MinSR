# PyTorch CUDA 批量实测与选择

## RTX 4090 实测

### 10,000 样本的三种 ResNet 与 Ozaki Gram

**采样与局域能量。** 采样跳过同向自旋交换的波函数求值，局域能量分批计算相连构型的振幅。周期卷积省去显式填充，CUDA Graph 减少内核启动开销。对照双方均采用这些前向优化。默认 4096 个输入/批，对称投影将一个构型展开为 16 个输入。30 × 64 测量改用 8192 输入/批后整轮慢约 1.0%。[前向复测](../runs/benchmarks/4090-resnet-ieee-forward.JbOtGQ/) · [1,000 样本批量对照](../runs/benchmarks/j1j2_square_10x10_J1-1_J2-0.5/20261128_235659_paired_batches/summary.json) · [样本数与分项](../runs/benchmarks/torch-samples-stage-cost.oyKczT/)

**Gram。** 三种尺寸的训练均使用 cuBLAS 13.11 的逐块 Ozaki FP64 `DSYRK` 累加下三角，再补齐矩阵。相对原生 GEMM，Gram 构造耗时下降 55.8%–82.7%，完整 `eigh` 仍约 4.4–4.8 秒。固定构型和右端时，Gram 相对差最高为 $1.04\times10^{-15}$，更新相对差最高为 $6.09\times10^{-5}$，乘步长后的分量最大绝对差为 $9.21\times10^{-8}$。[三规格原始计时与误差](../runs/benchmarks/4090-resnet-10000-ozaki.dlTcAe/)

**雅可比分块。** 16 × 16、16 × 32 和 30 × 64 的完整 FP32 雅可比约占 1.30、5.18 和 39.9 GiB。两种小模型显存足够时保留整份 GPU 缓存。分块试测中，16 × 16 普通训练持平，16 × 32 普通训练快约 1.3 秒，两种对称训练均因重算导数而变慢。30 × 64 普通训练启用 GPU 分块后，固定输入的三次 MinSR 用时 15.53–16.12 秒。对称训练的同输入复测自动选择每次最多生成 53,686 列，将 FP32 雅可比缓冲从 8.25 降到 2 GiB，MinSR 中位耗时从主机缓存的 83.99 降到 69.88 秒。复测的 Gram 逐元素一致，可训练参数的更新相对差为 $2.97\times10^{-12}$。[小模型](../runs/benchmarks/4090-small-resnet-jacobian-timing.gEazf6/) · [30 × 64 普通](../runs/.tmp/jacobian-startup.eHo30h/4090-release-ordinary.log) · [30 × 64 对称](../runs/benchmarks/4090-resnet-jacobian-sliced.hPwhGh/run-console.log)

三种 ResNet 在 WSL 2 / PyTorch `2.10.0+cu128` 上加载论文权重，使用 10 × 10 周期方格和 10,000 样本。训练每步 200 次交换提议、步长 0.001，固定权重测量每轮 1,000 次提议。表中耗时按秒/步或秒/轮计，括号内为耗时变化。「雅可比分块」列用 Ozaki 的实测 MinSR 加上采样和局域能量耗时估算整步。两种小模型列整份 GPU 缓存的原耗时，30 × 64 列主机缓存与 GPU 分块的对照。30 × 64 普通训练的雅可比对照用 500 个样本/批，其余对照用 1,000。

| 规格 | 阶段 | 雅可比分块 | 采样 / 局域能量 | Gram 原生 → Ozaki | 整步原生 → Ozaki / 测量整轮 |
| --- | --- | ---: | ---: | ---: | ---: |
| 16 × 16 | 普通训练 | 7.07 | 0.65 / 1.50 | 3.30 → 1.46 (55.8%) | 11.42 → 9.31 (18.5%) |
| 16 × 16 | 对称训练 | 32.99 | 9.94 / 17.43 | 3.25 → 1.15 (64.5%) | 37.07 → 34.84 (6.0%) |
| 16 × 16 | 测量 | — | 50.40 / 17.73 | — | 68.13 |
| 16 × 32 | 普通训练 | 11.73 | 1.30 / 2.65 | 12.26 → 2.12 (82.7%) | 22.47 → 12.25 (45.5%) |
| 16 × 32 | 对称训练 | 73.67 | 20.70 / 40.43 | 12.35 → 2.16 (82.5%) | 82.13 → 71.83 (12.5%) |
| 16 × 32 | 测量 | — | 104.95 / 41.60 | — | 146.55 |
| 30 × 64 | 普通训练 | 100.39 → 36.21 (63.9%) | 6.26 / 12.31 | 95.23 → 18.00 (81.1%) | 225.01 → 147.65 (34.4%) |
| 30 × 64 | 对称训练 | 381.19 → 367.08 (3.7%) | 100.06 / 197.14 | 95.31 → 18.09 (81.0%) | 504.11 → 426.74 (15.3%) |
| 30 × 64 | 测量 | — | 487.90 / 197.60 | — | 685.50 |

## RTX 4070 Ti 实测

**批量调整。** 普通训练对 1,000 个样本整批求导，局域能量每批用 512 个输入。对称训练将求导和局域能量批量分别设为 125 和 4,096。固定权重测量把局域能量批量从 2,048 提到 4,096，每轮耗时缩短约 4.7%。

WSL 2 上的 ResNet 30 × 64，10 × 10 周期方格，$J_1=1$、$J_2=0.5$，1,000 样本。表中为完整训练步或测量轮的中位耗时，单位为秒。两个批量依次是每批求导的样本数和局域能量前向的输入数。对称训练和测量的前向输入按展开后的轨道成员计数。配置和耗时来自当时的批量调优记录。[矩阵测试摘要](../runs/benchmarks/j1j2_square_10x10_J1-1_J2-0.5/20261125_014814_3064.HBU5GG/j1j2_square_10x10_J1-1_J2-0.5/20261125_014816/summary.json)

| 阶段 | 验证配置 | 耗时 | 对照配置 | 对照耗时 |
| --- | ---: | ---: | ---: | ---: |
| 普通训练 | 1,000 / 512 | 11.73 | 1,000 / 1,024 | 14.12 |
| 对称训练 | 125 / 4,096 | 91.93 | 32 / 2,048 | 118.34 |
| 测量 | — / 4,096 | 143.81 | — / 2,048 | 150.95 |

- **普通训练。** 固定权重和构型时，1,000 样本整批求导的 MinSR 耗时为 6.67 秒/步，拆成两批为 9.30 秒/步。局域能量批量 512 和 1,024 的复测互有快慢，PyTorch 张量峰值均为 10.09 GiB，Windows 记录到约 3.4–3.7 GiB 的共享 GPU 内存。普通训练沿用 1,000 / 512 的验证配置。[整批与拆批](../runs/benchmarks/j1j2_square_10x10_J1-1_J2-0.5/20261125_143944_paired_cuda.odFLOj/auto-ordinary-1000.jsonl) · [完整步复测](../runs/benchmarks/j1j2_square_10x10_J1-1_J2-0.5/20261125_143944_paired_cuda.odFLOj/benchmark.log) · [Windows 显存采样](../runs/benchmarks/j1j2_square_10x10_J1-1_J2-0.5/20261125_143944_paired_cuda.odFLOj/windows-gpu-memory.jsonl)
- **对称训练。** 固定构型复测时，雅可比批量 32 的 MinSR 耗时为 9.65–10.59 秒/步，125 为 10.68–15.49 秒/步。只调整局域能量批量时，4,096 比 2,048 快约 0.6%–1.2%。表中的完整步对照同时改了两个批量，32 / 4,096 的证据来自分项短测。[雅可比分项](../runs/benchmarks/j1j2_square_10x10_J1-1_J2-0.5/20261125_143944_paired_cuda.odFLOj/symmetric-components.jsonl) · [局域能量分项](../runs/benchmarks/j1j2_square_10x10_J1-1_J2-0.5/20261125_143944_paired_cuda.odFLOj/symmetric-resume.jsonl)
- **测量。** 局域能量批量 4,096 比 2,048 每轮快 4.7%，PyTorch 张量峰值由 271 增至 522 MiB。单独把采样前向批量由 1,024 增到 2,048，提速落在短测波动内。[批量对照](../runs/benchmarks/j1j2_square_10x10_J1-1_J2-0.5/20261125_014814_3064.HBU5GG/j1j2_square_10x10_J1-1_J2-0.5/20261125_014816/summary.json)
- **矩阵后端。** 当时的对称训练复测中，原生分块 GEMM 的完整 MinSR 用 12.68–14.26 秒/步，cuBLAS SYRK 用 16.94–20.69 秒/步。完整特征分解只用约 33 毫秒，沿用 PyTorch 默认分派。[矩阵短测](../runs/benchmarks/j1j2_square_10x10_J1-1_J2-0.5/20261125_014814_3064.HBU5GG/j1j2_square_10x10_J1-1_J2-0.5/20261125_014816/summary.json) · [完整 MinSR 复测](../runs/benchmarks/j1j2_square_10x10_J1-1_J2-0.5/20261125_143944_paired_cuda.odFLOj/symmetric-resume.jsonl)

## RTX 5060 Ti 实测

以下基准使用 10 × 10 周期方格和 ResNet 16 × 16。10,000 样本的单步短测每步做 200 次交换提议，雅可比批量为 512，普通/对称前向批量为 4,096/2,048。普通训练的整步用时 31.91 秒，其中 MinSR 占 26.37 秒。对称训练的整步用时 115.99 秒，其中采样和局域能量分别占 29.21 和 57.85 秒。[普通短测](../runs/benchmarks/j1j2_square_10x10_J1-1_J2-0.5/20261208_133814_5060ti_minsr.GakQWx/ordinary-512.log) · [对称短测](../runs/benchmarks/j1j2_square_10x10_J1-1_J2-0.5/20261208_133814_5060ti_minsr.GakQWx/symmetric-512.log)

### Ozaki 在训练和测量中的适用范围

**Gram 构造。** 将原生 GEMM 改为逐块 Ozaki FP64 `DSYRK`，每个雅可比块只累加 Gram 的下三角，全部累加后再补齐。完整 `eigh` 和伴随乘法沿用 PyTorch。1,000、5,000 和 10,000 样本的 Gram 构造耗时分别缩短 77.8%–82.7%、89.3%–91.2% 和 91.0%–92.6%。[Ozaki 原理](implementation-improvements.md#ozaki-矩阵乘法)

表中为原生 Gram → Ozaki 的整步耗时，单位为秒/步。括号内是右侧耗时相对同一行 ResNet 使用原生 Gram 的变化。`a1 v1` 只内置 $A_1$，`both v1` 同时内置 $A_1$ 和自旋反演。每组固定权重和导数。[18 组分项与精度](../runs/benchmarks/5060ti-gram-stage-matrix.ajtoXa/report.md)

| 样本数 | 阶段 | ResNet | `a1 v1` | `both v1` |
| ---: | --- | ---: | ---: | ---: |
| 1,000 | 普通 | 0.831 → 0.691 (-16.8%) | 2.489 → 2.438 (+193.3%) | 2.389 → 2.338 (+181.3%) |
| 1,000 | 对称 | 8.423 → 8.282 (-1.7%) | 3.860 → 3.809 (-54.8%) | 2.262 → 2.212 (-73.7%) |
| 5,000 | 普通 | 8.568 → 5.772 (-32.6%) | 13.380 → 12.279 (+43.3%) | 12.791 → 11.702 (+36.6%) |
| 5,000 | 对称 | 46.717 → 43.903 (-6.0%) | 20.954 → 19.846 (-57.5%) | 12.238 → 11.132 (-76.2%) |
| 10,000 | 普通 | 33.945 → 23.366 (-31.2%) | 38.759 → 34.541 (+1.8%) | 37.593 → 33.419 (-1.5%) |
| 10,000 | 对称 | 110.189 → 99.632 (-9.6%) | 54.187 → 49.995 (-54.6%) | 36.289 → 32.116 (-70.9%) |

- **Gram。** ResNet 的 10,000 样本后端测试中，逐块 Ozaki `DSYRK` 比原生 Gram 快 12.4–13.1 倍，比逐块 Ozaki GEMM 和先合并雅可比再做 SYRK 都快。逐块与合并的张量分配峰值分别为 4.11 和 6.72 GiB。四批固定输入复测中，Gram 用 0.83–0.87 秒，完整求解后的参数更新相对差最高为 $3.23\times10^{-8}$。[后端对照](../runs/benchmarks/j1j2_square_10x10_J1-1_J2-0.5/20261208_133814_5060ti_minsr.GakQWx/ozaki-gemm-paired.log) · [普通复测](../runs/benchmarks/5060ti-native-resnet-gram-audit.kVZSJL/replay-ordinary-fixed.jsonl) · [对称复测](../runs/benchmarks/5060ti-native-resnet-gram-audit.kVZSJL/replay-symmetric-fixed.jsonl)
- **求解与伴随乘法。** 训练沿用完整 `eigh`。10,000 样本的 Lanczos 单批测试中，普通 2048 维和对称 1536 维分别用 6.47 和 4.53 秒，更新相对差约为 0.08%，逐元素检查未通过。用同滤波复数 LU 多批复核时，2000 和 2048 维在对称阶段各通过 3/3 批，在普通阶段各通过 2/3 批。另两批早期普通权重以 2000 和 2048 维求解均超差，2560 维均通过。固定相同特征分解结果时，PyTorch 的特征向量乘法、雅可比伴随乘法和更新组装合计 6.86 毫秒，强制 Ozaki Eager 用 193.39 毫秒。[求解器对照](../runs/benchmarks/j1j2_square_10x10_J1-1_J2-0.5/20261208_133814_5060ti_minsr.GakQWx/solver-audit.log) · [普通多批](../runs/benchmarks/j1j2_square_10x10_J1-1_J2-0.5/20261208_133814_5060ti_minsr.GakQWx/lanczos-dimensions-ordinary.log) · [对称多批](../runs/benchmarks/j1j2_square_10x10_J1-1_J2-0.5/20261208_133814_5060ti_minsr.GakQWx/lanczos-dimensions-symmetric.log) · [早期权重](../runs/benchmarks/j1j2_square_10x10_J1-1_J2-0.5/20261208_133814_5060ti_minsr.GakQWx/lanczos-dimensions-early-recheck.log) · [矩阵向量乘法](../runs/benchmarks/5060ti-ozaki-pipeline.zzFDF7/symmetric-both-10000.jsonl)
- **卷积与测量。** 单层 16 通道卷积用 1,000 个输入时，周期卷积和 cuDNN 分别用 0.087 和 0.236 毫秒，显式展开后做 FP32 GEMM 和升为 FP64 做 Ozaki GEMM 分别用 11.60 和 23.32 毫秒。固定权重测量只用采样、局域能量和观测量归约。切换 Ozaki 句柄模式时，局域能量均用 1.35–1.36 秒，每格点能量和中心方差一致。[卷积对照](../runs/benchmarks/5060ti-ozaki-pipeline.zzFDF7/fp32-convolution.jsonl) · [固定构型测量](../runs/benchmarks/5060ti-ozaki-pipeline.zzFDF7/measure-both-1000.jsonl)

### 交换提议数与相关性

从同一个对称检查点出发，用 512 条链和采样指数 1。自旋重叠和观测量相关均按同一条链的起点与末点计算。交错磁化为 $m_s=N^{-1}\sum_{x,y}(-1)^{x+y}\sigma_{x,y}$。[原始记录](../runs/benchmarks/j1j2_square_10x10_J1-1_J2-0.5/20261208_133814_5060ti_minsr.GakQWx/exchange-spacing.log)

| 交换提议数 | 平均自旋重叠 | 局域能量相关 | 交错磁化平方相关 |
| ---: | ---: | ---: | ---: |
| 50 | 0.592 | 0.062 | 0.520 |
| 100 | 0.358 | 0.007 | 0.215 |
| 200 | 0.134 | -0.008 | -0.011 |
| 400 | 0.019 | 0.098 | 0.097 |

200 次时，交错磁化平方相关的 95% 自助抽样区间为 -0.087 至 0.072。各档重加权有效样本数约为 4–23，两批独立热化后的更新方向余弦只有 0.03。现有样本量只能判断相关性的大致量级，训练效率仍需通过多批更新或完整训练对照判断。[相关区间和更新对照](../runs/benchmarks/j1j2_square_10x10_J1-1_J2-0.5/20261208_133814_5060ti_minsr.GakQWx/exchange-spacing.log)

### 内置对称性的分项耗时

**网络改动。** 三个 v2 实验结构均保留完整卷积核。`spin v2` 用相邻自旋的乘积作输入，构型全局翻转时输入保持相同。`a1 v2` 让 8 个旋转/镜像方向共用同一套卷积核，最后平均有符号振幅。`both v2` 同时采用这两项改动。[网络结构](pytorch-migration-plan.md#resnet-内置对称性)

短测用 1,000 样本，种子 2347，固定步长 0.001，每步 200 次提议，用逐块 Ozaki FP64 `DSYRK` 和完整 `eigh`。雅可比和局域能量的批量分别为 1,000 样本和 4,096 个展开方向。各阶段从随机权重开始，预热 2 步后取 5 步中位数，单位为秒/步。[逐步日志](../runs/benchmarks/5060ti-resnet-symmetry-v2.8Epeg1/)

| 模式 | 阶段 | 每个构型的方向数 | 参数量 | 采样 | 局域能量 | MinSR | 整步 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `spin v2` | 普通 | 1 | 35,088 | 0.410 | 0.368 | 0.102 | 0.880 |
| `spin v2` | 对称 | 8 | 35,088 | 1.635 | 2.670 | 0.267 | 4.574 |
| `a1 v2` | 普通 | 8 | 34,944 | 1.512 | 2.475 | 0.241 | 4.229 |
| `a1 v2` | 对称 | 16 | 34,944 | 2.865 | 4.934 | 0.420 | 8.203 |
| `both v2` | 普通 | 8 | 35,088 | 1.602 | 2.605 | 0.240 | 4.467 |
| `both v2` | 对称 | 8 | 35,088 | 1.642 | 2.665 | 0.265 | 4.563 |

对称阶段，`a1 v2` 的 16 个方向来自 8 个空间变换和正反自旋，`spin v2` 与 `both v2` 各处理 8 个方向。长训与固定权重能量、方差见复现结果。`a1 v1` 和 `both v1` 的短训与固定权重测量可在基准归档查看。[完整训练与测量](reproduction-results.md#已完成的复现) · [100 步对照](../runs/benchmarks/5060ti-resnet-reference-config.SusdKj/run-console.log)

10,000 样本的 `a1 v1` 和 `both v1` 对照中，在 GPU 上生成交换构型并复用前向计算图，采样耗时缩短 2.2%–6.4%。普通训练的局域能量耗时在 `a1 v1` 下由 11.66 降至 10.47 秒/步，`both v1` 下由 11.09 降至 9.82 秒/步。固定输入的参数更新相对差低于 $1.3\times10^{-9}$，逐元素检查通过。替换卷积原型造成的更新相对差为 0.13% 和 0.53%，因此继续用 cuDNN。[采样与局域能量](../runs/benchmarks/5060ti-resnet-replay-precision.dgfHES/) · [更新方向对照](../runs/benchmarks/5060ti-resnet-replay-precision.dgfHES/update-directions.jsonl)

## 逐步记录

- **PyTorch 张量和缓存。** `allocated_peak_bytes` 是每步的张量分配峰值，`reserved_peak_bytes` 是分配器的预留峰值，含暂未使用的缓存块。日志还记录每步开始时的已分配量和预留量，便于区分起始占用和步内增长。CUDA 库直接申请的工作区可能超出这两项统计的范围。 [PyTorch CUDA 内存统计](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)
- **CUDA 驱动与 Windows 宿主。** 每步记录驱动报告的总容量，以及步首和步末的空闲显存。WSL 下还可采样宿主适配器和 `vmwp` 的专用/共享内存。按适配器标识匹配，并用 Unix 时间戳对齐两份日志。Python 步日志用纳秒，宿主采样用毫秒。整卡占用应读适配器计数，间隔采样可能错过短时峰值。
- **性能与执行路径。** 同步后记录采样、局域能量、MinSR、状态更新和总耗时。矩阵测试标记回退，单组测试记录实际批量，两种模式都记录导数缓存类型。日志保留预热步，稳态统计使用预热结束后的数据。矩阵测试将每步的内存和分项时间写入 `summary.json`，单组测试在终端逐行输出 JSON。 [矩阵测试](../scripts/_benchmark_torch_matrix.py) · [单组测试](../scripts/benchmark_torch_training.py)

在 WSL 的独立终端运行宿主采样器，结束测试后停止采样。Linux 原生 CUDA 运行可直接使用 benchmark 自身的分配和驱动统计。 [宿主采样脚本](../scripts/monitor_windows_gpu_memory.py)

```bash
retest_dir=runs/benchmarks/ordinary-retest
mkdir -p "$retest_dir"
.venv/bin/python -m scripts.monitor_windows_gpu_memory --interval-seconds 5 \
  > "$retest_dir/windows-gpu-memory.jsonl"
```

## 用少量复测选择参数

1. **每次只改一个批量。** 普通训练先固定雅可比为 1000，比较前向 512 和 1024。对称训练先固定前向 4096，比较雅可比 32 和 125，观察 MinSR 分项。选定雅可比候选后，再固定它比较前向 2048 和 4096，观察局域能量分项。新设备使用同一方法，以缓存或显存估算给出的值及其邻近档作为候选。普通训练的整批候选需要单独考虑其显存路径。
2. **交替短测并复用设置。** 使用相同的检查点或初始化方式、随机种子、总样本数、对称性和采样步数，按 A、B、B、A 的顺序分别启动。每轮可预热 2 步，再计时 5 步。比较两对相邻运行的分项中位数，结合逐步耗时判断换序后结果是否一致。若一组出现回退，或两组的宿主显存起始占用相差明显，应成对重测，以区分参数差异与运行环境变化。
3. **用完整步验证并记录选择。** 分项短测稳定后，按完整步的稳态耗时选档，并记录较慢步的耗时、张量分配峰值、预留峰值和宿主共享内存。如果两档耗时差落在复测波动内，优先选显存余量更大的配置。换设备或网络时可参考相近配置，计时复核只测仍有竞争力的档位。

普通训练的示例各组使用新进程，固定雅可比批量和种子。对称训练的单组复测可加 `--symmetric --param-file params/square10x10_3064.eqx`，并为各组传入对应批量。

```bash
retest_dir=runs/benchmarks/ordinary-retest
mkdir -p "$retest_dir"
trial=0
for batch in 512 1024 1024 512; do
    trial=$((trial + 1))
    .venv/bin/python -u -m scripts.benchmark_torch_training \
      --l 10 --j1 1 --j2 0.5 --depth 30 --channels 64 --nsamples 1000 \
      --seed 2347 --jacobian-batch 1000 --local-energy-forward-batch "$batch" \
      --warmup 2 --steps 5 --output-dir "$retest_dir" > "$retest_dir/$trial-$batch.jsonl"
done
```
