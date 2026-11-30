# 方格自旋模型的神经量子态架构

## 体系与模型选择

这里比较固定耦合下的单态波函数。计算对象是 10 × 10 周期方格上的反铁磁 $J_1$–$J_2$ Heisenberg 模型，$J_1=1$、$J_2=0.5$，即 $g=J_2/J_1=0.5$。网络接收整张晶格的自旋构型 $\sigma$，返回一个实数波函数振幅 $\psi_\theta(\sigma)$。耦合常数用于构造哈密顿量。两个模型共用现有的 MinSR、第一和第二近邻交换采样器及局域能量实现。[训练与测量实现](../examples_torch/workflows.py) · [模型与能量约定](reproduction-results.md)

| 架构 | 主干 | 参数量 | 轨道大小 |
| --- | --- | ---: | ---: |
| `--architecture ressum` | 16 层周期卷积，16 通道，3 × 3 卷积核 | 34,944 | 16 |
| `--architecture conv-transformer` | 同规格周期卷积，中间插入一个 4 头注意力块 | 37,568 | 16 |
| `--architecture transformer` | 逐格点线性嵌入，4 个 Transformer 块，32 通道，每块 4 头 | 34,576 | 2 |

参数量按 10 × 10 方格统计，仅计可训练参数。轨道大小指对称训练和测量时，每个构型展开后的前向输入数。表中的 ResSum 是参数量相近的对照，运行时显式传入 `--depth 16 --channels 16`。另外两行使用各自的默认网络。两种 Transformer 均要求预先建立二维周期方格，且要求实参数和实振幅。命令行管线使用偶数边长，通道数须能被注意力头数整除。[网络实现](../quantax_torch/nn/transformer.py) · [管线配置](../examples_torch/run_pipeline.py)

## 从 ResNet 到 Transformer

### ResNet1、ResNet2 与 ResSum

ResNet 是带残差连接的一类网络。残差块计算 $x+F(x)$，其中 $F$ 用卷积更新特征，$x$ 直接传到块的输出。MinSR 论文中的 ResNet1 和 ResNet2 每块都有两层卷积。ResNet1 在卷积分支内使用层归一化，最后对激活后的特征取乘积。ResNet2 去掉块内的层归一化，最后对激活后的格点和通道特征求和，也可以在格点求和时加入动量相位。[MinSR 论文的 Neural quantum states 一节](Chen-2024-MinSR/paper.pdf)

仓库中的 `ResSum` 对应 ResNet2。输入构型先重排成晶格，再依次经过周期卷积残差块。每块对残差支路的输入做缩放，用两层周期卷积和 ReLU 更新特征。最后再缩放、激活和聚合。在本文的零动量配置下，代码对通道和格点取平均，和直接求和只差一个固定的整体因子。残差中的加法保留整张特征图，末端的平均把特征图变成单个振幅。固定卷积核在各位置共享，远处构型的信息可以经多层卷积传到当前格点。[ResSum 源码](../quantax_torch/nn/sum_nets.py#L13) · [振幅聚合](../quantax_torch/nn/nqs_layers.py#L18)

### 自注意力复习

在 10 × 10 方格上，一张构型有 100 个上下自旋。每个格点的特征向量就是一个 token。纯 Transformer 先把单个自旋映射成一个向量，卷积 Transformer 则把卷积特征图上每个格点的向量当成 token。计算波函数振幅时，整张自旋构型已经给定，每个格点都可以读取其他格点，因此这两个实现都使用双向自注意力。[Transformer 原论文](https://arxiv.org/abs/1706.03762) · [模型实现](../quantax_torch/nn/transformer.py)

更新格点 $i$ 时，查询 $q_{h,i}$ 用来和各格点的键 $k_{h,j}$ 打分，值 $v_{h,j}$ 是实际参与加权的特征。对同一组输入 token，代码先做层归一化，再用三个线性投影得到 Q、K 和 V。第 $h$ 个头的计算为

$$
\ell_{h,ij}=\frac{q_{h,i}^{\mathsf T}k_{h,j}}{\sqrt{d_h}}+b_h(\Delta_{ij}),
\qquad
\Delta_{ij}=(r_i-r_j)\bmod L,
$$

$$
a_{h,ij}=\mathrm{softmax}_j(\ell_{h,ij}),
\qquad
y_{h,i}=\sum_j a_{h,ij}v_{h,j}.
$$

除以 $\sqrt{d_h}$ 可以控制点积分数的尺度，避免头的特征宽度 $d_h$ 增大时 softmax 容易饱和。对固定的 $i$，softmax 沿全部 $j$ 归一化，权重之和为 1。Q 和 K 由当前构型的特征生成，所以同一对格点的权重可以随自旋构型变化。位置偏置 $b_h$ 补充几何信息，例如第 9 列和第 0 列在 10 × 10 周期方格上隔着边界相邻。取模后的相对位移会把这对格点和具有相同有向位移的其他格点对映射到同一个偏置。[位置偏置与注意力计算](../quantax_torch/nn/transformer.py#L30)

多头注意力并行计算多组 $y_{h,i}$，拼接后投影回原来的通道数，并加回输入。随后，每个格点独立经过层归一化和共享的前馈网络，再做一次残差相加。前馈网络用两层线性变换和 GELU，通道宽度从 $C$ 扩到 $2C$ 再回到 $C$。注意力在格点之间混合特征，前馈网络在每个格点内部混合通道。[Transformer 块](../quantax_torch/nn/transformer.py#L13)

### 仓库中的两种 Transformer

```mermaid
flowchart LR
    input["自旋构型"]
    output["激活并聚合为振幅"]
    input --> res["ResSum：8 个卷积残差块"] --> output
    input --> conv["前 4 个卷积残差块"] --> attn["1 个 Transformer 块"] --> conv2["后 4 个卷积残差块"] --> output
    input --> embed["逐格点线性嵌入"] --> pure["4 个 Transformer 块"] --> output
```

**卷积 Transformer。** 默认的 16 层卷积由 8 个残差块组成。第 4 个块的输出从 `[B, C, L, L]` 转成 `[B, L*L, C]`，其中 $B$ 是批量大小。默认每个 token 有 16 个通道，4 个头各用 4 维。注意力可以直接混合远处格点已经提取好的邻域特征。注意力块处理后恢复晶格形状，再交给后 4 个卷积块。每个头有一张按有向周期位移索引的偏置表，初始值为零。Chen、Naik 与 Heyl 的 CTWF 把卷积单元、全局注意力和卷积式前馈网络放在同一个块里，仓库这版的前馈网络采用逐点线性层，只在 ResSum 主干里插入一个注意力块。[卷积 Transformer 源码](../quantax_torch/nn/transformer.py#L65) · [CTWF 论文](https://arxiv.org/html/2503.10462v1)

**纯 Transformer。** 共享线性层把每个自旋 $\sigma_i\in\{-1,1\}$ 映射到 $C$ 维特征。默认有 4 个 Transformer 块、32 个通道和 4 个注意力头，每头 8 维，所有格点保留到最后一层。`--depth` 表示 Transformer 块数，`--channels` 表示 token 的特征宽度。第一层的内容特征来自单个格点，晶格几何由相对位置偏置提供。各头偏置用标准差为 0.1 的正态分布初始化，使网络从训练开始就能区分不同类的格点位移。[纯 Transformer 源码](../quantax_torch/nn/transformer.py#L93)

**振幅读出。** 两种 Transformer 和本文的 ResSum 配置都将末层特征缩放后逐元素应用 `SinhShift`，再对格点和通道取平均，得到可变号的实振幅。以 $z$ 表示缩放后的单个特征，默认激活为 $e^{\theta_0}(1+\sinh z)$。`Variational` 会随 MinSR 更新整体振幅尺度 $\theta_0$。`--no-use-sinh` 改用指数读出。[激活函数](../quantax_torch/nn/activation.py) · [变分态实现](../quantax_torch/state/variational.py)

## 对称性与计算成本

两个模型都用周期相对位移和全局平均，使振幅对晶格平移保持不变。纯 Transformer 还在每个注意力头中把旋转或镜像等价的位移绑定到同一个偏置。实现先将两个坐标差分别换算成周期最短距离，再对这两个距离排序。10 × 10 方格上，每个方向的距离有 0 到 5 共 6 种，排序后每个头共有 21 个偏置项。交换格点位置的同时，注意力矩阵按同样的规则重排。逐点层保持这一性质，全局平均后得到属于 $C_{4v}$ 的 $A_1$ 扇区的振幅。

普通训练通过交换采样保持总 $S^z=0$。卷积 Transformer 的普通阶段不投影点群和自旋反演，对称阶段和测量把 8 种点群操作与 2 种自旋反演操作组合成 16 个输入。纯 Transformer 在普通阶段已具备 $A_1$ 点群对称性，对称训练和测量只显式计算原构型及整体自旋翻转后的构型。两种模型的最终测量都针对同一个 $S^z=0$、自旋反演偶、点群 $A_1$ 扇区。[方格对称性](../quantax_torch/symmetry/common_symmetries.py) · [投影与批量设置](../examples_torch/workflows.py)

一次密集注意力在每个头中计算 $N^2$ 个格点对，其中 $N=L^2$。按轨道展开后的输入数会同时影响采样、局域能量和导数计算。纯 Transformer 每个构型的投影输入从 16 个降到 2 个，整步加速还取决于注意力层数、每批输入数、计算局域能量时的交换构型数，以及 MinSR 求解所占的时间。

## 运行与检查点

准备好环境后，从仓库根目录任选一条命令。两条命令都使用 $g=0.5$，当前默认依次运行 4000 步普通训练、2000 步对称训练和 100 轮测量，每步或每轮 1000 个样本。两种模型的权重均在 CPU 上生成后移到目标设备，初始化使用独立于采样的生成器。[PyTorch 安装说明](../README.md#python-311--pytorch-2100)

```bash
.venv/bin/python -m examples_torch.run_pipeline --architecture transformer --device cuda
.venv/bin/python -m examples_torch.run_pipeline --architecture conv-transformer --device cuda
```

训练默认以 `--reweight 1.0` 采样，并用重要性权重恢复按振幅模平方计算的期望。可在两个训练阶段统一改用 `--reweight 2.0`，直接按振幅模平方采样。固定权重测量使用 2.0。两阶段训练默认使用固定步长 0.001。减少 `--steps`、`--symm-steps` 和 `--measure-steps` 可以缩短短跑，初始热化由 `STAGES` 中各阶段的 `thermal_steps` 独立设置，`sweep_steps` 控制每步或每轮的交换提议数。[三阶段入口](../examples_torch/run_pipeline.py) · [训练默认值和诊断选项](pytorch-migration-plan.md#安装和运行)

| 参数 | 用途 |
| --- | --- |
| `--max-parallel` | 前向默认上限为 128 个轨道成员 |
| `--projected-forward-batch` | 可为对称训练和测量设置采样前向批量，仍受前向上限限制 |
| `--local-energy-forward-batch` | 单独设置局域能量前向批量，须包含完整轨道，且至多为前向上限 |
| `--jacobian-batch` | 每批求导的采样构型数。CPU 默认 2，CUDA 训练入口默认请求 1000，并受实际样本数限制 |

CUDA 上默认局域能量批量受 `--max-parallel` 限制，并按完整轨道向下取整。对于相同的 128 个轨道成员，卷积 Transformer 的对称阶段每批容纳 8 个构型，纯 Transformer 每批容纳 64 个。遇到显存不足时，先根据日志确认发生在局域能量还是雅可比计算，再调低对应批量。两种模型的前向、交换采样和局域能量使用通用 PyTorch 路径。MinSR 的中心化使用全部样本，实值导数块在构造 Gram 矩阵前提升到 float64，求解和乘以伴随雅可比也使用 float64。[CUDA 路径与日志](../examples_torch/workflows.py) · [MinSR 实现](../quantax_torch/optimizer/minsr.py)

对称训练和测量各自读取上一阶段的最终 `.pt` 权重。单独运行时传入相同的架构、深度、通道数、注意力头数、末层激活和晶格尺寸。卷积 Transformer 还需匹配卷积核大小。以下以默认的纯 Transformer 为例，`ordinary_checkpoint` 和 `symmetric_checkpoint` 分别指向对应的最终权重。

```bash
.venv/bin/python -m examples_torch.train_symm --architecture transformer --param-file "$ordinary_checkpoint"
.venv/bin/python -m examples_torch.measure --architecture transformer --param-file "$symmetric_checkpoint"
```

用 `--from-checkpoint` 可以在管线中跳过普通训练，从已有权重开始对称训练。`--initial-weights` 则从给定权重运行全部三个阶段。仓库自带的 `.eqx` 和测量预设 `--network-idx` 对应 ResSum。输出默认写在 `runs/<system>/<timestamp>/`，训练阶段生成日志、PDF 和权重，测量阶段生成 `measurement.log`、`measurement.csv` 和 `summary.json`。控制台在每个阶段开始时打印日志路径。[对称训练入口](../examples_torch/train_symm.py) · [测量入口](../examples_torch/measure.py)

## 验收与架构对照

下面的固定输入检查在 4 × 4 周期方格上验证平移和投影、检查点重载、局域能量以及 MinSR 分块雅可比，并检查更新有限且确实改变参数。纯 Transformer 还比较了内置点群对称性加两项自旋反演求值，与显式展开 16 个版本所得的振幅。[检查脚本](../scripts/check_torch.py)

```bash
OMP_NUM_THREADS=2 .venv/bin/python -m scripts.check_torch --transformer
OMP_NUM_THREADS=2 .venv/bin/python -m scripts.check_torch --pure-transformer
```

两种模型均通过 10 × 10 CUDA 三阶段短跑，每阶段使用 16 个样本，完成 2 步普通训练、2 步对称训练和 3 轮固定权重测量。每个阶段使用 4 次热化提议和每步或每轮 2 次交换提议。检查点能跨阶段加载，能量与中心方差均为有限值。这些短跑用于验证运行流程，架构精度和长时间训练稳定性需要单独评估。

比较架构时，可以从表中的三个近似等参数量配置开始。统一哈密顿量、最终测量扇区、采样指数、测量协议和种子集合，报告相同总 GPU 时间下独立测量的每格点能量、统计误差和中心方差。用分项计时记录采样、局域能量和 MinSR 的耗时，才能看出少做点群投影节省的时间占完整流程的多少。纯 Transformer 从普通训练起就限定在 $A_1$ 扇区，记录这个差异有助于解释训练轨迹。[训练分项基准](../scripts/benchmark_torch_training.py)

测量摘要中的 `energy_per_site` 使用仓库的 Pauli 矩阵约定，`variance` 是总能量的中心方差。与自旋算符口径的论文数据比较时，每格点能量除以 4，总能量方差除以 16。若文献报告每格点方差，还需按其归一化定义换算。方差和测量均值的统计误差应分别报告。[复现结果与论文口径](reproduction-results.md)

## 次近邻以外的耦合与关联

在方格上，$(1,0)$、$(1,1)$ 和 $(2,0)$ 分别是第一、第二和第三近邻的代表位移。一个 3 × 3 卷积层能直接读取前两种位移，堆叠两层也能传递第三近邻的信息。全局注意力每层都可以直接混合任意一对格点。若只增加 $J_3$，现有的深层 ResSum 和覆盖第三近邻的大核卷积都可作为对照。若多个距离上的耦合都重要，例如交换强度随距离按幂律衰减，全局注意力提供了更短的信息路径，同时每头每层都要计算 $N^2$ 个格点对。[CTWF 对长程模型的讨论](https://arxiv.org/html/2503.10462v1)

- **物理耦合 $J_{ij}$。** 哈密顿量用它指定哪些键参与交换，以及交换有多强。当前管线只给第一和第二近邻传入 $J_1$ 和 $J_2$。研究显式第三近邻交换时，要给哈密顿量加入 $J_3$。[哈密顿量入口](../examples_torch/workflows.py#L69) · [Heisenberg 算符](../quantax_torch/operator/common_operators.py#L285)
- **自旋关联 $C(\mathbf r)=\langle\mathbf S_i\cdot\mathbf S_{i+\mathbf r}\rangle$。** 它由训练后的量子态决定。即使哈密顿量中的交换只到次近邻，也可以在 $g=0.5$ 测第三近邻及更远的关联。比较横向关联时，应和能量一样标明使用的自旋归一化，并将 Marshall 基底中的观测量变换回对应的物理口径。[模型与能量约定](reproduction-results.md)
- **注意力权重 $a_{h,ij}$。** 它由当前输入构型、层和注意力头决定，用来混合网络内部的向量。热图可以显示网络从哪里读取特征。要判断物理关联的误差，应直接测 $C(\mathbf r)$。

### 已有研究

下表只列与当前问题最接近的算例，区分研究中显式写入哈密顿量的耦合范围。此前的完整笔记还包括迁移学习和多态变分。[子空间预训练的文献笔记](nqs-subspace-pretraining.md#已有工作)

| 工作 | 网络 | 耦合范围 |
| --- | --- | --- |
| [MinSR 原论文](Chen-2024-MinSR/paper.pdf) | ResNet1 和 ResNet2 | 方格基态对照到 $J_2$ |
| [Rende 等的 Deep ViT](https://arxiv.org/html/2310.05715) | 使用相对位置决定权重的 factored attention | 方格基态对照到 $J_2$ |
| [Chen 等的 CTWF](https://arxiv.org/html/2503.10462v1) | 周期卷积结合全局自注意力 | 方格基态对照到 $J_2$，另有近邻 Ising 淬火 |
| [Rende 等的 FNQS](https://arxiv.org/html/2502.09488) | 接收耦合参数的条件 ViT | 二维方格 $J_1$–$J_2$–$J_3$ |
| [Lange 等的混合训练](https://doi.org/10.22331/q-2025-03-26-1675) | 分块 Transformer 和量子模拟器数据 | 二维偶极 XY 长程耦合 |
| [Roca-Jerat 等](https://arxiv.org/abs/2407.04773) | ViT 波函数 | 一维长程横场 Ising |

显式第三近邻和长程耦合已有 Transformer 波函数先例。FNQS 的重点是跨耦合复用，Lange 等关注结合实验数据的训练，CTWF 的 CNN 与注意力架构对照则在 $J_1$–$J_2$ 基准上进行。当前可以检验的问题是，在同一套 MinSR、振幅读出和计算预算下，随构型变化的全局注意力能否比深层周期卷积更准确地恢复远距离自旋关联。

先保持 $g=0.5$，用相同的最终对称扇区比较 ResSum、`ConvTransformer` 和纯 `Transformer`，一起报告能量、按位移壳层分组的自旋关联和整步耗时。ResSum 与 `ConvTransformer` 的卷积主干和读出相同，可先用这组对照看插入注意力块的效果。进一步可以限制同一个注意力块直接访问的距离，检验一层内读取远处格点的作用。若再加入只由相对位置决定权重的全局混合，还能检验权重随构型变化是否带来额外收益。
