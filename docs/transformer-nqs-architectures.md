# 方格自旋模型的神经量子态架构

## 体系与模型选择

计算对象是 10 × 10 周期方格上的反铁磁 $J_1$–$J_2$ Heisenberg 模型，$J_1=1$、$J_2=0.5$，即 $g=J_2/J_1=0.5$。三种网络都把整张晶格的自旋构型 $\sigma$ 映射为实数波函数振幅 $\psi_\theta(\sigma)$，并共用 MinSR、第一和第二近邻交换采样器及局域能量实现。[训练与测量实现](../examples_torch/workflows.py) · [模型与能量约定](reproduction-results.md)

以下三档按 ResNet2 的卷积层数和通道数命名。卷积一栏给出周期 3 × 3 卷积的层数与通道数，每两层组成一个残差块。注意力一栏给出 Transformer 块数与每块的头数，每块包含全局自注意力和宽度为 $2C$ 的逐点前馈，$C$ 是注意力输入的特征宽度。参数量只计可训练参数。[ResNet2 参照](reproduction-results.md) · [网络实现](../quantax_torch/nn/transformer.py)

| 参数档 | 网络 | 卷积层 × 通道 | 注意力块 × 头 | 注意力宽度 | 参数量 |
| --- | --- | ---: | ---: | ---: | ---: |
| 16 × 16 | ResSum | 16 × 16 | — | — | 34,944 |
| 16 × 16 | 卷积 Transformer | 16 × 16 | 1 × 4 | 16 | 37,568 |
| 16 × 16 | 纯 Transformer | — | 4 × 4 | 32 | 34,576 |
| 16 × 32 | ResSum | 16 × 32 | — | — | 139,008 |
| 16 × 32 | 卷积 Transformer | 16 × 32 | 2 × 4 | 32 | 156,896 |
| 16 × 32 | 纯 Transformer | — | 4 × 8 | 64 | 134,688 |
| 30 × 64 | ResSum | 30 × 64 | — | — | 1,071,488 |
| 30 × 64 | 卷积 Transformer | 30 × 64 | 2 × 8 | 64 | 1,140,032 |
| 30 × 64 | 纯 Transformer | — | 8 × 16 | 128 | 1,062,784 |

卷积 Transformer 沿用同档 ResSum 的卷积层数和通道数，三档分别有 8、8 和 15 个卷积残差块。小档在第 4 个残差块后插入注意力，中档在第 2 和第 5 个残差块后插入，大档在第 5 和第 10 个残差块后插入。新增参数来自插入的 Transformer 块。纯 Transformer 从逐格点线性嵌入开始，三档均使用 8 维的注意力头。中档加宽到 64 通道，大档加宽到 128 通道并加深到 8 块。对称阶段中，ResSum 和卷积 Transformer 每个构型求值 16 项，纯 Transformer 求值 2 项，各档沿用同一对称性设计。[卷积残差块](../quantax_torch/nn/sum_nets.py) · [注意力插入位置和构造](../quantax_torch/nn/transformer.py) · [对称性与计算成本](#对称性与计算成本)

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

以 16 × 16 参数档为例，三种网络从输入到振幅的路径如下。

```mermaid
flowchart LR
    input["自旋构型"]
    output["激活并聚合为振幅"]
    input --> res["ResSum：8 个卷积残差块"] --> output
    input --> conv["前 4 个卷积残差块"] --> attn["1 个 Transformer 块"] --> conv2["后 4 个卷积残差块"] --> output
    input --> embed["逐格点线性嵌入"] --> pure["4 个 Transformer 块"] --> output
```

**卷积 Transformer。** 每到一个插入位置，把卷积特征从 `[B, C, L, L]` 转成 `[B, L*L, C]`，其中 $B$ 是批量大小。全局注意力混合各格点已有的邻域特征，然后恢复晶格形状，交给下一组卷积。每个头有一张按有向周期位移索引的偏置表，初始值为零。Chen et al. 的 CTWF 把卷积、注意力和卷积式前馈放在同一个块里。仓库这版将独立的 Transformer 块插在 ResSum 的卷积残差块之间，前馈用逐点线性层。[卷积 Transformer 源码](../quantax_torch/nn/transformer.py) · [CTWF 论文](https://arxiv.org/html/2503.10462v1)

**纯 Transformer。** 共享线性层把每个自旋 $\sigma_i\in\{-1,1\}$ 映射到 $C$ 维特征。默认有 4 个 Transformer 块、32 个通道和 4 个注意力头，每头 8 维，所有格点保留到最后一层。`--depth` 表示 Transformer 块数，`--channels` 表示 token 的特征宽度。第一层的内容特征来自单个格点，晶格几何由相对位置偏置提供。偏置用标准正态分布初始化，默认 4 个头依次给原格点、第一近邻、第二近邻和第三近邻的偏置加上 $\ln N$，其中 $N=L^2$。这使局部格点的权重能与全局 softmax 中的大量其他格点竞争。偏置仍可训练，每个头从第一步起就可以读取整个晶格。[纯 Transformer 源码](../quantax_torch/nn/transformer.py)

**振幅读出。** 两种 Transformer 和本文的 ResSum 配置都将末层特征缩放后逐元素应用 `SinhShift`，再对格点和通道取平均，得到可变号的实振幅。以 $z$ 表示缩放后的单个特征，默认激活为 $e^{\theta_0}(1+\sinh z)$。`Variational` 会随 MinSR 更新整体振幅尺度 $\theta_0$。`--no-use-sinh` 改用指数读出。[激活函数](../quantax_torch/nn/activation.py) · [变分态实现](../quantax_torch/state/variational.py)

## 次近邻以外的耦合与关联

**卷积叠起来能看多远？** 在方格上，$(1,0)$、$(1,1)$ 和 $(2,0)$ 分别是第一、第二和第三近邻的代表位移。单层 3 × 3 卷积在每个输出位置直接读取中心、第一近邻和第二近邻。第二层读取的是上一层的特征，例如位移 $(2,0)$ 的信息可以经 $(1,0)$ 传到中心。步幅为 1 的 3 × 3 卷积堆叠 $k$ 层后，理论感受野沿两轴各延伸 $k$ 格。10 × 10 周期方格上每轴的最短周期距离最多为 5 格，所以 5 层就能覆盖全格。默认卷积 Transformer 在注意力之前已有 4 个残差块、8 层卷积，每个 token 此时已经可以包含来自任意格点的信息。传到多远以及贡献多大，由训练后的权重和输入构型决定。[卷积残差块](../quantax_torch/nn/sum_nets.py#L13) · [注意力插入位置](../quantax_torch/nn/transformer.py#L93)

**纯 Transformer 为什么每个格点读 100 个位置？** 三种模型都接收同一张 10 × 10 自旋构型。全局注意力里的 100 指每个查询可访问的格点数。纯 Transformer 的首层 token 只包含本格点的自旋，第一层注意力就可以直接混合任意两处的信息。卷积 Transformer 的全局注意力同样读取全部 100 个位置，读取的是经过卷积处理的特征。两种 Transformer 都把末层的格点特征聚合成一个振幅。[两种 Transformer 的实现](../quantax_torch/nn/transformer.py)

全局读取是一种架构选择。$J_1$–$J_2$ 哈密顿量只在近邻与次近邻键上直接交换自旋，这些局部作用仍能在整个晶格上产生远距离关联。纯 Transformer 也可以把每个查询限制在周期 3 × 3 窗口，每头每层的候选格点对从 10000 降到 900，远处信息再通过层间传递。这个对照可以检验，在固定 $g=0.5$ 和相同总 GPU 时间下，全局读取能否改善能量或远距离关联。若研究显式增加 $J_3$ 的体系，深层 ResSum 和覆盖第三近邻的大核卷积也可以作为对照。[CTWF 对长程模型的讨论](https://arxiv.org/html/2503.10462v1)

- **物理耦合 $J_{ij}$。** 哈密顿量用它指定哪些键参与交换，以及交换有多强。当前管线只给第一和第二近邻传入 $J_1$ 和 $J_2$。研究显式第三近邻交换时，要给哈密顿量加入 $J_3$。[哈密顿量入口](../examples_torch/workflows.py#L69) · [Heisenberg 算符](../quantax_torch/operator/common_operators.py#L285)
- **自旋关联 $C(\mathbf r)=\langle\mathbf S_i\cdot\mathbf S_{i+\mathbf r}\rangle$。** 它由训练后的量子态决定。即使哈密顿量中的交换只到次近邻，也可以在 $g=0.5$ 测第三近邻及更远的关联。比较横向关联时，应和能量一样标明使用的自旋归一化，并将 Marshall 基底中的观测量变换回对应的物理口径。[模型与能量约定](reproduction-results.md)
- **注意力权重 $a_{h,ij}$。** 它由当前输入构型、层和注意力头决定，用来混合网络内部的向量。热图可以显示网络从哪里读取特征。要判断物理关联的误差，应直接测 $C(\mathbf r)$。

### 已有研究

下表只列与当前问题最接近的算例，区分研究中显式写入哈密顿量的耦合范围。此前的完整笔记还包括迁移学习和多态变分。[子空间预训练的文献笔记](nqs-subspace-pretraining.md#已有工作)

| 工作 | 网络 | 耦合范围 |
| --- | --- | --- |
| [MinSR 原论文](Chen-2024-MinSR/paper.pdf) | ResNet1 和 ResNet2 | 方格基态对照到 $J_2$ |
| [Rende et al. 的 Deep ViT](https://arxiv.org/html/2310.05715) | 使用相对位置决定权重的 factored attention | 方格基态对照到 $J_2$ |
| [Chen et al. 的 CTWF](https://arxiv.org/html/2503.10462v1) | 周期卷积结合全局自注意力 | 方格基态对照到 $J_2$，另有近邻 Ising 淬火 |
| [Rende et al. 的 FNQS](https://arxiv.org/html/2502.09488) | 接收耦合参数的条件 ViT | 二维方格 $J_1$–$J_2$–$J_3$ |
| [Lange et al. 的混合训练](https://doi.org/10.22331/q-2025-03-26-1675) | 分块 Transformer 和量子模拟器数据 | 二维偶极 XY 长程耦合 |
| [Roca-Jerat et al.](https://arxiv.org/abs/2407.04773) | ViT 波函数 | 一维长程横场 Ising |

显式第三近邻和长程耦合已有 Transformer 波函数先例。FNQS 的重点是跨耦合复用，Lange et al. 关注结合实验数据的训练，CTWF 的 CNN 与注意力架构对照则在 $J_1$–$J_2$ 基准上进行。当前可以检验的问题是，在同一套 MinSR、振幅读出和计算预算下，随构型变化的全局注意力能否比深层周期卷积更准确地恢复远距离自旋关联。

先保持 $g=0.5$，用相同的最终对称扇区比较 ResSum、`ConvTransformer` 和纯 `Transformer`，一起报告能量、按位移壳层分组的自旋关联和整步耗时。同档 ResSum 与卷积 Transformer 采用相同的卷积主干和读出，可以比较插入注意力块后的变化。进一步可以限制同一个注意力块直接访问的距离，检验一层内读取远处格点的作用。加入只由相对位置决定权重的全局混合后，还能检验权重随构型变化带来的收益。

## 对称性与计算成本

两个模型都用周期相对位移和全局平均，使振幅对晶格平移保持不变。纯 Transformer 还在每个注意力头中把旋转或镜像等价的位移绑定到同一个偏置。实现先将两个坐标差分别换算成周期最短距离，再对这两个距离排序。10 × 10 方格上，每个方向的距离有 0 到 5 共 6 种，排序后每个头共有 21 个偏置项。交换格点位置的同时，注意力矩阵按同样的规则重排。逐点层保持这一性质，全局平均后得到属于 $C_{4v}$ 的 $A_1$ 扇区的振幅。

普通训练通过交换采样保持总 $S^z=0$。对称训练和测量时，ResSum 和卷积 Transformer 对同一个构型评估方格的 8 种旋转和镜像操作。每种操作再分原自旋和整体翻转自旋两种情况，共 16 个输入。设 $\psi$ 是网络原始振幅，$R$ 是点群操作，$s=\pm1$ 表示自旋保持或反演，投影振幅为

$$
\psi_{\mathrm{proj}}(\sigma)=\frac{1}{16}
\sum_{R\in C_{4v}}\sum_{s=\pm1}\psi(R(s\sigma)).
$$

纯 Transformer 的相对位置偏置已经保证 $\psi(R\sigma)=\psi(\sigma)$。对每个 $s$，上式中的 8 项都相等，因此只需计算 $\psi(\sigma)$ 和 $\psi(-\sigma)$，再取平均。三种模型最终测量的都是 $S^z=0$、自旋反演偶、点群 $A_1$ 扇区。纯 Transformer 的普通阶段也已满足 $A_1$。轨道大小记录每个构型的前向输入数，`--nsamples` 记录采样构型数。三种模型都可以设置每步 1000 个采样构型。[方格对称性](../quantax_torch/symmetry/common_symmetries.py) · [投影与批量设置](../examples_torch/workflows.py)

可以从第一步起用自旋反演投影后的振幅进行采样和 MinSR 更新，在最终扇区内完成单阶段训练。现有管线把加入自旋反演投影的时机放在续训开始处，续训入口需要传入检查点。比较单阶段和两阶段的训练策略时，应对齐最终扇区，并比较达到同一能量精度需要的时间。[对称训练入口](../examples_torch/train_symm.py) · [阶段调度](../examples_torch/run_pipeline.py)

一次密集注意力在每个头中计算 $N^2$ 个格点对，其中 $N=L^2$。按轨道展开后的输入数会同时影响采样、局域能量和导数计算。纯 Transformer 每个构型的投影输入从 16 个降到 2 个，整步加速还取决于注意力层数、每批输入数、计算局域能量时的交换构型数，以及 MinSR 求解所占的时间。

## 运行与检查点

准备好环境后，从仓库根目录任选一条命令。两条命令都使用 $g=0.5$，当前默认依次运行 4000 步普通训练、2000 步对称训练和 100 轮测量，每步或每轮 1000 个样本。两种模型的权重均在 CPU 上生成后移到目标设备，初始化使用独立于采样的生成器。[PyTorch 安装说明](../README.md#python-311--pytorch-2100)

```bash
.venv/bin/python -m examples_torch.run_pipeline --architecture transformer --device cuda
.venv/bin/python -m examples_torch.run_pipeline --architecture conv-transformer --device cuda
```

训练默认以 `--reweight 1.0` 采样，并用重要性权重恢复按振幅模平方计算的期望。可在两个训练阶段统一改用 `--reweight 2.0`，直接按振幅模平方采样。固定权重测量使用 2.0。两阶段训练默认使用固定步长 0.001。减少 `--steps`、`--symm-steps` 和 `--measure-steps` 可以缩短短跑，初始热化由 `STAGES` 中各阶段的 `thermal_steps` 独立设置，`sweep_steps` 控制每步或每轮的交换提议数。[三阶段入口](../examples_torch/run_pipeline.py) · [训练默认值和诊断选项](pytorch-migration-plan.md#安装和运行)

ResSum 显式传入参照的 `--depth` 和 `--channels`。卷积 Transformer 的 `--depth` 是卷积层数，`--attention-blocks` 和 `--attention-heads` 分别指定插入的块数和每块的头数。纯 Transformer 的 `--depth` 是 Transformer 块数。使用中档时可沿用基准批量，大档可按模型和阶段选择雅可比批次。模型参数示例如下。[模型配置](#体系与模型选择) · [RTX 4090 批量建议](#批量建议)

```bash
.venv/bin/python -m examples_torch.run_pipeline --architecture conv-transformer \
  --depth 16 --channels 32 --attention-heads 4 --attention-blocks 2 \
  --max-parallel 1024 --local-energy-forward-batch 1024 --jacobian-batch 256
.venv/bin/python -m examples_torch.run_pipeline --architecture transformer \
  --depth 8 --channels 128 --attention-heads 16 \
  --max-parallel 512 --local-energy-forward-batch 512 --jacobian-batch 128
```

| 参数 | 用途 |
| --- | --- |
| `--attention-blocks` | 卷积 Transformer 插入的全局注意力块数，默认 1 |
| `--max-parallel` | 10 × 10 的两种默认 Transformer 在 CUDA 上使用 1024 个轨道成员，CPU 使用 128 |
| `--projected-forward-batch` | 可为对称训练和测量设置采样前向批量，仍受前向上限限制 |
| `--local-energy-forward-batch` | 单独设置局域能量前向批量，须包含完整轨道，且至多为前向上限 |
| `--jacobian-batch` | 每批求导的采样构型数。CPU 默认 2，CUDA 训练入口默认请求 1000 |

CUDA 上默认局域能量批量受 `--max-parallel` 限制，并按完整轨道向下取整。前向上限为 1024 时，卷积 Transformer 的对称阶段每批容纳 64 个构型。纯 Transformer 在启用局域能量 CUDA Graph 时默认将局域能量批量限制在 512 个轨道成员，对称阶段每批容纳 256 个构型。CUDA 下，$L\leq10$、通道数至多为 32 且注意力头数至多为 4 的 Transformer 默认前向上限为 1024，更宽或更大的模型默认用 128。遇到显存不足时，先根据日志确认发生在局域能量还是雅可比计算，再调低对应批量。CPU 上的雅可比分批描述每次求导用几个采样构型，线程数由 PyTorch 和运行环境决定。[前向与分批配置](../examples_torch/run_pipeline.py) · [CUDA 路径与日志](../examples_torch/workflows.py)

两种 Transformer 都使用二维周期方格、实参数和实振幅。命令行管线要求偶数边长，通道数须能被注意力头数整除。[模型约束](../quantax_torch/nn/transformer.py) · [管线参数校验](../examples_torch/run_pipeline.py)

对称训练和测量各自读取上一阶段的最终 `.pt` 权重。单独运行时传入相同的架构、深度、通道数、注意力头数、末层激活和晶格尺寸。卷积 Transformer 还需匹配卷积核大小和注意力块数。以下以默认的纯 Transformer 为例，`ordinary_checkpoint` 和 `symmetric_checkpoint` 分别指向对应的最终权重。

```bash
.venv/bin/python -m examples_torch.train_symm --architecture transformer --param-file "$ordinary_checkpoint"
.venv/bin/python -m examples_torch.measure --architecture transformer --param-file "$symmetric_checkpoint"
```

用 `--from-checkpoint` 可以在管线中跳过普通训练，从已有权重开始对称训练。`--initial-weights` 则从给定权重运行全部三个阶段。仓库自带的 `.eqx` 和测量预设 `--network-idx` 对应 ResSum。输出默认写在 `runs/<system>/<timestamp>/`，训练阶段生成日志、PDF 和权重，测量阶段生成 `measurement.log`、`measurement.csv` 和 `summary.json`。控制台在每个阶段开始时打印日志路径。[对称训练入口](../examples_torch/train_symm.py) · [测量入口](../examples_torch/measure.py)

## 验收与架构对照

下面的固定输入检查在 4 × 4 周期方格上验证平移和投影、检查点重载、局域能量以及 MinSR 分块雅可比，并检查更新有限且确实改变参数。纯 Transformer 还比较了内置点群对称性加两项自旋反演求值，与显式展开 16 个版本所得的振幅。[检查脚本](../scripts/check_torch.py)

```bash
.venv/bin/python -m scripts.check_torch --transformer
.venv/bin/python -m scripts.check_torch --pure-transformer
.venv/bin/python -m scripts.check_torch --cuda-fast-paths
```

两种模型均通过 10 × 10 CUDA 三阶段短跑，每阶段使用 16 个样本，完成 2 步普通训练、2 步对称训练和 3 轮固定权重测量。每个阶段使用 4 次热化提议和每步或每轮 2 次交换提议。检查点能跨阶段加载，能量与中心方差均为有限值。这些短跑用于验证运行流程，架构精度和长时间训练稳定性需要单独评估。

纯 Transformer 的旧初始化使用标准差为 0.1 的相对位置偏置。在固定总磁化的体系里，首层 token 只由单个上下自旋决定，近乎均匀的初始空间偏置使不同构型的振幅接近。故障批次的 Gram 谱含有大量小特征值，伪逆在首步放大了更新，导致次步的波函数和局域能量出现非有限值。在故障快照的同一批 1000 个构型上复算，保留其余初始参数和 0.001 的步长，新初始化将首步参数更新的二范数从约 318 降到 3.18，更新后这批构型的波函数和局域能量均有限。此改动作用于从随机权重开始的纯 Transformer，旧检查点继续加载已保存的偏置。[初始化实现](../quantax_torch/nn/transformer.py#L34) · [默认步长回归检查](../scripts/check_torch.py)

新初始化在 RTX 4090 上使用默认的 10 × 10 方格、种子 2347、每步或每轮 1000 个样本及默认热化和交换次数，通过了步长 0.001 的三阶段短跑。25 步普通训练、15 步对称训练和 3 轮测量记录的能量和方差均有限，两个阶段的最终检查点也通过了有限值检查。[三阶段运行入口](../examples_torch/run_pipeline.py)

比较架构时，在同一参数档内统一哈密顿量、最终测量扇区、采样指数、测量协议和种子集合，并报告相同总 GPU 时间下独立测量的每格点能量、统计误差和中心方差。分项计时记录采样、局域能量和 MinSR 的耗时，用于估计点群投影的计算代价。纯 Transformer 从普通训练起就限定在 $A_1$ 扇区。[训练分项基准](../scripts/benchmark_torch_training.py)

测量摘要中的 `energy_per_site` 使用仓库的 Pauli 矩阵约定，`variance` 是总能量的中心方差。与自旋算符口径的论文数据比较时，每格点能量除以 4，总能量方差除以 16。若文献报告每格点方差，还需按其归一化定义换算。方差和测量均值的统计误差应分别报告。[复现结果与论文口径](reproduction-results.md)

## CUDA 实现与性能

参数量相近时，3 × 3 卷积一次读取 9 个位置，全局注意力的每个头为每个查询读取全部 100 个格点。用 PyTorch 原有算子计算注意力时，点积分数、加入位置偏置后的分数和 softmax 权重会依次写出。采样每步做 200 次交换提议，局域能量还要对每个反平行键的连接构型求值，因此前向的中间张量和调度开销会重复付出。对称阶段的代价还受轨道大小影响。[注意力实现](../quantax_torch/nn/transformer.py) · [交换采样](../quantax_torch/sampler/metropolis.py) · [局域能量](../quantax_torch/operator/common_operators.py)

### 优化过程

1. **复用周期卷积和反向。** 两种有卷积的网络共享 IEEE FP32 周期卷积核，卷积读取时直接按周期边界取格点，并在相邻残差块之间融合缩放和激活。卷积 Transformer 按注意力位置拆分雅可比参数块，让卷积部分复用 ResSum 的逐样本反向，注意力部分走 PyTorch 自动微分。RTX 4090 的 10 × 10、16 通道配置再展开 3 × 3 的 9 个核位置，保留原乘加顺序。固定第 2000 步卷积 Transformer 权重，1024 个输入的前向从 0.826 降至 0.769 毫秒/批，振幅逐位一致。[卷积核](../quantax_torch/nn/_periodic_cuda.py) · [反向分块](../quantax_torch/optimizer/minsr.py)
2. **融合注意力。** 卷积 Transformer 把 Q/K 点积、位置偏置、softmax 和对 V 的加权放进同一 CUDA 核。头宽为 4 时把每个头的 Q/K/V 放到连续内存。16 和 32 通道还融合 LayerNorm 与 Q/K/V 投影，以及前馈中的偏置、残差、归一化和 GELU。64 通道的这两部分沿用 PyTorch。纯 Transformer 先融合分数缩放、位置偏置和 softmax，再把两次矩阵乘法融入同一核。后一步在 RTX 4090 已覆盖头宽 8、头数 4/8/16，沿用 PyTorch 的 softmax 指数、四元素分组和 warp 归约顺序，保留 FP32 次正规数。[注意力与前馈融合](../quantax_torch/nn/_attention_cuda.py)
3. **减少采样求值和同步。** 两种 Transformer 先筛去同向自旋提议，再评估改变后的构型，原提议次数、概率和随机数流照常使用。卷积 Transformer 用 CUDA Graph 重放固定批次前向。RTX 4090 上，16 × 16 和 16 × 32 参数档的卷积 Transformer 还能在 1000 样本的普通阶段重放整项提议，包括筛选和接收更新。每 100 次提议检查一次能容纳 608 条改变链的缓冲区。超出容量时还原该组的随机数与振幅尺度，用原路径重做。[采样重放](../quantax_torch/sampler/metropolis.py)
4. **重放局域能量。** 两种 Transformer 的普通和对称阶段，以及 ResSum 的对称阶段，按完整轨道分批构造连接构型，固定批次通过 CUDA Graph 反复执行，尾批即时处理。权重原位更新后，图继续读取当前权重。纯 Transformer 将局域能量批量和采样前向批量分开调整，16 × 16 参数档分别使用 512 和 1024 个轨道成员。[局域能量与批量](../quantax_torch/operator/common_operators.py) · [训练入口](../examples_torch/workflows.py)
5. **将大雅可比缓存到主存。** 30 × 64 档在 10000 样本下有约 43–46 GB 的 FP32 雅可比。单卡 CUDA 的实数 FP32 网络在整份导数超出显存预算时，把每批算出的导数写入主存。构造 Gram 和计算参数更新时，按参数列读回导数，每次读回的导数升为 FP64 后至多占 2 GiB，中心化仍覆盖全部样本。ResSum 原先最大的参数块升为 FP64 后约占 16.5 GiB，再为加权均值创建等大的临时张量，4090 上的 PyTorch 峰值分配达到 33.79 GiB。限制读回块的大小可以压低这部分峰值，仍使用同一 FP64 Gram 和伪逆。[MinSR 雅可比缓存](../quantax_torch/optimizer/minsr.py)

纯 Transformer 早期尝试一并融合投影、前馈和读出。接近波函数零点时，局域能量中的 $\psi(s^\prime)/\psi(s)$ 放大了舍入差异，已训练权重对照超出容差。因此最终保留 PyTorch 的投影、归一化、前馈和读出，采用经逐位核对的注意力核。RTX 4090 上，10000 个固定构型和已训练纯 Transformer 检查点的振幅逐位一致，局域能量最大绝对差为 $4.55\times10^{-13}$，参数更新相对二范数差约为 $5.19\times10^{-12}$。卷积 Transformer 的对照也覆盖振幅、局域能量、雅可比和更新量。[CUDA 回归入口](../scripts/check_torch.py)

10000 样本的 ResSum 改用 FP64 SYRK 只省约 0.18 秒/步，纯 Transformer 换用该后端时更新超出固定输入容差，因此均沿用分块 GEMM。所有对照使用完整样本，中心化、FP64 Gram 和原伪逆保持相同。[Gram 后端](../quantax_torch/optimizer/_cuda_gram.py) · [MinSR 求解](../quantax_torch/optimizer/solver.py)

### RTX 4090 整步基准

两条路径都在同一张 RTX 4090 上运行。表中箭头从 PyTorch 基线指向 CUDA 优化版。基线用 PyTorch 原有的 GPU 算子计算波函数，优化版用仓库中的融合 CUDA 核计算波函数，并在适用阶段用 CUDA Graph 重放采样和局域能量计算。两条路径使用相同的求导后端和分批设置，两种 Transformer 均跳过同向自旋提议。[分项计时入口](../scripts/benchmark_torch_training.py)

普通和对称基准各自用种子 2347 初始化，采样指数为 1.0，热化 20 次，每步尝试交换 200 次。对照固定权重，计时包括采样、局域能量、雅可比和 MinSR 求解。1000 样本通常预热 1 步后取 2 步耗时中位数，小档普通阶段取 16 步，中、大档卷积 Transformer 记录首步耗时。

前向与局域能量批量按轨道成员计。ResSum 使用 4096/4096，卷积 Transformer 使用 1024/1024，纯 Transformer 的 16 × 16 参数档使用 1024/512，其余两档使用 512/512。三个参数档的 `jacobian_batch` 依次为 1000、256 和 128，表示 GPU 每批对多少个采样构型求导。MinSR 的 Gram 需要任意两个样本的导数内积，包括分在不同批次的样本。当前实现把每批导数按参数分块汇集，再用每个参数块的全样本导数累加 Gram。[批量选项](../examples_torch/run_pipeline.py) · [雅可比分批与 Gram](../quantax_torch/optimizer/minsr.py#L282)

表中耗时单位为秒/步。10000 样本的两条路径分别计时第一个完整训练步的采样、局域能量和 MinSR，含首次 CUDA Graph 捕获。10000 样本的 FP64 Gram 为 800 MB，1000 样本为 8 MB。30 × 64 档在 10000 样本下，完整的 FP32 雅可比约占 43–46 GB，超出 RTX 4090 的 24 GB 显存。PyTorch 基线和 CUDA 优化版都把导数存到系统内存（RAM），构造 Gram 和计算参数更新时逐块传回 GPU。该档普通阶段沿用原 PyTorch 基线，表中提速包含优化版缩小读回分块的收益。对称阶段的两条路径均采用缩小后的分块。[MinSR 雅可比和 Gram](../quantax_torch/optimizer/minsr.py)

| 参数档 | 网络 | 普通 1000 | 对称 1000 | 普通 10000 | 对称 10000 |
| --- | --- | ---: | ---: | ---: | ---: |
| 16 × 16 | ResSum | 0.66 → 0.28 | 7.63 → 2.45 | 15.00 → 10.57 | 83.02 → 32.71 |
| 16 × 16 | 卷积 Transformer | 1.50 → 0.38 | 19.44 → 4.28 | 21.47 → 12.02 | 201.14 → 49.96 |
| 16 × 16 | 纯 Transformer | 3.48 → 1.88 | 6.83 → 3.56 | 41.65 → 25.71 | 74.40 → 42.43 |
| 16 × 32 | ResSum | 1.70 → 0.63 | 21.93 → 6.06 | 44.36 → 25.46 | 242.12 → 91.14 |
| 16 × 32 | 卷积 Transformer | 4.01 → 2.54 | 43.52 → 12.49 | 70.96 → 52.38 | 471.76 → 161.88 |
| 16 × 32 | 纯 Transformer | 6.51 → 3.36 | 12.67 → 6.38 | 109.08 → 77.58 | 171.01 → 107.99 |
| 30 × 64 | ResSum | 9.67 → 3.17 | 123.60 → 29.45 | 734.42 → 163.03 | 1388.65 → 437.31 |
| 30 × 64 | 卷积 Transformer | 11.13 → 5.94 | 142.50 → 50.79 | 701.98 → 185.73 | 1553.15 → 650.45 |
| 30 × 64 | 纯 Transformer | 23.84 → 11.19 | 46.18 → 20.87 | 763.65 → 244.20 | 597.91 → 340.27 |

整步提速在 1000 样本下约为 1.58–4.54 倍，在 10000 样本下约为 1.35–4.50 倍。以 16 × 16 卷积 Transformer 的对称阶段为例，按表中的单步耗时估算，跑 1000 步在两种样本数下分别能省约 4.2 小时和 42 小时 (1.7 天)。1000 样本的单步耗时中，采样由 6.43 降至 1.43 秒，局域能量由 12.71 降至 2.54 秒，雅可比和 MinSR 求解合计约 0.31 秒。

30 × 64 ResSum 的 10000 样本普通阶段在限制导数读回大小前，采样与局域能量合计从 98.01 降至 17.07 秒/步，但 MinSR 从 636.41 增至 733.70 秒/步，整步从 734.42 增至 750.76 秒。两组使用相同的 MinSR 路径，均记录到 33.79 GiB 的 PyTorch 峰值分配，超出 4090 的物理显存。两组各只测了首步，日志没有进一步分开记录导数传输、Gram 构造和求解的耗时。[参数分块实现](../quantax_torch/optimizer/minsr.py)

只改变导数读回分块，保持普通阶段、10000 样本和 128 的雅可比分批，三种 30 × 64 网络的 CUDA 优化版均缩短了整步耗时。ResSum 从 750.76 降至 163.03 秒/步，卷积 Transformer 从 642.47 降至 185.73 秒/步，纯 Transformer 从 659.56 降至 244.20 秒/步。三者的 PyTorch 峰值分配依次从 33.79、44.83 和 60.17 GiB 降至 4.78、4.81 和 4.80 GiB。新路径的求导与 Gram 构造合计约 130–139 秒/步，特征分解与求解约 5 秒/步。[参数分块实现](../quantax_torch/optimizer/minsr.py#L313)

### RTX 4090 前向基准

九个配置用相同的随机种子生成固定构型，在 RTX 4090 上交替运行 PyTorch 基线和 CUDA 优化版的波函数前向。每轮对表头指定数量的构型求值一次，包含轨道展开和振幅聚合。每条路径预热 1 轮，取随后 3 轮耗时的中位数。表中单位为毫秒/轮。[波函数批处理](../quantax_torch/state/variational.py)

| 参数档 | 网络 | 普通 1000 | 对称 1000 | 普通 10000 | 对称 10000 |
| --- | --- | ---: | ---: | ---: | ---: |
| 16 × 16 | ResSum | 2.07 → 1.07 | 25.30 → 8.51 | 15.75 → 5.44 | 237.94 → 76.73 |
| 16 × 16 | 卷积 Transformer | 4.19 → 1.32 | 64.44 → 16.84 | 39.60 → 11.59 | 613.97 → 190.14 |
| 16 × 16 | 纯 Transformer | 11.00 → 6.15 | 21.79 → 11.90 | 105.63 → 54.92 | 211.23 → 109.86 |
| 16 × 32 | ResSum | 3.59 → 1.53 | 70.47 → 18.59 | 42.66 → 11.67 | 699.41 → 184.23 |
| 16 × 32 | 卷积 Transformer | 8.78 → 2.77 | 134.55 → 37.13 | 83.58 → 23.50 | 1344.70 → 368.01 |
| 16 × 32 | 纯 Transformer | 20.50 → 10.59 | 40.82 → 21.02 | 198.56 → 97.27 | 397.27 → 194.22 |
| 30 × 64 | ResSum | 19.43 → 6.10 | 400.68 → 90.51 | 244.19 → 56.48 | 3984.53 → 887.49 |
| 30 × 64 | 卷积 Transformer | 29.19 → 10.38 | 448.68 → 157.10 | 281.28 → 97.24 | 4506.63 → 1548.64 |
| 30 × 64 | 纯 Transformer | 73.20 → 31.15 | 145.19 → 62.54 | 726.08 → 311.52 | 1453.45 → 623.05 |

前向提速在 1000 样本下约为 1.79–4.43 倍，在 10000 样本下约为 1.92–4.49 倍。以 16 × 16 卷积 Transformer 的对称前向为例，按表中的每轮耗时估算，跑 1000 轮在两种样本数下分别能省约 1 分钟和 7 分钟。振幅通过固定输入对照，三档纯 Transformer 的振幅与 PyTorch 基线逐位一致。[CUDA 数值检查](../scripts/check_torch.py)

### 单项对照

16 × 16 参数档的纯 Transformer 使用 10000 样本时，从只融合 softmax 改为融合完整注意力，普通整步从 40.56 降至 25.24 秒，对称整步从 72.92 降至 42.22 秒。两组均启用采样筛选和局域能量重放，前向和局域能量批量均为 1024。将局域能量批量调至 512 后，普通和对称阶段又分别省了 0.19 和 0.33 秒/步。[注意力前向](../quantax_torch/nn/_attention_cuda.py) · [局域能量批量](../examples_torch/workflows.py)

用 16 × 16 参数档卷积 Transformer 的第 2000 步检查点，1000 样本的普通整步在启用完整提议重放和卷积展开后由 0.64 降至 0.40 秒。卷积展开还把对称整步由 5.03 降至 4.74 秒，把每轮尝试交换 1000 次的固定权重测量由 11.77 降至 10.77 秒/轮。到 10000 样本，卷积展开将普通和对称阶段的局域能量分别从 1.73 降至 1.60 秒、从 27.00 降至 25.38 秒。完整提议重放将该检查点的普通整步由 11.43 降至 11.30 秒。这项重放在初始权重上略慢，10000 样本默认使用前向批次重放。[周期卷积](../quantax_torch/nn/_periodic_cuda.py) · [采样重放](../quantax_torch/sampler/metropolis.py)

### 雅可比分批

在 RTX 4090 上用 10 × 10、$g=0.5$ 体系调节三种 30 × 64 参数档网络的 `jacobian_batch`。每组先用种子 2347 初始化网络和采样器，固定权重、构型以及由局域能量构造的 MinSR 右端项，再用同一套 FP64 Gram 和伪逆对照。每个新批次开始前清理 PyTorch 未使用的显存缓存。1000 样本试了 128/256/512/1000，通过逐元素更新对照的批次测 3 次，表中取中位数。10000 样本的普通阶段以 128 为参照，每个候选各测 1 次。表中耗时只包含求导、Gram、求解和计算更新量，单位为秒/步。[雅可比分批和求解](../quantax_torch/optimizer/minsr.py#L285)

| 网络 | 普通 1000 | 对称 1000 | 普通 10000 |
| --- | ---: | ---: | ---: |
| ResSum | 1.371 → 1.290 (1000) | 2.296 (128) | 145.63 → 141.63 (1000) |
| 卷积 Transformer | 1.474 → 1.418 (1000) | 3.246 (128) | 156.34 → 152.65 (1000) |
| 纯 Transformer | 1.605 (128) | 1.865 (128) | 147.25 (128) |

箭头左侧为批次 128，括号内为所列结果对应的批次。普通阶段用 1000 样本时，ResSum 和卷积 Transformer 的 MinSR 分别省约 6.0% 和 3.8%，参数更新与批次 128 逐位一致。按分项耗时估算，跑 1000 步分别省约 1 分钟。对称阶段用 1000 样本时，ResSum 调到 512 或 1000 后，更新的相对二范数差约为 $8.03\times10^{-4}$，超出逐元素容差。卷积 Transformer 调到 1000 只省约 0.01 秒/步，PyTorch 峰值分配从 6.62 增至 10.38 GiB。纯 Transformer 调大批次后，1000 样本普通和对称阶段的更新相对二范数差分别为 $1.44\times10^{-6}$ 和 $1.66\times10^{-5}$，10000 样本普通阶段调到 256 后为 $7.52\times10^{-6}$。三组均有参数分量超出逐元素容差（`rtol=3e-4`，`atol=1e-5`），因此纯 Transformer 建议沿用 128。

普通阶段用 10000 样本时，ResSum 和卷积 Transformer 调到 1000 后仍使用主存缓存，参数更新相对二范数差约为 $1.53\times10^{-7}$ 和 $2.30\times10^{-7}$，均通过逐元素对照。对应的 PyTorch 峰值分配分别从 4.78 增到 5.46 GiB、从 4.81 增到 5.76 GiB。本地日志保存在 `runs/benchmarks/transformer-optimization/jacobian-batch-4090/`。

10000 样本的普通阶段另做了首个完整训练步复测。批次 1000 对比上表的批次 128 整步基准，ResSum 从 163.03 降至 162.90 秒/步，卷积 Transformer 从 185.73 降至 185.08 秒/步，两组变化都小于 0.4%。固定输入测得的约 4 秒差距在整步对照中没有复现，且两种设置各只有一次首步计时。10000 样本的普通阶段建议先用 128。[整步基准](#rtx-4090-整步基准)

10000 样本的对称阶段沿用已有整步基准的批次 128。采样和局域能量合计分别占 ResSum、卷积 Transformer 和纯 Transformer 整步耗时的约 63%、73% 和 56%，下一轮可以优先调这两部分。大档普通阶段可以先把导数传输与 FP64 Gram 分开计时，再判断将主存与 GPU 之间的传输和计算重叠能省多少时间。[局域能量入口](../quantax_torch/operator/common_operators.py) · [主存缓存与 Gram](../quantax_torch/optimizer/minsr.py#L285)

### 批量建议

RTX 4090 上的 10 × 10、$g=0.5$ 三模型实验可从下面的设置开始。前向列为 `max_parallel`，局域能量列为 `local_energy_forward_batch`，两者按轨道成员计。雅可比批次按采样构型计。[整步基准](#rtx-4090-整步基准) · [雅可比分批](#雅可比分批)

| 网络 | 前向 | 局域能量 | 雅可比 16 × 16 | 雅可比 16 × 32 | 雅可比 30 × 64 |
| --- | ---: | ---: | ---: | ---: | --- |
| ResSum | 4096 | 4096 | 1000 | 256 | 普通 1000 样本用 1000，其余用 128 |
| 卷积 Transformer | 1024 | 1024 | 1000 | 256 | 普通 1000 样本用 1000，其余用 128 |
| 纯 Transformer | 小档 1024，其余 512 | 512 | 1000 | 256 | 128 |

小、中两档的雅可比批次沿用整步基准。大档的 10000 样本对称阶段也沿用基准批次 128。当前 CUDA 训练入口省略 `jacobian_batch` 时会请求 1000。运行三阶段管线时，可在 `STAGES` 的 `train` 和 `train_symm` 条目分别填入表中的值，单独运行时用 `--jacobian-batch` 指定。固定权重测量沿用表中的前向和局域能量批量。[管线配置](../examples_torch/run_pipeline.py#L16) · [CUDA 训练入口](../examples_torch/workflows.py#L348)
