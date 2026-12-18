# 方格自旋模型的神经量子态架构

## 体系与模型选择

计算对象是 10 × 10 周期方格上的反铁磁 $J_1$–$J_2$ Heisenberg 模型，$J_1=1$、$J_2=0.5$，即 $g=J_2/J_1=0.5$。三种网络都把整张晶格的自旋构型 $\sigma$ 映射为实数波函数振幅 $\psi_\theta(\sigma)$，并共用 MinSR、第一和第二近邻交换采样器及局域能量实现。[训练与测量实现](../examples_torch/workflows.py) · [模型与能量约定](reproduction-results.md)

卷积一栏给出周期 3 × 3 卷积的层数与通道数，每两层组成一个残差块。注意力一栏给出 Transformer 块数与每块的头数。每块包含全局注意力和逐点前馈，前馈隐藏宽度默认为 $2C$，其中 $C$ 是注意力输入的特征宽度。参数量只计可训练参数。[ResNet2 参照](reproduction-results.md) · [网络实现](../quantax_torch/nn/transformer.py)

| 网络 | 卷积层 × 通道 | 注意力块 × 头 | 注意力宽度 | 参数量 |
| --- | ---: | ---: | ---: | ---: |
| ResNet | 16 × 16 | — | — | 34,944 |
| 卷积 Transformer | 16 × 16 | 1 × 4 | 16 | 37,568 |
| Transformer 4 × 32（全程 $A_1$） | — | 4 × 4 | 32 | 34,576 |
| Transformer 4 × 32 | — | 4 × 4 | 32 | 35,840 |
| Transformer 8 × 24 | — | 8 × 4 | 24 | 42,224 |
| ResNet | 30 × 16 | — | — | 67,424 |
| ResNet | 16 × 32 | — | — | 139,008 |
| 卷积 Transformer | 16 × 32 | 2 × 4 | 32 | 156,896 |
| Transformer 4 × 64（全程 $A_1$） | — | 4 × 8 | 64 | 134,688 |
| ResNet | 30 × 64 | — | — | 1,071,488 |
| 卷积 Transformer | 30 × 64 | 2 × 8 | 64 | 1,140,032 |
| Transformer 8 × 128（全程 $A_1$） | — | 8 × 16 | 128 | 1,062,784 |

卷积 Transformer 沿用对应 ResNet 的卷积层数和通道数。16 × 16 和 16 × 32 各有 8 个卷积残差块，分别在第 4 块后和第 2、第 5 块后插入注意力。30 × 64 有 15 个卷积残差块，在第 5、第 10 块后插入注意力。新增参数来自插入的 Transformer 块。Transformer 从逐格点线性嵌入开始，每头宽度是特征宽度除以头数。8 × 24 每头 6 维，其余 Transformer 每头 8 维。对称训练时，全程 $A_1$ 的 Transformer 每个构型求值 2 项，采用对称阶段 $A_1$ 的 Transformer 与两种卷积网络均求值 16 项。[卷积残差块](../quantax_torch/nn/sum_nets.py) · [注意力插入位置和构造](../quantax_torch/nn/transformer.py) · [对称性与计算成本](#对称性与计算成本)

## 从 ResNet 到 Transformer

### 网络怎样表示量子态

网络的输入是一张 $S^z$ 基底构型。按固定的格点顺序记录每个自旋，向上记为 `+1`，向下记为 `-1`。10 × 10 方格的一张构型就是长度为 100 的数组。在总 $S^z=0$ 扇区，每张构型有 50 个 `+1` 和 50 个 `-1`。例如，交换一对相邻的上下自旋，就得到另一张构型，可以用同一个网络分别求这两张构型的振幅。[自旋编码](../quantax_torch/utils/spins.py#L46) · [交换采样](../quantax_torch/sampler/metropolis.py#L161)

一张构型标记一个多体计算基矢。以两个格点为例，$\sigma=(+1,-1)$ 对应 $\ket{\sigma}=\ket{\uparrow}\otimes\ket{\downarrow}$。所有构型对应的基矢构成完整的计算基，其中总 $S^z=0$ 的构型张成零总磁化扇区。网络输出 $\psi_\theta(\sigma)=\bra{\sigma}\ket{\psi_\theta}$，也就是量子态在这个基矢上的展开系数。

训练时，采样器选出需要求值的构型，MinSR 根据哈密顿量和当前波函数更新网络参数。更新一次参数就可以改变许多构型的振幅，无需逐项存下整个波函数。[变分态求值](../quantax_torch/state/variational.py#L92) · [变分能量与训练流程](project-overview.md#变分能量与训练流程)

### 仓库中的两种 Transformer

![三种网络从自旋构型到波函数振幅的形状变化，卷积 Transformer 展平格点处理后恢复晶格形状](../assets/transformer-nqs/wavefunction-models.svg)

卷积 Transformer 在 ResNet 的两段卷积之间插入一个 Transformer 块。图中 16 × 10 × 10 的卷积特征图改排成 100 × 16 时，只改变数据的排列。每行仍是原来那个格点的 16 个特征，注意力更新后再按原顺序排回方格。单格点 Transformer 直接从每个格点的自旋得到 token。[卷积 Transformer](../quantax_torch/nn/transformer.py#L119) · [单格点嵌入](../quantax_torch/nn/transformer.py#L212)

这三条路径最后都先用 `SinhShift` 逐元素激活，再取平均，给整张构型一个可正可负的实振幅。局域能量用到交换前后两个构型的振幅比，振幅的正负会影响这个比值。需要外部对称投影时，变分态会在网络读出之后组合变换构型的振幅。[读出激活](../quantax_torch/nn/activation.py#L45) · [变分能量与训练流程](project-overview.md#变分能量与训练流程) · [对称性与计算成本](#对称性与计算成本)

### 论文中的两种 ResNet

![仓库中的 ResNet1 用 GELU，ResNet2 用 ReLU，图中展示两者的残差分支与零动量读出](../assets/transformer-nqs/resnet-blocks.svg)

图画的是仓库里的常规残差块。第一块在首个卷积前只做缩放，扩展通道后把原始自旋广播到所有通道再做残差加法。本文的复现模型采用 ResNet2。[MinSR 论文 Methods](Chen-2024-MinSR/paper.pdf#page=8) · [ResNet1 对应实现](../quantax/nn/prod_nets.py#L38) · [ResNet2 实现](../quantax_torch/nn/sum_nets.py#L27)

#### 卷积怎样读取格点

![卷积从各输入通道取 3 × 3 窗口，图下方比较第一层和中间层的整组权重张量](../assets/transformer-nqs/convolution-tensors.svg)

![卷积图分别画出角点和中间格点的第一、第二近邻，右图画出全局注意力的读取范围](../assets/transformer-nqs/lattice-neighborhood.svg)

第 0 行和第 9 行在周期边界上相邻，列方向同理。[周期卷积实现](../quantax_torch/nn/modules.py#L58)

### 自注意力

#### 从自旋到 token

![以正负自旋的数值为例，展示每个通道的权重和偏置怎样生成 100 行、32 列的 token 矩阵](../assets/transformer-nqs/token-embedding.svg)

刚嵌入时，自旋相同的格点得到相同的向量。格点之间的位置关系通过注意力的相对位置偏置加入。经过注意力后，自旋相同的两个格点也可能因所处的自旋环境不同而得到不同的特征。[单格点嵌入](../quantax_torch/nn/transformer.py#L212) · [相对位置偏置](#transformer-的结构)

#### 一个头怎样读取其他 token

![同一组 token 投影得到查询、键和值，一个头用格点间的权重混合值向量](../assets/transformer-nqs/attention-matrices.svg)

在同一卷积层里，给定输入通道、输出通道和窗口内的位移，卷积核系数就确定了。自注意力用当前构型的特征计算权重，换一张构型，同一对格点之间的权重也可能变。注意力矩阵的一行对应一个查询格点，这一行的权重之和为 1。[周期卷积](../quantax_torch/nn/modules.py#L58) · [注意力计算](../quantax_torch/nn/transformer.py#L86)

#### 4 × 32 Transformer 的块与维数

![Transformer 块分为自注意力和逐点前馈，两组底板分别标出各步骤的数据与权重矩阵](../assets/transformer-nqs/transformer-block.svg)

注意力在不同格点之间传递信息，逐点前馈把每个格点收到的信息在通道之间重新组合。同一个块内，逐点前馈的权重由所有格点共用。残差支路在两次更新中都保留更新前的特征，让下一步能同时使用原先的特征和这次的补充。[Transformer 块的前向计算](../quantax_torch/nn/transformer.py#L98)

4 × 32 表示 4 个各有自己参数的块，依次更新每个格点的 32 维特征。块内的头数由 `--attention-heads` 单独设置，通道数平分给各头。[多头与前馈配置](../quantax_torch/nn/transformer.py#L21) · [块的堆叠](../quantax_torch/nn/transformer.py#L222)

单格点、近邻和分块输入，以及标准与分解注意力，都用 `Linear → GELU → Linear` 做逐 token 的前馈。卷积 Transformer 的注意力块也用这套前馈，外层的 ResNet 卷积块用 ReLU。ReLU 把负输入置零，斜率在零点两侧分别为 0 和 1。GELU 用 $x\Phi(x)$ 平滑缩放输入，$\Phi$ 是标准正态分布的累积分布函数。它保留一部分负值，导数在零附近平滑变化，零点的斜率为 0.5。当前置线性层的输出跨过零点时，这一激活对雅可比的贡献也随之平滑变化。[Transformer 前馈](../quantax_torch/nn/transformer.py#L41) · [ResNet 卷积块](../quantax_torch/nn/sum_nets.py#L27)

ReLU 的逐元素运算比精确 GELU 简单。RTX 4090 的历史前向计时中，融合的偏置加 GELU 内核分别占当时纯 Transformer 和卷积 Transformer 前向 GPU 时间的 5.2% 和 0.7%。当前卷积 Transformer 的融合前馈要求使用精确 GELU，直接换成 `nn.ReLU()` 会回退到 PyTorch 的前馈计算。当前近邻模型换激活后的整步耗时、最终 $E/N$ 和中心方差均尚无同配置对照。[历史前向计时](../runs/benchmarks/transformer-optimization/ordinary-replay/profile-4090.log#L14) · [CUDA 融合条件](../quantax_torch/nn/_attention_cuda.py#L310)

### Transformer 的结构

下表均用 4 个注意力头和 10 × 10 周期方格。「全程 $A_1$」由网络共享参数来保证点群对称性，「对称阶段 $A_1$」在第二阶段做点群投影。[对称性设置](#对称性与计算成本)

| 模型 | 每头维数 | 全程 $A_1$ 参数量 | 对称阶段 $A_1$ 参数量 |
| --- | ---: | ---: | ---: |
| 4 × 32 | 8 | 34,576 | 35,840 |
| 8 × 24 | 6 | 39,696 | 42,224 |

位置偏置为注意力打分补充晶格方向和距离。10 × 10 方格上，独立的有向位移每头有 100 个偏置。全程 $A_1$ 将旋转或镜像等价的位移合并，每头只保留 21 个偏置。例如，上下左右四个第一近邻共用一个值。[位置偏置实现](../quantax_torch/nn/transformer.py#L50)

4 × 32 与 8 × 24 的训练对照同时改变了块数与特征宽度。[验收与架构对照](#验收与架构对照)

## 次近邻以外的耦合与关联

**卷积叠起来能看多远？** 每多一层步幅为 1 的 3 × 3 卷积，输入信息在两条轴上都可以多传一格。在 10 × 10 周期方格上，每轴最多隔 5 格，叠 5 层便能覆盖全格。默认卷积 Transformer 在注意力之前已经有 8 层卷积，所以每个 token 理论上已经能包含来自任意格点的信息。[卷积残差块](../quantax_torch/nn/sum_nets.py#L13) · [注意力插入位置](../quantax_torch/nn/transformer.py#L177)

全局读取是一种架构选择。$J_1$–$J_2$ 哈密顿量只在近邻与次近邻键上直接交换自旋，这些局部作用仍能在整个晶格上产生远距离关联。Transformer 也可以把每个查询限制在周期 3 × 3 窗口，每头每层的候选格点对从 10000 降到 900，远处信息再通过层间传递。这个对照可以检验，在固定 $g=0.5$ 和相同总 GPU 时间下，全局读取能否改善能量或远距离关联。若研究显式增加 $J_3$ 的体系，深层 ResNet 和覆盖第三近邻的大核卷积也可以作为对照。[CTWF 对长程模型的讨论](https://arxiv.org/html/2503.10462v1)

- **物理耦合 $J_{ij}$。** 哈密顿量用它指定哪些键参与交换，以及交换有多强。当前管线只给第一和第二近邻传入 $J_1$ 和 $J_2$。研究显式第三近邻交换时，要给哈密顿量加入 $J_3$。[哈密顿量入口](../examples_torch/workflows.py#L69) · [Heisenberg 算符](../quantax_torch/operator/common_operators.py#L285)
- **自旋关联 $C(\mathbf r)=\langle\mathbf S_i\cdot\mathbf S_{i+\mathbf r}\rangle$。** 它由训练后的量子态决定。即使哈密顿量中的交换只到次近邻，也可以在 $g=0.5$ 测第三近邻及更远的关联。比较横向关联时，应和能量一样标明使用的自旋归一化，并将 Marshall 基底中的观测量变换回对应的物理口径。[模型与能量约定](reproduction-results.md)
- **注意力权重 $a_{h,ij}$。** 它由当前输入构型、层和注意力头决定，用来混合网络内部的向量。热图可以显示网络从哪里读取特征。要判断物理关联的误差，应直接测 $C(\mathbf r)$。

### 已有研究

下表列出与当前问题最接近的算例，以及哈密顿量中显式写入的耦合范围。另有 18 篇 Transformer 波函数论文的逐篇说明，覆盖输入、注意力、振幅读出、对称性和采样。[Transformer 波函数文献架构](transformer-nqs-literature.md) · [子空间预训练的文献笔记](nqs-subspace-pretraining.md#已有工作)

| 工作 | 网络 | 耦合范围 |
| --- | --- | --- |
| [MinSR 原论文](Chen-2024-MinSR/paper.pdf) | ResNet1 和 ResNet2 | 方格基态对照到 $J_2$ |
| [Rende et al. 的 Deep ViT](https://arxiv.org/html/2310.05715) | 使用相对位置决定权重的 factored attention | 方格基态对照到 $J_2$ |
| [Chen et al. 的 CTWF](https://arxiv.org/html/2503.10462v1) | 周期卷积结合全局自注意力 | 方格基态对照到 $J_2$，另有近邻 Ising 淬火 |
| [Rende et al. 的 FNQS](https://arxiv.org/html/2502.09488) | 接收耦合参数的条件 ViT | 二维方格 $J_1$–$J_2$–$J_3$ |
| [Lange et al. 的混合训练](https://doi.org/10.22331/q-2025-03-26-1675) | 分块 Transformer 和量子模拟器数据 | 二维偶极 XY 长程耦合 |
| [Roca-Jerat et al.](https://arxiv.org/abs/2407.04773) | ViT 波函数 | 一维长程横场 Ising |

显式第三近邻和长程耦合已有 Transformer 波函数先例。FNQS 的重点是跨耦合复用，Lange et al. 关注结合实验数据的训练，CTWF 的 CNN 与注意力架构对照则在 $J_1$–$J_2$ 基准上进行。当前可以检验的问题是，在同一套 MinSR、振幅读出和计算预算下，随构型变化的全局注意力能否比深层周期卷积更准确地恢复远距离自旋关联。

先保持 $g=0.5$，用相同的最终对称扇区比较 ResNet、卷积 Transformer 和 Transformer，一起报告能量、按位移壳层分组的自旋关联和整步耗时。同档 ResNet 与卷积 Transformer 采用相同的卷积主干和读出，可以比较插入注意力块后的变化。进一步可以限制同一个注意力块直接访问的距离，检验一层内读取远处格点的作用。加入只由相对位置决定权重的全局混合后，还能检验权重随构型变化带来的收益。

## 对称性与计算成本

周期方格 $J_1$–$J_2$ 哈密顿量守恒总 $S^z$，并且在整体平移、方格旋转和镜像以及全体自旋翻转下不变。利用这些对称性，可以把变分搜索限制在满足指定条件的子空间，也就是一个对称扇区。ResNet、卷积 Transformer 和 Transformer 在对称训练与最终测量时都使用总 $S^z=0$、自旋反演偶、方格点群 $A_1$ 的扇区。前一个条件限定构型的总磁化，后两个条件限定波函数如何给变换前后的构型分配振幅。[对称性定义](../quantax_torch/symmetry/common_symmetries.py) · [训练与测量入口](../examples_torch/workflows.py)

| 条件 | 含义 |
| --- | --- |
| 总 $S^z=0$ | 10 × 10 方格上，每个采样构型有 50 个向上和 50 个向下的自旋。交换采样保持这两个数。 |
| 自旋反演偶 | 同时翻转所有自旋，振幅保持不变，即 $\psi(-\sigma)=\psi(\sigma)$。 |
| 点群 $A_1$ | 将整张方格旋转 90° 或做镜像反射，振幅保持不变。这些操作生成方格点群 $C_{4v}$。 |

例如，一张构型可以只有左上角出现某种自旋图案。旋转后图案会移到另一角，$A_1$ 要求两张构型的振幅相同。自旋反演偶也允许同一张构型和反演后的构型长得不同，两者共享振幅。

| 模型 | 普通训练 | 对称训练与测量 | 轨道大小 |
| --- | --- | --- | ---: |
| ResNet / 卷积 Transformer / Transformer | 总 $S^z=0$ | 额外投影到自旋反演偶和 $A_1$ | 16 |
| Transformer（全程 $A_1$） | 总 $S^z=0$，满足 $A_1$ | 额外投影到自旋反演偶 | 2 |

表中的轨道大小是对称训练和测量时，每个采样构型为实现投影而送入网络的输入数。三种模型还都具有零动量平移对称性。[ResNet 对称训练日志](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261203_111819/training_symm.log) · [卷积 Transformer 测量](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261203_030134/summary.json) · [Transformer 测量](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261203_053538/summary.json)

ResNet 的外部轨道成员数在只内置 $A_1$、只内置自旋反演偶、两种都内置时分别为 2、8、1。[ResNet 内置对称性](pytorch-migration-plan.md#resnet-内置对称性)

两种 Transformer 都用周期相对位移和全局平均，使振幅对晶格平移保持不变。全程满足 $A_1$ 的版本还让旋转或镜像等价的位移共用一个偏置。旋转或镜像整张构型时，注意力矩阵跟着格点一起重排。逐点层保持这一性质，全局平均后振幅保持不变。[相对位置偏置](#transformer-的结构) · [位置偏置实现](../quantax_torch/nn/transformer.py)

对称训练和测量时，使用外部投影的网络对同一个构型评估方格的 8 种旋转和镜像操作。每种操作再分原自旋和整体翻转自旋两种情况，共 16 个输入。设 $\psi$ 是网络原始振幅，$R$ 是点群操作，$s=\pm1$ 表示自旋保持或反演，投影振幅为

$$
\psi_{\mathrm{proj}}(\sigma)=\frac{1}{16}
\sum_{R\in C_{4v}}\sum_{s=\pm1}\psi(R(s\sigma)).
$$

当网络从普通训练起就满足 $A_1$，其原始振幅已经满足 $\psi(R\sigma)=\psi(\sigma)$。对每个 $s$，上式中的 8 项都相等，因此只需计算 $\psi(\sigma)$ 和 $\psi(-\sigma)$，再取平均。`--nsamples` 记录采样构型数。例如，对同一批 1000 个构型计算一次投影振幅，同时投影点群和自旋反演需评估 16000 个轨道成员，单独投影自旋反演需评估 2000 个。[投影与批量设置](../examples_torch/workflows.py)

外部投影在 `Variational` 中完成。采样和局域能量都使用投影后的振幅，MinSR 对投影后的振幅求对数导数。以实值 ResNet 为例，一个样本的 16 个轨道成员共同产生一个振幅和一行雅可比，所以用 10000 个样本时，MinSR 的 Gram 矩阵仍为 10000 × 10000。每次更新后，变分态继续对新权重算出的振幅应用同一个投影。[变分态投影](../quantax_torch/state/variational.py#L42) · [MinSR 求导](../quantax_torch/optimizer/minsr.py#L182) · [样本空间矩阵](project-overview.md#minsr-的样本空间求解)

### 两种 $A_1$ 设置

ResNet 的两阶段流程在对称训练开始时对波函数同时做 $A_1$ 和自旋反演投影。Transformer 沿用这一流程时，各个有向位移的偏置可以独立更新，$A_1$ 由 8 种点群操作对应的振幅平均来保证。另一种 Transformer 配置通过共享偏置，从普通训练开始就要求网络振幅满足 $A_1$，对称训练阶段只需加入自旋反演投影。[位置偏置实现](../quantax_torch/nn/transformer.py#L34) · [投影入口](../examples_torch/workflows.py#L128)

对称阶段 $A_1$ 的 4 × 32 组从同一种子下的共享偏置初始化。比如把原来四个近邻共用的分数复制到四个方向各自的参数中。在 64 个固定构型上，两种设置的初始振幅逐位相同，独立偏置从第一次参数更新起就可以分化。[注意力块与读出](../quantax_torch/nn/transformer.py#L17)

取两组普通训练第 2000 步的权重，在 CPU 上用 FP64 直接计算 64 个固定的总 $S^z=0$ 构型的网络原始振幅。对每种旋转和镜像操作，用振幅差的均方根除以原始振幅的均方根。全程 $A_1$ 组的相对差异最大约为 $1.5\times10^{-13}$，使用独立偏置的组在 7 种非恒等操作下约为 0.85% 到 11%。[全程 $A_1$ 普通训练](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261203_032029/) · [对称阶段 $A_1$ 普通训练](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261203_230542/)

一次密集注意力在每个头中计算 $N^2$ 个格点对，其中 $N=L^2$。按轨道展开后的输入数会同时影响采样、局域能量和导数计算。两个 $A_1$ 设置的整步耗时还取决于注意力层数、每批输入数、计算局域能量时的交换构型数，以及 MinSR 求解所占的时间。

普通训练时，两组每个构型都只送入网络一份，每头仍计算 100 × 100 个格点对。全程 $A_1$ 只把每头的独立偏置参数从 100 个减到 21 个。在 RTX 4090 上，Transformer 4 × 32 使用 1000 样本时，取各阶段末 100 步的耗时中位数，全程 $A_1$ 与对称阶段 $A_1$ 在普通训练中分别为 2.05 和 2.09 秒/步。在对称训练中，两组每个构型分别评估 2 和 16 个轨道成员，耗时分别为 3.94 和 29.71 秒/步。[全程 $A_1$ 对称训练](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261203_042919/) · [对称阶段 $A_1$ 对称训练](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261204_001511/)

### 是否需要两阶段训练

Chen & Heyl 的 MinSR 原论文先用周期 CNN 训练波函数，再按式 (29) 把训好的网络投影到点群和自旋反演扇区。论文补充材料估算了外部投影对采样、局域能量和求导开销的影响，未给出同一网络从头投影与后期开启投影的等时对照。同样的投影也可以从初始权重开始施加。仓库的对称训练入口按复现流程接收已有检查点。[MinSR 原论文 Methods 和补充材料](https://www.nature.com/articles/s41567-024-02566-1) · [对称训练入口](../examples_torch/workflows.py#L356)

Rende et al. 在同一个 10 × 10、$g=0.5$ 体系上，用样本空间 SR 训练 Deep ViT。先训练具有分块间平移对称性的网络，再继承权重，依次恢复单格点平移、旋转，最后加入镜像和自旋反演。图 1 展示了逐步加入投影并继续训练时的降能曲线。Nutakki et al. 用基于 MinSR 的 SPRING 优化 ConvNeXt，先训练内建平移对称性的网络，再依次加入旋转、完整点群和自旋反演。作者报告分阶段的前期迭代较便宜，优化也更稳定。这两组实验每次加入的对称性不同，无法据此判断全程 $A_1$ 的 Transformer 是否值得延后自旋反演。[Rende et al. 图 1](https://arxiv.org/html/2310.05715v2#S2.F1) · [Nutakki et al. 附录 C](https://arxiv.org/html/2505.03466v2#A3)

对全程 $A_1$ 的 4 × 32 Transformer，可以固定网络、初始权重和采样设置，只改变自旋反演投影的开启时机。一组从第一步就用投影后的振幅采样和更新，另一组沿用前 2000 步普通训练、后 1000 步对称训练。已有两阶段组的训练用时约 2.3 小时，按现有对称阶段的单步耗时估算，同样时间约可做 2000 步全程投影。两组都用投影后的波函数独立测量 $E/N$ 和局域能量方差，比较达到同一能量所需的时间。还可以对两阶段组的第 2000 步权重直接做投影测量，量出切换本身带来的能量变化，再看续训能降多少。[已有两阶段测量](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261203_053538/measurement.csv)

### 局部图案作为全局注意力的输入

`orbit v1` 和 `diamond v1` 都保留 100 个格点、标准的 $QK^{\mathsf T}$ 自注意力和逐点前馈，不含卷积。每个格点先把周围自旋编码成整数，再查可训练的嵌入表。旋转和镜像等价的局部图案共用一行。这样，第一层的中心查询就能区分两个上自旋在第一近邻中相邻还是相对，但词表不再单独记录每个图案的绝对朝向。[图案编码和网络实现](../quantax_torch/nn/transformer.py) · [CUDA 整数查表](../quantax_torch/nn/_attention_cuda.py)

| 版本 | 输入范围 | 词表大小 | 块数 | 宽度 | 头数 | 前馈宽度 | 参数量 | 对称阶段求值次数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `orbit v1` | 3 × 3 | 102 | 3 | 32 | 4 | 96 | 35,388 | 2 |
| `diamond v1` | 曼哈顿距离不超过 2 | 618 | 1 | 32 | 2 | 160 | 34,602 | 1 |

`orbit v1` 保留中心自旋的正负，在对称阶段显式投影自旋反演。`diamond v1` 包含中心、4 个第一近邻、4 个对角格点和 4 个轴向距离为 2 的格点。编码时把中心朝下的整个图案反转，因而每个 token 对全局自旋反演不变。两组均默认内置 $A_1$。对 `diamond v1` 来说，第二阶段只重启采样和继续优化，不再改变波函数扇区。减少求值次数的代价是相对朝向和自旋信息可能在进入注意力前就丢失，而且 34,602 个参数中有 19,776 个属于嵌入表，只有批次中出现的图案能更新相应行。[投影与训练流程](../examples_torch/workflows.py)

`--transformer-pool` 改变读出顺序，不改变参数量。默认先对每个格点和通道做非线性变换，再平均。开启后，每个通道先沿格点求和，乘以 $1/(5\sqrt{ND})$，再做非线性变换并平均通道，其中 $N$ 是每个分块原点的 token 数，$D$ 是块数。分母中的 5 用来抑制初始化时相干叠加造成的振幅波动。对 `diamond v1` 分别开启和关闭该选项，可以在相同初始参数下比较两种读出；重载权重时也须匹配这个选项。[参数和检查点配置](../examples_torch/run_pipeline.py) · [对称性与导数检查](../scripts/check_torch.py)

```bash
.venv/bin/python -m examples_torch.run_pipeline --architecture transformer \
  --transformer-input orbit --depth 3 --channels 32 --attention-heads 4 --transformer-ffn-width 96 \
  --max-parallel 1024 --local-energy-forward-batch 512 --jacobian-batch 1000 \
  --steps 2000 --symm-steps 1000 --measure-steps 100
.venv/bin/python -m examples_torch.run_pipeline --architecture transformer \
  --transformer-input diamond --depth 1 --channels 32 --attention-heads 2 --transformer-ffn-width 160 \
  --max-parallel 1024 --local-energy-forward-batch 512 --jacobian-batch 1000 \
  --steps 2000 --symm-steps 1000 --measure-steps 100 --transformer-pool
```

### 约 3.5 万参数的纯 Transformer 对照 (2026-12-14)

12 月 13–14 日先比较单格点 (`site`)、近邻特征 (`neighbors`) 和局部图案 (`orbit`、`diamond`) 输入，也试了先汇总再做非线性变换的读出。局部图案能减少部分投影开销，但 `diamond` 的能量偏高，先汇总的版本还出现了采样链长时间停留在 Néel 构型的问题。随后固定 `neighbors` 输入，在相近参数量下调整层数、宽度、注意力头数和前馈宽度。两层宽前馈版本出现数值失稳；四层 32 维模型比较了 2、4、8、16 头，本轮 8 头的能量最低。

下表选取三组全程内置 $A_1$ 的 8 头模型。`heads8` 是四层基准，`mid8` 减到三层并加宽前馈，两者的 8 都指注意力头数；`deep5` 增至五层并缩窄到 24 维，5 指层数。每步 1000 个样本，普通训练 2000 步、对称训练 1000 步，最后固定权重测量 100 轮。表中 $E/N$ 按自旋算符计，中心方差按 Pauli 总能量计。普通和对称两列为 RTX 4090 上的秒/步，分别预热 1 步后取 3 步中位数。[ResNet 历史精度基准](reproduction-results.md) · [分阶段计时脚本](../scripts/benchmark_torch_training.py)

| 模型 | 层数 × 宽度 | FFN | 参数量 | $E/N$ | 中心方差 | 普通 | 对称 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet | 16 × 16 | — | 34,944 | -0.497014 | 5.82 | 0.253 | 2.427 |
| mid8 | 3 × 32 | 110 | 35,266 | -0.495888 | 9.52 | 2.006 | 3.808 |
| heads8 | 4 × 32 | 64 | 35,008 | -0.495794 | 8.90 | 2.447 | 4.707 |
| deep5 | 5 × 24 | 88 | 35,120 | -0.494998 | 8.68 | 2.842 | 5.466 |

三组中 mid8 能量最低，deep5 方差最小，但都未超过 ResNet 历史精度基准，两阶段也都更慢。mid8 普通训练中采样和局域能量合计占约 93%。三组均只训练了一个种子，且中断后从检查点重新热化续训，不能据此断定最佳深度。后续优先做 10000 样本的 ResNet 实验。

## 运行与检查点

准备好环境后，从仓库根目录任选一条命令。两条命令都使用 $g=0.5$，当前默认依次运行 4000 步普通训练、2000 步对称训练和 100 轮测量，每步或每轮 1000 个样本。两种模型的权重均在 CPU 上生成后移到目标设备，初始化使用独立于采样的生成器。[PyTorch 安装说明](../README.md#python-311--pytorch-2100)

```bash
.venv/bin/python -m examples_torch.run_pipeline --architecture transformer --device cuda
.venv/bin/python -m examples_torch.run_pipeline --architecture conv-transformer --device cuda
```

在 RTX 4090 上运行 Transformer 4 × 32 的对称阶段 $A_1$ 组时，使用以下命令。种子、步长、样本数、热化与交换设置沿用全程满足 $A_1$ 的正式实验。[结构与参数量](#transformer-的结构) · [正式实验配置](#正式训练结果) · [阶段入口](../examples_torch/run_pipeline.py)

```bash
.venv/bin/python -m examples_torch.run_pipeline --architecture transformer --no-built-in-a1 \
  --device cuda:0 --depth 4 --channels 32 --attention-heads 4 \
  --seed 2347 --step-size 0.001 --nsamples 1000 --reweight 1 --eigh-backend default \
  --max-parallel 1024 --local-energy-forward-batch 512 --jacobian-batch 1000 \
  --steps 2000 --symm-steps 1000 --measure-steps 100
```

训练默认以 `--reweight 1.0` 采样，并用重要性权重恢复按振幅模平方计算的期望。可在两个训练阶段统一改用 `--reweight 2.0`，直接按振幅模平方采样。固定权重测量使用 2.0。两阶段训练默认使用固定步长 0.001。减少 `--steps`、`--symm-steps` 和 `--measure-steps` 可以缩短短跑，初始热化由 `STAGES` 中各阶段的 `thermal_steps` 独立设置，`sweep_steps` 控制每步或每轮的交换提议数。[三阶段入口](../examples_torch/run_pipeline.py) · [训练默认值和诊断选项](pytorch-migration-plan.md#安装和运行)

ResNet 显式传入参照的 `--depth` 和 `--channels`。卷积 Transformer 的 `--depth` 是卷积层数，`--attention-blocks` 和 `--attention-heads` 分别指定插入的块数和每块的头数。Transformer 的 `--depth` 是 Transformer 块数。使用中档时可沿用基准批量，大档可按模型和阶段选择雅可比批次。模型参数示例如下。[模型配置](#体系与模型选择) · [RTX 4090 批量建议](#批量建议)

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

CUDA 上默认局域能量批量受 `--max-parallel` 限制，并按完整轨道向下取整。前向上限为 1024 时，卷积 Transformer 的对称阶段每批容纳 64 个构型。Transformer 在启用局域能量 CUDA Graph 时默认将局域能量批量限制在 512 个轨道成员，对称训练采用全程 $A_1$ 时每批容纳 256 个构型，采用对称阶段 $A_1$ 时每批容纳 32 个。CUDA 下，$L\leq10$、通道数至多为 32 且注意力头数至多为 4 的两种 Transformer 默认前向上限为 1024，更宽或更大的模型默认用 128。遇到显存不足时，先根据日志确认发生在局域能量还是雅可比计算，再调低对应批量。CPU 上的雅可比分批描述每次求导用几个采样构型，线程数由 PyTorch 和运行环境决定。[前向与分批配置](../examples_torch/run_pipeline.py) · [CUDA 路径与日志](../examples_torch/workflows.py)

两种 Transformer 都使用二维周期方格、实参数和实振幅。命令行管线要求偶数边长，通道数须能被注意力头数整除。[模型约束](../quantax_torch/nn/transformer.py) · [管线参数校验](../examples_torch/run_pipeline.py)

对称训练和测量各自读取上一阶段的最终 `.pt` 权重。单独运行时传入相同的架构、深度、通道数、注意力头数、末层激活和晶格尺寸。卷积 Transformer 还需匹配卷积核大小和注意力块数。Transformer 对称阶段 $A_1$ 组在两个入口都传入 `--no-built-in-a1`。以下以默认的 Transformer 为例，`ordinary_checkpoint` 和 `symmetric_checkpoint` 分别指向对应的最终权重。

```bash
.venv/bin/python -m examples_torch.train_symm --architecture transformer --param-file "$ordinary_checkpoint"
.venv/bin/python -m examples_torch.measure --architecture transformer --param-file "$symmetric_checkpoint"
```

用 `--from-checkpoint` 可以在管线中跳过普通训练，从已有权重开始对称训练。`--initial-weights` 则从给定权重运行全部三个阶段。仓库自带的 `.eqx` 和测量预设 `--network-idx` 对应 ResNet。输出默认写在 `runs/<system>/<timestamp>/`，训练阶段生成日志、PDF 和权重，测量阶段生成 `measurement.log`、`measurement.csv` 和 `summary.json`。控制台在每个阶段开始时打印日志路径。[对称训练入口](../examples_torch/train_symm.py) · [测量入口](../examples_torch/measure.py)

原地续训对称阶段时，用 `--resume-in-place --from-checkpoint` 指定该阶段最后一个 `.pt` 检查点，用 `--symm-steps` 指定剩余步数。续训重新热化采样链，沿用原目录、日志和累计步数。测量读取续训后的最终权重，并写入独立目录。[管线接续](../examples_torch/run_pipeline.py#L250) · [检查点保存](../quantax_torch/state/variational.py#L214)

## 验收与架构对照

下面的固定输入检查在 4 × 4 周期方格上验证平移和投影、检查点重载、局域能量以及 MinSR 分块雅可比，并检查更新有限且确实改变参数。Transformer 还比较了内置点群对称性加两项自旋反演求值，与显式展开 16 个版本所得的振幅。[检查脚本](../scripts/check_torch.py)

```bash
.venv/bin/python -m scripts.check_torch --transformer
.venv/bin/python -m scripts.check_torch --pure-transformer
.venv/bin/python -m scripts.check_torch --cuda-fast-paths
```

两种模型均通过 10 × 10 CUDA 三阶段短跑，每阶段使用 16 个样本，完成 2 步普通训练、2 步对称训练和 3 轮固定权重测量。每个阶段使用 4 次热化提议和每步或每轮 2 次交换提议。检查点能跨阶段加载，能量与中心方差均为有限值。这些短跑用于验证运行流程，架构精度和长时间训练稳定性需要单独评估。

Transformer 的旧初始化使用标准差为 0.1 的相对位置偏置。在固定总磁化的体系里，首层 token 只由单个上下自旋决定，近乎均匀的初始空间偏置使不同构型的振幅接近。故障批次的 Gram 谱含有大量小特征值，伪逆在首步放大了更新，导致次步的波函数和局域能量出现非有限值。在故障快照的同一批 1000 个构型上复算，保留其余初始参数和 0.001 的步长，新初始化将首步参数更新的二范数从约 318 降到 3.18，更新后这批构型的波函数和局域能量均有限。此改动作用于从随机权重开始的 Transformer，旧检查点继续加载已保存的偏置。[初始化实现](../quantax_torch/nn/transformer.py#L34) · [默认步长回归检查](../scripts/check_torch.py)

新初始化在 RTX 4090 上使用默认的 10 × 10 方格、种子 2347、每步或每轮 1000 个样本及默认热化和交换次数，通过了步长 0.001 的三阶段短跑。25 步普通训练、15 步对称训练和 3 轮测量记录的能量和方差均有限，两个阶段的最终检查点也通过了有限值检查。[三阶段运行入口](../examples_torch/run_pipeline.py)

比较架构时，在同一参数档内统一哈密顿量、最终测量扇区、采样指数、测量协议和种子集合，并报告相同总 GPU 时间下独立测量的每格点能量、统计误差和中心方差。分项计时记录采样、局域能量和 MinSR 的耗时，用于估计点群投影的计算代价。[训练分项基准](../scripts/benchmark_torch_training.py)

测量摘要中的 `energy_per_site` 使用仓库的 Pauli 矩阵约定，`variance` 是总能量的中心方差。与自旋算符口径的论文数据比较时，每格点能量除以 4，总能量方差除以 16。若文献报告每格点方差，还需按其归一化定义换算。方差和测量均值的统计误差应分别报告。[复现结果与论文口径](reproduction-results.md)

### 正式训练结果

各组均使用种子 2347 和步长 0.001，并在同一对称性扇区做 100 轮固定权重测量。训练设置依次列出普通训练 + 对称训练步数和样本数。$E/N$ 采用自旋算符口径，总能量和中心方差采用 Pauli 口径。[模型规格](#体系与模型选择) · [能量与方差换算](project-overview.md#能量与方差换算)

| 设备, 实现 | 训练设置 | 网络 | $E/N$ | $\Delta(E/N)$ | 总能量 | 中心方差 | 方差变化 | 总耗时 | 归档 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| RTX 4070 Ti, PyTorch | 2000 + 1000, 1000 | ResNet 16 × 16 | -0.49701357 | — | -198.805428 | 5.8211 | — | 3.1 小时 | [普通](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261121_123654/) / [对称](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261121_130358/) / [测量](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261121_152043/) |
| RTX 4090, PyTorch | 2000 + 1000, 1000 | 卷积 Transformer 16 × 16 | -0.49695751 | $+5.61\times10^{-5}$ | -198.783004 | 4.9060 | -15.7% | 2 小时 | [普通](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261202_155830/) / [对称](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261203_014215/) / [测量](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261203_030134/) |
| RTX 4090, PyTorch | 2000 + 1000, 1000 | Transformer 4 × 32 (全程 $A_1$) | -0.49460396 | $+2.41\times10^{-3}$ | -197.841583 | 9.6337 | +65.5% | 2.5 小时 | [普通](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261203_032029/) / [对称](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261203_042919/) / [测量](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261203_053538/) |
| RTX 4090, PyTorch | 2000 + 1000, 1000 | Transformer 4 × 32 | -0.49502584 | $+1.99\times10^{-3}$ | -198.010334 | 9.0870 | +56.1% | 11.6 小时 | [普通](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261203_230542/) / [对称](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261204_001511/) / [测量](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261204_083657/) |
| RTX 4090, PyTorch | 2000 + 1000, 1000 | Transformer 4 × 32 (近邻) | -0.49546789 | $+1.55\times10^{-3}$ | -198.187156 | 8.4465 | +45.1% | 11.9 小时 | [普通](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261205_165908/) / [对称](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261205_210704/) / [测量](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261206_150340/) |
| RTX 4090, PyTorch | 2000 + 1000, 1000 | Transformer 8 × 24 | -0.49440466 | $+2.61\times10^{-3}$ | -197.761865 | 13.2942 | +128.4% | 23.2 小时 | [普通](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261204_104158/) / [对称](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261204_132154/) / [测量](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261205_085919/) |

$\Delta(E/N)$ 为各组减去首行 ResNet 基准的能量差，方差变化为相对该基准的百分比。总耗时对应各行所列的设备和实现，同卡性能见整步基准。[已完成的复现](reproduction-results.md#已完成的复现) · [RTX 4090 整步基准](#rtx-4090-整步基准)

### 影响收敛的因素

ResNet 和卷积 Transformer 用 3 × 3 周期卷积直接提取近邻特征。全程 $A_1$ 的逐格点 Transformer 在首块对四个第一近邻共享位置偏置。当四个第一近邻恰有两个上自旋时，它们相邻或相对时对中心查询的合计贡献相同。4 × 32 加入近邻输入后，固定权重的 $E/N$ 降低 $4.42\times10^{-4}$，中心方差从 9.0870 降到 8.4465。[逐格点嵌入和位置偏置](../quantax_torch/nn/transformer.py) · [近邻输入实现](../quantax_torch/nn/transformer.py#L215)

4 × 32 改为在对称阶段加入 $A_1$ 后，$E/N$ 降低 $4.22\times10^{-4}$，对称阶段每个构型评估的轨道成员由 2 个增至 16 个。采用相同投影设置时，8 × 24 的 $E/N$ 比 4 × 32 高 $6.21\times10^{-4}$，中心方差高约 46%。前一项对照同时改变偏置共享和投影时机，后一项同时改变块数和特征宽度。结果来自种子 2347。[对称性与计算成本](#对称性与计算成本) · [Transformer 的结构](#transformer-的结构)

## CUDA 实现与性能

参数量相近时，3 × 3 卷积一次读取 9 个位置，全局注意力的每个头为每个查询读取全部 100 个格点。用 PyTorch 原有算子计算注意力时，点积分数、加入位置偏置后的分数和 softmax 权重会依次写出。采样每步做 200 次交换提议，局域能量还要对每个反平行键的连接构型求值，因此前向的中间张量和调度开销会重复付出。对称阶段的代价还受轨道大小影响。[注意力实现](../quantax_torch/nn/transformer.py) · [交换采样](../quantax_torch/sampler/metropolis.py) · [局域能量](../quantax_torch/operator/common_operators.py)

卷积 Transformer 复用 ResNet 的周期卷积核和卷积参数的逐样本反向。两类 Transformer 使用融合注意力，采样先筛去同向自旋提议，并在适用配置下用 CUDA Graph 重放采样和局域能量计算。大雅可比可缓存到主存，按参数列分批读回 GPU 构造 FP64 Gram 和计算更新。[注意力实现](../quantax_torch/nn/_attention_cuda.py) · [采样重放](../quantax_torch/sampler/metropolis.py) · [MinSR 雅可比缓存](../quantax_torch/optimizer/minsr.py)

### 头宽与 CUDA 融合

4 × 32 和 8 × 24 每块都有 4 个头，每头的 $Q$、$K$、$V$ 向量分别为 8 维和 6 维。头宽决定点积累加的项数，两种网络每头的注意力矩阵都是 100 × 100。[多头注意力实现](../quantax_torch/nn/transformer.py#L67)

RTX 4090 上，8 × 24 的注意力从只融合缩放、位置偏置和 softmax 改为完整融合后，512 和 1024 个固定构型的波函数前向分别从 21.13 降到 14.58 毫秒/批、从 42.61 降到 29.29 毫秒/批，均减少约 31%。两条路径使用同一检查点，振幅逐位一致。计时取 5 组的中位数，每组连续 12 次前向，与对称训练同卡运行。[CUDA 数值检查](../scripts/check_torch.py) · [前向计时所用权重](../runs/j1j2_square_10x10_J1-1_J2-0.5/20261204_104158/params_2000.pt)

同卡用 1000 样本做整步对照，普通训练从 4.78 降到 3.38 秒/步，约少 29%，对称训练从 71.91 降到 49.94 秒/步，约少 31%。每个阶段的两条路径使用相同的检查点，普通阶段每个构型评估 1 个轨道成员，对称阶段评估 16 个。前向、局域能量和雅可比分批分别为 1024、512、1000。普通训练取 3 步中位数，对称训练测 1 步。[RTX 4090 计时日志](../runs/benchmarks/transformer-optimization/8x24-4090.fArzcu/)

Transformer 的投影、归一化、前馈和读出沿用 PyTorch。接近波函数零点时，局域能量中的 $\psi(s^\prime)/\psi(s)$ 会放大振幅的舍入差异。RTX 4090 上用已训练权重对照，融合注意力与 PyTorch 在 10000 个固定构型上的振幅逐位一致，局域能量最大绝对差为 $4.55\times10^{-13}$，参数更新相对二范数差约为 $5.19\times10^{-12}$。卷积 Transformer 也核对了振幅、局域能量、雅可比和更新量。[CUDA 回归入口](../scripts/check_torch.py)

10000 样本的 ResNet 改用 FP64 SYRK 只省约 0.18 秒/步，Transformer 换用该后端时更新超出固定输入容差，因此均沿用分块 GEMM。所有对照使用完整样本，中心化、FP64 Gram 和原伪逆保持相同。[Gram 后端](../quantax_torch/optimizer/_cuda_gram.py) · [MinSR 求解](../quantax_torch/optimizer/solver.py)

### 适配其他注意力形状

Transformer 的完整融合用于 CUDA 计算能力为 8.9 或 12.0 的设备，支持 100 个 token 的 IEEE FP32 标准注意力前向。头数为正整数，通道数须能被头数整除，否则会报出通道数和头数。批量按送入注意力的轨道成员计，可超过 1024。MinSR 求雅可比仍用自动微分，卷积 Transformer 使用独立的融合路径。[默认分派](../quantax_torch/nn/_attention_cuda.py#L75) · [管线参数校验](../examples_torch/run_pipeline.py#L92)

每头 2–32 维时，批量乘头数至少为 2 才启用完整融合。每头 33–96 维时，乘积至少为 512。核每次读取 16 个通道，累加 $QK^{\mathsf T}$ 后做一次 softmax，再分块输出对 $V$ 的加权结果。100 个 token 的 FP32 前向在头宽或批量不满足融合条件时，由 PyTorch 计算两次矩阵乘法，中间使用融合 softmax。2 × 2 分块后的 25 个 token 和分解注意力使用 PyTorch 算子，可重放局域能量的 CUDA Graph。[注意力核](../quantax_torch/nn/_attention_cuda.py#L127) · [CUDA 分派](../examples_torch/workflows.py#L57)

下表在 RTX 4090 上测单层注意力，单位为毫秒/批。基线已融合缩放、位置偏置和 softmax。每组 CUDA Graph 重放 24 次，交替测 5 组取中位数。[RTX 4090 日志](../runs/benchmarks/transformer-optimization/general-attention.VMw7zh/rtx4090-dispatch.log) · [RTX 5060 Ti 日志](../runs/benchmarks/transformer-optimization/general-attention.VMw7zh/rtx5060ti-dispatch.log)

| 通道 | 头数 | 头宽 | 512 个输入 | 1537 个输入 |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 3 | 8 | 0.343 → 0.152 | 1.112 → 0.443 |
| 35 | 7 | 5 | 0.801 → 0.343 | 2.538 → 1.017 |
| 48 | 2 | 24 | 0.265 → 0.154 | 0.972 → 0.441 |
| 96 | 2 | 48 | 0.349 → 0.202 | 1.357 → 0.588 |
| 192 | 2 | 96 | 0.636 → 0.356 | 2.115 → 1.067 |

表中配置在 512 个输入时耗时少约 42%–57%，在 1537 个输入时少约 50%–60%。小批量的耗时也取决于头数和头宽，部分配置会变慢。用 8 × 24 的普通和对称训练检查点在两张卡上核对，1537 个固定构型的振幅逐位一致。在其中 32 个构型上，局域能量最大绝对差为 $1.76\times10^{-12}$，参数更新相对二范数差不超过 $4.33\times10^{-13}$。[CUDA 数值检查](../scripts/check_torch.py) · [RTX 4090 检查日志](../runs/benchmarks/transformer-optimization/general-attention.VMw7zh/rtx4090-check.log) · [RTX 5060 Ti 检查日志](../runs/benchmarks/transformer-optimization/general-attention.VMw7zh/rtx5060ti-check.log)

### RTX 4090 整步基准

两条路径都在同一张 RTX 4090 上运行。表中箭头从 PyTorch 基线指向 CUDA 优化版。基线用 PyTorch 原有的 GPU 算子计算波函数，优化版用仓库中的融合 CUDA 核计算波函数，并在适用阶段用 CUDA Graph 重放采样和局域能量计算。两条路径使用相同的求导后端和分批设置，两种 Transformer 均跳过同向自旋提议。[分项计时入口](../scripts/benchmark_torch_training.py)

普通和对称基准各自用种子 2347 初始化，采样指数为 1.0，热化 20 次，每步尝试交换 200 次。对照固定权重，计时包括采样、局域能量、雅可比和 MinSR 求解。1000 样本通常预热 1 步后取 2 步耗时中位数，小档普通阶段取 16 步，中、大档卷积 Transformer 记录首步耗时。

前向与局域能量批量按轨道成员计。ResNet 使用 4096/4096，卷积 Transformer 使用 1024/1024，Transformer 的 16 × 16 参数档使用 1024/512，其余两档使用 512/512。三个参数档的 `jacobian_batch` 依次为 1000、256 和 128，表示 GPU 每批对多少个采样构型求导。MinSR 的 Gram 需要任意两个样本的导数内积，包括分在不同批次的样本。当前实现把每批导数按参数分块汇集，再用每个参数块的全样本导数累加 Gram。[批量选项](../examples_torch/run_pipeline.py) · [雅可比分批与 Gram](../quantax_torch/optimizer/minsr.py#L282)

表中耗时单位为秒/步。10000 样本的两条路径分别计时第一个完整训练步的采样、局域能量和 MinSR，含首次 CUDA Graph 捕获。10000 样本的 FP64 Gram 为 800 MB，1000 样本为 8 MB。30 × 64 档在 10000 样本下，完整的 FP32 雅可比约占 43–46 GB，超出 RTX 4090 的 24 GB 显存。PyTorch 基线和 CUDA 优化版都把导数存到系统内存（RAM），构造 Gram 和计算参数更新时逐块传回 GPU。该档普通阶段沿用原 PyTorch 基线，表中提速包含优化版缩小读回分块的收益。对称阶段的两条路径均采用缩小后的分块。[MinSR 雅可比和 Gram](../quantax_torch/optimizer/minsr.py)

| 参数档 | 网络 | 普通 1000 | 对称 1000 | 普通 10000 | 对称 10000 |
| --- | --- | ---: | ---: | ---: | ---: |
| 16 × 16 | ResNet | 0.66 → 0.28 | 7.63 → 2.45 | 15.00 → 10.57 | 83.02 → 32.71 |
| 16 × 16 | 卷积 Transformer | 1.50 → 0.38 | 19.44 → 4.28 | 21.47 → 12.02 | 201.14 → 49.96 |
| 16 × 16 | Transformer | 3.48 → 1.88 | 6.83 → 3.56 | 41.65 → 25.71 | 74.40 → 42.43 |
| 16 × 32 | ResNet | 1.70 → 0.63 | 21.93 → 6.06 | 44.36 → 25.46 | 242.12 → 91.14 |
| 16 × 32 | 卷积 Transformer | 4.01 → 2.54 | 43.52 → 12.49 | 70.96 → 52.38 | 471.76 → 161.88 |
| 16 × 32 | Transformer | 6.51 → 3.36 | 12.67 → 6.38 | 109.08 → 77.58 | 171.01 → 107.99 |
| 30 × 64 | ResNet | 9.67 → 3.17 | 123.60 → 29.45 | 734.42 → 163.03 | 1388.65 → 437.31 |
| 30 × 64 | 卷积 Transformer | 11.13 → 5.94 | 142.50 → 50.79 | 701.98 → 185.73 | 1553.15 → 650.45 |
| 30 × 64 | Transformer | 23.84 → 11.19 | 46.18 → 20.87 | 763.65 → 244.20 | 597.91 → 340.27 |

整步提速在 1000 样本下约为 1.58–4.54 倍，在 10000 样本下约为 1.35–4.50 倍。以 16 × 16 卷积 Transformer 的对称阶段为例，按表中的单步耗时估算，跑 1000 步在两种样本数下分别能省约 4.2 小时和 42 小时 (1.7 天)。1000 样本的单步耗时中，采样由 6.43 降至 1.43 秒，局域能量由 12.71 降至 2.54 秒，雅可比和 MinSR 求解合计约 0.31 秒。

30 × 64 档的 10000 样本普通阶段使用较小的主存读回块后，三个网络的 PyTorch 峰值分配均约为 4.8 GiB。[参数分块实现](../quantax_torch/optimizer/minsr.py#L313)

### RTX 4090 前向基准

九个配置用相同的随机种子生成固定构型，在 RTX 4090 上交替运行 PyTorch 基线和 CUDA 优化版的波函数前向。每轮对表头指定数量的构型求值一次，包含轨道展开和振幅聚合。每条路径预热 1 轮，取随后 3 轮耗时的中位数。表中单位为毫秒/轮。[波函数批处理](../quantax_torch/state/variational.py)

| 参数档 | 网络 | 普通 1000 | 对称 1000 | 普通 10000 | 对称 10000 |
| --- | --- | ---: | ---: | ---: | ---: |
| 16 × 16 | ResNet | 2.07 → 1.07 | 25.30 → 8.51 | 15.75 → 5.44 | 237.94 → 76.73 |
| 16 × 16 | 卷积 Transformer | 4.19 → 1.32 | 64.44 → 16.84 | 39.60 → 11.59 | 613.97 → 190.14 |
| 16 × 16 | Transformer | 11.00 → 6.15 | 21.79 → 11.90 | 105.63 → 54.92 | 211.23 → 109.86 |
| 16 × 32 | ResNet | 3.59 → 1.53 | 70.47 → 18.59 | 42.66 → 11.67 | 699.41 → 184.23 |
| 16 × 32 | 卷积 Transformer | 8.78 → 2.77 | 134.55 → 37.13 | 83.58 → 23.50 | 1344.70 → 368.01 |
| 16 × 32 | Transformer | 20.50 → 10.59 | 40.82 → 21.02 | 198.56 → 97.27 | 397.27 → 194.22 |
| 30 × 64 | ResNet | 19.43 → 6.10 | 400.68 → 90.51 | 244.19 → 56.48 | 3984.53 → 887.49 |
| 30 × 64 | 卷积 Transformer | 29.19 → 10.38 | 448.68 → 157.10 | 281.28 → 97.24 | 4506.63 → 1548.64 |
| 30 × 64 | Transformer | 73.20 → 31.15 | 145.19 → 62.54 | 726.08 → 311.52 | 1453.45 → 623.05 |

前向提速在 1000 样本下约为 1.79–4.43 倍，在 10000 样本下约为 1.92–4.49 倍。以 16 × 16 卷积 Transformer 的对称前向为例，按表中的每轮耗时估算，跑 1000 轮在两种样本数下分别能省约 1 分钟和 7 分钟。振幅通过固定输入对照，三档 Transformer 的振幅与 PyTorch 基线逐位一致。[CUDA 数值检查](../scripts/check_torch.py)

### 新结构整步耗时

在 RTX 4090 上比较 10 × 10、$g=0.5$、4 × 32、4 头的各组结构。两段分别从种子 2347 的初始权重开始，每步 1000 样本和 200 次交换提议。普通阶段热化 2000 次，对称阶段热化 200 次并加入自旋反演投影，各预热 1 步后取 3 步的整步中位数。每组的前向、局域能量和雅可比分批分别为 1024、512、1000。单位为秒/步，括号内是相对同阶段基线的耗时变化。[基准脚本](../scripts/benchmark_torch_training.py) · [基准日志](../runs/benchmarks/transformer-optimization/variants-4090.a46pck/)

| 输入 | 注意力 | 普通训练 | 对称训练 |
| --- | --- | ---: | ---: |
| 单格点 | 标准 | 1.89 | 3.62 |
| 近邻特征 | 标准 | 1.95 (+3%) | 3.72 (+3%) |
| 近邻特征 | 分解 | 1.38 (-27%) | 2.62 (-28%) |
| 2 × 2 分块 | 标准 | 2.58 (+37%) | 5.04 (+39%) |
| 2 × 2 分块 | 分解 | 1.37 (-27%) | 2.58 (-29%) |

分块改用分解注意力后，两阶段的整步耗时均减少约一半。采用 96 维前馈的分块 + 分解注意力版在普通训练中失稳，实验止于普通训练。[分块版训练曲线](../runs/diagnostics/j1j2_square_10x10_J1-1_J2-0.5/20261205_184343/energy_rolling.pdf)

同样在 RTX 4090 用 1000 样本测普通训练，另比较 8 × 24、6 × 32 和 4 × 48。各组从相同种子起跑，并使用与原 8 × 24 相同的对称阶段 $A_1$ 设置。其余配置沿用上表普通阶段。表中的 8 × 24 基线已启用头宽 6 的完整融合，并从初始权重起跑。前文 3.38 秒/步的 CUDA 对照则加载第 2000 步权重，采样构型和交换接受情况会随权重变化。[多尺寸基准日志](../runs/benchmarks/transformer-optimization/8x24-4090.fArzcu/)

| 网络 | 头数 | 输入 | 注意力 | 秒/步 |
| --- | ---: | --- | --- | ---: |
| 8 × 24 | 4 | 单格点 | 标准 | 3.14 |
| 8 × 24 | 4 | 近邻特征 | 标准 | 3.19 |
| 8 × 24 | 4 | 近邻特征 | 分解 | 2.06 |
| 8 × 24 | 4 | 2 × 2 分块 | 标准 | 4.43 |
| 8 × 24 | 4 | 2 × 2 分块 | 分解 | 2.01 |
| 6 × 32 | 4 | 2 × 2 分块 | 分解 | 1.91 |
| 4 × 48 | 6 | 2 × 2 分块 | 分解 | 1.82 |

在 8 × 24 内，近邻输入使标准注意力每步多花约 2%，分块加分解注意力使每步少花约 36%。采用同样的分块与分解注意力时，6 × 32 和 4 × 48 的普通整步耗时更短。两组同时改变了深度和特征宽度，4 × 48 还增加了头数。

### 雅可比分批

在 RTX 4090 上用 10 × 10、$g=0.5$ 体系调节三种 30 × 64 参数档网络的 `jacobian_batch`。每组先用种子 2347 初始化网络和采样器，固定权重、构型以及由局域能量构造的 MinSR 右端项，再用同一套 FP64 Gram 和伪逆对照。每个新批次开始前清理 PyTorch 未使用的显存缓存。1000 样本试了 128/256/512/1000，通过逐元素更新对照的批次测 3 次，表中取中位数。10000 样本的普通阶段以 128 为参照，每个候选各测 1 次。表中耗时只包含求导、Gram、求解和计算更新量，单位为秒/步。[雅可比分批和求解](../quantax_torch/optimizer/minsr.py#L285)

| 网络 | 普通 1000 | 对称 1000 | 普通 10000 |
| --- | ---: | ---: | ---: |
| ResNet | 1.371 → 1.290 (1000) | 2.296 (128) | 145.63 → 141.63 (1000) |
| 卷积 Transformer | 1.474 → 1.418 (1000) | 3.246 (128) | 156.34 → 152.65 (1000) |
| Transformer | 1.605 (128) | 1.865 (128) | 147.25 (128) |

箭头左侧为批次 128，括号内为所列结果对应的批次。1000 样本的普通阶段，ResNet 和卷积 Transformer 用批次 1000 时更新逐位一致，MinSR 分别快约 6.0% 和 3.8%。10000 样本的首个完整普通训练步，两者改用批次 1000 的耗时变化均小于 0.4%。逐格点 Transformer 的较大批次有参数分量超出逐元素容差（`rtol=3e-4`，`atol=1e-5`），建议用 128。[整步基准](#rtx-4090-整步基准) · [雅可比分批日志](../runs/benchmarks/transformer-optimization/jacobian-batch-4090/)

### 批量建议

RTX 4090 上的 10 × 10、$g=0.5$ 三模型实验可从下面的设置开始。前向列为 `max_parallel`，局域能量列为 `local_energy_forward_batch`，两者按轨道成员计。雅可比批次按采样构型计。[整步基准](#rtx-4090-整步基准) · [雅可比分批](#雅可比分批)

| 网络 | 前向 | 局域能量 | 雅可比 16 × 16 | 雅可比 16 × 32 | 雅可比 30 × 64 |
| --- | ---: | ---: | ---: | ---: | --- |
| ResNet | 4096 | 4096 | 1000 | 256 | 普通 1000 样本用 1000，其余用 128 |
| 卷积 Transformer | 1024 | 1024 | 1000 | 256 | 普通 1000 样本用 1000，其余用 128 |
| Transformer | 小档 1024，其余 512 | 512 | 1000 | 256 | 128 |

小、中两档的雅可比批次沿用整步基准。大档的 10000 样本对称阶段也沿用基准批次 128。当前 CUDA 训练入口省略 `jacobian_batch` 时会请求 1000。运行三阶段管线时，可在 `STAGES` 的 `train` 和 `train_symm` 条目分别填入表中的值，单独运行时用 `--jacobian-batch` 指定。固定权重测量沿用表中的前向和局域能量批量。[管线配置](../examples_torch/run_pipeline.py#L16) · [CUDA 训练入口](../examples_torch/workflows.py#L348)
