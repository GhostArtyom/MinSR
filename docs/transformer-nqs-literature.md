# Transformer 神经网络量子态的文献架构

本文逐篇拆解 18 篇 Transformer 波函数论文，包括仓库已有笔记中的 9 篇和本轮补查的 9 篇。沿着一张构型，可以依次看每个 token 包含什么、token 如何交换信息、网络输出怎样变成波函数振幅，以及作者在哪一步处理采样和对称性。以当前 10 × 10 方格为例，本仓库的 Transformer 用 100 个格点 token、随构型变化的双向注意力和可变号的实振幅读出。[本仓库的架构](transformer-nqs-architectures.md#仓库中的两种-transformer) · [预训练文献笔记](nqs-subspace-pretraining.md#已有工作) · [参考态调研](nqs-pretraining-reference-states-survey.md)

## 基态能量对照

- **优先阅读。** Deep ViT、CTWF 和 PITQS 都报告了 10 × 10 周期方格、$J_2/J_1=0.5$ 的基态能量。它们分别对应分块与因子化注意力、卷积与动态注意力、跨层共享权重。和本仓库的结果并排看时，注意各组的参数量、采样和对称性设置。[Deep ViT](#rende-et-al-deep-vit) · [CTWF](#chen-et-al-ctwf) · [PITQS](#yamazaki-et-al-pitqs) · [本仓库的复现结果](reproduction-results.md#已完成的复现)
- **补充能量参照。** HQT 报告了同体系从 8 × 8 迁移到 10 × 10 后的结果，包含目标尺寸上的优化。Spatial Attention 给出了 20 × 20 同哈密顿量的变分能量和零方差外推值，可以参考尺寸扩展和距离衰减注意力。[HQT](#guo-et-al-hqt) · [Spatial Attention](#viteritti-et-al-spatial-attention)
- **按方法查阅。** ViT 微调和 FNQS 适合查跨耦合复用，前者的二维部分主要比较自旋结构因子，后者的二维主图侧重相图和序参量。TQS、LPTF 和 Lange et al. 可参考自回归采样与预训练。长程 Ising 和 Kagome ViT 分别提供一维长程混合与不同晶格的对称化例子。[ViT 微调](#rende-et-al-vit-微调) · [FNQS](#rende-et-al-fnqs) · [TQS](#zhang--di-ventra-tqs) · [LPTF](#sprague--czischek-lptf) · [量子数据混合训练](#lange-et-al-量子数据混合训练) · [长程 Ising](#roca-jerat-et-al-长程-ising) · [Kagome ViT](#raikos-et-al-kagome-vit)
- **本课题可先略读。** 含时量子态的重点是实时演化和态制备。Hubbard 反流、辅助层模型、Psiformer、TorFormer 和物理参考基底也涉及基态能量，但各自的网络设计服务于电子占据、费米子交换符号、连续坐标或物理基底选择。它们对当前自旋方格的能量对照较间接。[含时量子态](#van-de-walle-et-al-含时量子态) · [Hubbard 反流](#gu-et-al-hubbard-反流) · [辅助层模型](#rende-et-al-辅助层模型) · [Psiformer](#von-glehn-et-al-psiformer) · [TorFormer](#dai-et-al-torformer) · [物理参考基底](#sobral-et-al-物理参考基底)

## 架构速查

| 论文 | token | 空间混合 | 波函数读出 |
| --- | --- | --- | --- |
| [Deep ViT](#rende-et-al-deep-vit) | 自旋块 | 相对位移权重 | 复数对数振幅 |
| [CTWF](#chen-et-al-ctwf) | 格点卷积特征 | 周期卷积和双向注意力 | 复振幅 |
| [PITQS](#yamazaki-et-al-pitqs) | 自旋块 | 跨层共享的因子化注意力 | 复数对数振幅 |
| [HQT](#guo-et-al-hqt) | 方格自旋序列 | 带二维位置编码的因果注意力 | 条件概率和残余相位 |
| [Spatial Attention](#viteritti-et-al-spatial-attention) | 自旋块 | 距离衰减的注意力 | 全局聚合后读出振幅 |
| [ViT 微调](#rende-et-al-vit-微调) | 自旋块 | 相对位移权重 | 复数 RBM 读出 |
| [FNQS](#rende-et-al-fnqs) | 自旋块和耦合 | 条件化的 ViT 特征 | 给定耦合的复振幅 |
| [TQS](#zhang--di-ventra-tqs) | 条件前缀和单格点自旋 | 因果注意力 | 条件概率和相位 |
| [LPTF](#sprague--czischek-lptf) | 大自旋块 | 因果注意力和块内 RNN | 子块条件概率 |
| [量子数据混合训练](#lange-et-al-量子数据混合训练) | 二维自旋块 | 因果注意力 | 块条件概率和相位 |
| [长程 Ising](#roca-jerat-et-al-长程-ising) | 一维自旋块 | 循环位移权重 | 正实振幅 |
| [Kagome ViT](#raikos-et-al-kagome-vit) | 按晶胞组织的自旋块 | 平移等变注意力 | 实振幅 |
| [Hubbard 反流](#gu-et-al-hubbard-反流) | 格点电子占据 | 双向注意力 | 行列式之和 |
| [辅助层模型](#rende-et-al-辅助层模型) | 格点占据和局域自旋 | 因子化注意力 | 构型依赖的 Slater 行列式 |
| [Psiformer](#von-glehn-et-al-psiformer) | 连续空间的电子 | 双向注意力 | Jastrow 因子乘行列式和 |
| [TorFormer](#dai-et-al-torformer) | 电子和电子对 | 基于相对位移的注意力 | 指定总动量的行列式波函数 |
| [物理参考基底](#sobral-et-al-物理参考基底) | 轨道占据 | 因果注意力 | 参考态加正交分量 |
| [含时量子态](#van-de-walle-et-al-含时量子态) | 时间和自旋序列 | 时间编码和因果解码 | 给定时间的振幅和相位 |

## Rende et al. Deep ViT

A simple linear algebra identity to optimize large-scale neural network quantum states · [Communications Physics 7, 260 (2024)](https://www.nature.com/articles/s42005-024-01732-4)

**输入。** 将二维自旋构型切成不重叠的 $b\times b$ 小块，展平后用同一个线性层嵌入。10 × 10 方格取 $b=2$，所以输入是 25 个 72 维 token。每个 token 一进网络就带着四个相邻自旋的信息。块之间的注意力仍然覆盖整个方格，因此第一层已经可以混合相距较远的两个局部图案。[论文网络架构与表 1](https://arxiv.org/html/2310.05715v2)

**主干。** 8 个编码块，每块有 12 个注意力头。块内先做层归一化和多头空间混合，再做层归一化及两层 ReLU 前馈，前馈隐藏宽度为嵌入维度的两倍。两个子层各有残差连接。作者用因子化注意力，第 $h$ 个头把第 $j$ 块的值向量 $v_j^{(h)}$ 按相对位移权重混合到第 $i$ 块：

$$
u_i^{(h)}=\sum_j a^{(h)}(r_i-r_j)\,v_j^{(h)}.
$$

同一个模型层里，右移一块总使用同一个可训练权重，换一张自旋构型时变的是被混合的值向量。这一步在周期块网格上可以理解为覆盖所有位移的卷积式混合。仓库中的 Transformer 则会从每张构型重新计算 $Q$、$K$ 的点积分数。[论文的 factored attention](https://arxiv.org/html/2310.05715v2) · [仓库注意力图解](transformer-nqs-architectures.md#自注意力)

**读出与对称性。** 最后一层对 token 求和，再用带 $\log\cosh$ 的复数读出头得到 $\log\psi(\sigma)$，其实部控制模长，虚部控制相位。共享的相对位移权重与求和读出保证整块平移不变。对于 2 × 2 分块，单格点平移还涉及四种分块原点，作者用振幅求和补齐，再加入方格点群和自旋翻转对称化。论文的样本空间随机重构（SR）负责优化参数。10 × 10、$g=0.5$ 算例的 267,720 个实参数和 $E/N=-0.497634(1)$ 来自整套网络、优化和投影流程。[论文式 (12) 与表 1](https://arxiv.org/html/2310.05715v2)

Rende 和 Viteritti 编写的 NetKet ViT 教程也优化 10 × 10、$g=0.5$ 的方格基态。教程在两层线性之间用 GELU，前馈隐藏宽度是嵌入维度的四倍。[NetKet 教程的编码器实现](https://netket.readthedocs.io/en/stable/tutorials/ViT-wave-function.html#transformer-encoder)

## Chen et al. CTWF

Convolutional transformer wave functions · [Physical Review Research 8, L022040 (2026)](https://journals.aps.org/prresearch/abstract/10.1103/7xwp-25y9)

**输入与主干。** 每个格点保留一个特征向量。一个 CTWF 块依次执行周期卷积、多头自注意力、倒残差前馈网络（IRFFN）。卷积先提取邻域特征，注意力把特征图展平成格点序列做全局混合，前馈再把特征放回晶格上做局部混合。IRFFN 由扩通道、逐通道空间卷积和缩回原宽度三步组成，逐通道卷积让各通道分别读取邻域。论文结构在子模块处使用按初始化时的预期标准差确定的缩放，末端把实特征配对成复数，并用复值激活读出振幅。[论文图 1 与架构说明](https://arxiv.org/html/2503.10462v1)

**注意力。** 论文最终配置从格点特征线性投影出 $Q$、$K$ 和 $V$，以二维相对位移查表得到位置项 $P$。对每个头，输出为

$$
\mathrm{softmax}\!\left(\frac{QK^{\mathsf T}+P}{\sqrt{d_h}}\right)V.
$$

位移相同的格点对共用同一个 $P_{ij}$，各自的内容分数仍来自当前的卷积特征。整张构型平移时，各层特征随格点重排，聚合后的振幅保持平移不变。10 × 10 基态算例用 5 块、48 通道、4 头，共 255,440 个参数。对称训练对旋转、反射和自旋翻转做振幅投影，合计 16 个轨道成员。论文还用这套架构研究了二维横场 Ising 的实时演化。[论文式 (1) 与数值算例](https://arxiv.org/html/2503.10462v1)

**与仓库实现的关系。** 原文在每个 CTWF 块中重复卷积、注意力和卷积式前馈。仓库的卷积 Transformer 在 ResNet 主干的残差块之间插入独立注意力块，前馈逐格点更新通道。论文的 6 × 6 消融分别考察了投影、前馈和位置编码的改法，最终选择线性 $Q$、$K$、$V$ 投影配卷积前馈。该表也报告了强卷积基线，能量方差和不保真度给出的排序可以不同。[论文 6 × 6 消融](https://arxiv.org/html/2503.10462v1) · [仓库实现](../quantax_torch/nn/transformer.py)

CTWF 的正式配置用 GELU。作者在 6 × 6 的 $J_1$–$J_2$ 方格上试过换成 ReLU，仅定性报告精度没有提高。[论文的激活替换实验](https://arxiv.org/html/2503.10462v1#p13.1)

## Yamazaki et al. PITQS

Physics-inspired transformer quantum states via latent imaginary-time evolution · [Physical Review Research 8, 033032 (2026)](https://journals.aps.org/prresearch/abstract/10.1103/bjxb-8tsk)

**输入与主干。** PITQS 将自旋构型分块嵌入为 token，并把特征从输入到输出的变化视作隐空间中的虚时间演化。作者把更新拆为非局域和局域两部分，分别用预层归一化的因子化多头注意力和逐 token 前馈实现。每一步反复使用同一组权重，对应一个固定的隐空间生成元。Trotter 或 Suzuki 分解规定两类子层的执行顺序与更新系数。经过多步更新后，模型把 token 求和，再用复参数仿射变换和 $\log\cosh$ 读出对数振幅。[原文架构、式 (5) 与 Suzuki 分解](https://arxiv.org/html/2602.03031)

PITQS 的自旋版本用 GELU，前馈隐藏宽度是嵌入维度的四倍。费米子版本用 SiLU，隐藏宽度是嵌入维度的两倍。[自旋前馈，式 (21)](https://arxiv.org/html/2602.03031#S2.E21) · [费米子前馈，式 (30)](https://arxiv.org/html/2602.03031#S3.E30)

**方格结果。** 在 10 × 10 周期方格、$g=0.5$ 上，原文表 2 的 $\beta=2$ Suzuki 组用 44,890 个参数得到 $E/N=-0.49697(9)$，同表的标准 Transformer 用 155,620 个参数得到 $-0.49652(9)$。表 2 取各设置五个种子里的最佳结果，表 3 单独报告跨种子均值。这个对照检验了共享参数的效率，重复执行的注意力次数还要由传播步数和分解方案决定。[论文表 2、3](https://arxiv.org/html/2602.03031)

## Guo et al. HQT

Holographic Quantum Transformer: A Generalist Neuro-Symbolic Architecture for Solving Frustrated Systems via Generative Attention · [KDD 2026 会议论文集第 2 卷, 11028–11037](https://dl.acm.org/doi/10.1145/3770855.3818932)

**输入与主干。** Holographic Quantum Transformer（HQT）按确定的扫描顺序把二维方格排成自旋序列，并用可学习的二维位置嵌入保留行列信息。因果注意力根据已生成的自旋计算后续位置的条件分布。波函数将三个因子相乘，即条件概率乘积的平方根、预先指定的 Marshall 符号，以及网络学习的残余相位。这样概率头负责抽样，剩余的符号和相位变化交给相位读出。[预印本第 2 节、图 1 与式 (5)](https://arxiv.org/html/2607.00398)

**跨尺寸结果。** 作者报告在 $g=0.5$ 的 8 × 8 方格上得到 $E/N=-0.5001(1)$。迁移到 10 × 10 后先冻结主干做短暂适配，再解冻继续优化，论文报告 $-0.49782(3)$。这个数值来自目标尺寸上的后续优化，且低于 MinSR 论文给出的同尺寸零方差外推值 $-0.497715(9)$。这里保留两篇论文各自的报告口径，直接比较前需要核对能量估计、哈密顿量和对称扇区。[预印本跨尺寸实验](https://arxiv.org/html/2607.00398) · [MinSR 参考能量](reproduction-results.md)

## Viteritti et al. Spatial Attention

Approaching the Thermodynamic Limit with Neural-Network Quantum States · [arXiv:2602.02665, 预印本 (2026)](https://arxiv.org/abs/2602.02665)

**输入与主干。** 这篇预印本用分块 ViT 表示二维磁体。Spatial Attention 给不同 token 之间的注意力权重乘一个随晶格距离指数衰减的因子。每个头有自己可学习的逆长度尺度。训练后，一个头可以主要混合邻近块，另一个头可以保留较远块的贡献。不同距离仍能参与计算，长度尺度决定衰减的快慢。各块得到的特征最终聚合为整个构型的波函数振幅。[原文第 II 节和架构图](https://arxiv.org/html/2602.02665)

**有限尺寸与外推。** 论文在 20 × 20 周期方格、$g=0.5$ 的完整对称配置上报告变分 $E/N=-0.496732(1)$，零方差外推为 $-0.49684(1)$。两者分别对应有限方差的变分态和该尺寸下的外推能量。另一组算例是三角格自旋 1/2 Heisenberg 反铁磁体，最大做到 42 × 42 格点，磁化序参量外推到热力学极限为 $0.148(1)$。[原文方格与三角格结果](https://arxiv.org/html/2602.02665)

## Rende et al. ViT 微调

Fine-tuning neural network quantum states · [Physical Review Research 6, 043280 (2024)](https://journals.aps.org/prresearch/abstract/10.1103/PhysRevResearch.6.043280)

**结构。** 该文把 Deep ViT 式的模型拆成实值特征提取器和复值读出头。输入是完整自旋构型，先做分块嵌入，再用因子化注意力和前馈提取特征。将 token 聚合成向量 $z(\sigma)$ 后，复值的受限玻尔兹曼机（RBM）读出对这些特征做线性组合，再对隐藏单元的 $\log\cosh$ 输出求和，得到复数 $\log\psi(\sigma)$。RBM 读到的是 ViT 已经汇总的构型特征。[论文第 II 节及图 1](https://arxiv.org/html/2403.07795)

**怎样换耦合。** 作者先在相图上的一个耦合点用变分蒙特卡洛（VMC）训练整个网络，再冻结 ViT。到新耦合点时，仅用新哈密顿量重训复值 RBM 读出头。用于比较的方案允许把微调读出头的隐藏宽度设为预训练时的两倍。耦合点通过训练目标来区分，每个点有自己的读出参数。论文在 Ising 和一维、二维 Heisenberg 模型中检验特征复用，也比较了从临界附近或从某个相内部预训练的效果。[论文第 II–IV 节及附录 A](https://arxiv.org/html/2403.07795)

## Rende et al. FNQS

Foundation neural-networks quantum states as a unified Ansatz for multiple hamiltonians · [Nature Communications 16, 7213 (2025)](https://www.nature.com/articles/s41467-025-62098-x)

**输入。** 基础神经网络量子态（FNQS）沿用实值 ViT 编码器、token 求和及复值读出，并将哈密顿量参数加到输入。对于整个方格共用的耦合，例如 $(J_2/J_1,J_3/J_1)$，每个原始自旋块都拼上同一份耦合，再送入线性嵌入。对于逐格点变化的无序场，自旋和场分别按空间分块，各自投影到一半的特征宽度，再在同一个位置拼接。一张相同的自旋图，换一组耦合就会从嵌入开始得到不同特征。[论文的参数嵌入与架构](https://arxiv.org/html/2502.09488)

**主干与训练。** 二维 $J_1$–$J_2$–$J_3$ 算例使用 2 × 2 分块、8 个编码块、12 个头和 72 维特征。均匀体系在注意力中按块间位移共享权重。无序体系的权重可随位置对变化，以反映固定无序图案下的空间差别。给定一个耦合点，整张构型通过共享模型得到一个复振幅，用该条件波函数的采样估计对应哈密顿量的变分能量，再用多个耦合点的能量共同训练这套参数。训练后可以换输入耦合来计算同一模型的波函数。这里的 $J_3$ 实际进入哈密顿量，其中也包含对未见耦合点的检验。[论文的二维算例与方法](https://arxiv.org/html/2502.09488)

## Zhang & Di Ventra TQS

Transformer quantum state: A multipurpose model for quantum many-body problems · [Physical Review B 107, 075147 (2023)](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.107.075147)

**输入与主干。** Transformer Quantum State（TQS）把哈密顿量参数和系统尺寸放在自旋序列前面作为条件前缀。自旋以单格点编码，按所在晶格坐标加正弦位置编码，物理参数位置用可学习编码。论文的主模型采用 8 层、8 头、32 维嵌入。注意力有因果掩码，预测第 $i$ 个自旋时可读取条件前缀和之前的自旋。训练时一张已知构型的各位置可以在同一次带掩码的前向中求值，生成新构型时按顺序逐格点抽样。[论文第 II 节、图 1 与附录 A](https://arxiv.org/html/2208.01758)

**读出与采样。** 线性概率头经 softmax 给出每一步的条件概率 $p_\theta(s_i\mid s_{<i},\gamma)$，相位头给出相位贡献。设 $\gamma$ 为条件，$\Phi_\theta$ 为累积后的总相位，波函数为

$$
\psi_\theta(s;\gamma)=\left[\prod_i p_\theta(s_i\mid s_{<i},\gamma)\right]^{1/2}\exp[\mathrm{i}\Phi_\theta(s;\gamma)].
$$

每一步的条件概率都归一，所以未施加额外约束的原始模型可以直接从 Born 分布抽样。论文的对称化讨论还包括对群轨道的概率取平均并处理相位。仓库对称训练在群轨道上平均振幅，平均时会保留各项的相对符号。[论文附录 C、D](https://arxiv.org/html/2208.01758) · [仓库的振幅投影](transformer-nqs-architectures.md#对称性与计算成本)

## Sprague & Czischek LPTF

Variational Monte Carlo with large patched transformers · [Communications Physics 7, 90 (2024)](https://www.nature.com/articles/s42005-024-01584-y)

**输入与主干。** Large Patched Transformer（LPTF）把二维里德伯原子阵列切成大块。外层因果 Transformer 读取已生成的大块，为下一个大块计算包含前文信息的特征。内层循环神经网络（RNN）读取这份特征，并按顺序生成该块里的小子块。若直接把一个含 16 个二值自旋的大块当作分类目标，输出需要 65,536 个类别。再分成四个含 4 个自旋的子块，每个条件分布只需 16 个类别。[论文第 II.4、IV.5 节](https://arxiv.org/html/2306.03921)

**读出与结果。** 块间和块内的生成顺序共同定义条件概率的乘积。论文用这些概率的平方根表示里德伯模型所用基底中的正振幅，构型可以按子块直接采样。能量测试覆盖 12 × 12 至 40 × 40 的阵列，并用量子蒙特卡洛作数值对照。分块主要改变 Transformer 处理的序列长度和每一步的输出规模。[论文图 3、4](https://arxiv.org/html/2306.03921)

## Lange et al. 量子数据混合训练

Transformer neural networks and quantum simulators: a hybrid approach for simulating strongly correlated systems · [Quantum 9, 1675 (2025)](https://quantum-journal.org/papers/q-2025-03-26-1675/)

**输入与主干。** 二维自旋方格被切成不重叠的 2 × 2 块。每块含 4 个自旋，有 16 种局部构型，10 × 10 方格对应 25 个 token。加位置编码后进入两层带因果掩码的 Transformer。它在每一步预测整块构型，比分别生成同一块的四个格点需要更少的生成步。论文对 6 × 6 横场 Ising 用 32 维特征，对 6 × 6 和 10 × 10 偶极 XY 分别用 56 和 88 维。[论文附录的模型结构](https://arxiv.org/html/2406.00091v2#A1)

**读出与训练。** 概率头对块的候选构型做 softmax，所有块的条件概率相乘得到整张构型的 Born 概率。平方根给出振幅模长，再乘相位头提供的相位因子。基础模型可以逐块直接采样，论文另施加了 180° 旋转对称。预训练时，$Z$ 基底快照约束构型概率，$X$ 基底的单点磁化或两点关联提供对相对符号敏感的信息。之后再用哈密顿量的变分能量继续优化。论文在偶极 XY 算例中使用长程耦合，因此同时提供了二维长程模型和分块自回归波函数的例子。[论文的数据损失、VMC 与偶极 XY 算例](https://quantum-journal.org/papers/q-2025-03-26-1675/) · [含附录的全文](https://arxiv.org/html/2406.00091v2)

## Roca-Jerat et al. 长程 Ising

Transformer wave function for quantum long-range models · [Physical Review B 110, 205147 (2024)](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.110.205147)

**输入与主干。** 对一维周期自旋链，论文表 1 的配置把整条链切成 10 个 token，链长为 100 时，每个 token 包含连续的 10 个自旋。每段用共享线性层映射成 14 维特征，层归一化后由 2 个头处理。注意力权重只取决于 token 之间的相对位移，并在周期链上构成循环矩阵。远处的自旋段可以直接交换特征，权重在同一相对位移上共享。[论文第 III.2 节、图 3 和表 1](https://arxiv.org/html/2407.04773)

**读出与适用范围。** 合并各头后，通过逐 token 的残差前馈和 $\log\cosh$ 非线性，再对 token 取平均，经后处理网络得到一个实标量 $f_\theta(\sigma)$。最终振幅是 $\exp[f_\theta(\sigma)]$，在论文所用基底中为正实数。模型对周期链另外考虑循环置换平均，训练通过马尔可夫链采样和 SR 完成。论文的哈密顿量确实含一维长程 Ising 耦合。将这套读出迁到本仓库的受挫 Heisenberg 算例时，波函数的相对符号还需要由读出表达。[论文第 III.2 节及长程模型](https://arxiv.org/html/2407.04773)

## Raikos et al. Kagome ViT

Gapless Nature of Spin Liquid in the $S=1/2$ Kagome Heisenberg Antiferromagnet with Neural-Network Quantum States · [arXiv:2611.18840, 预印本 (2026)](https://arxiv.org/abs/2611.18840)

**输入与主干。** 预印本在 kagome 晶格上按晶胞组织自旋块，用平移等变的注意力处理块序列，再对 token 求和，得到对平移不变的振幅。网络先产生复数波函数，再与其复共轭相加，得到实值波函数。固定 $S^z$ 的自旋构型由 VMC 采样。与格点点群有关的约束在输出端施加，基态使用 kagome 晶格 $C_{6v}$ 的 $A_1$ 和偶自旋反演扇区。[预印本的 ViT、时间反演和群投影](https://arxiv.org/html/2611.18840)

**有限尺寸结果。** 作者把全周期簇做到 768 个自旋，并分别估计基态能量和三重态能隙。文中报告的 $E/N=-0.43873(12)$ 是热力学极限外推值。三重态能隙在误差范围内与外推到零相容。对当前方格的参考在于对称性的分工，平移由网络结构处理，点群由振幅投影处理。[预印本的能量和能隙外推](https://arxiv.org/html/2611.18840)

## 和当前方格模型怎样对照

- **空间混合。** Deep ViT 与长程 Ising 的权重由相对位移决定。CTWF 和本仓库使用由当前构型生成的 $Q$、$K$，再叠加位置项。CTWF 每块的卷积式前馈也会混合邻域，本仓库 Transformer 的逐点前馈只更新同一格点的通道。[Deep ViT](https://arxiv.org/html/2310.05715v2) · [CTWF](https://arxiv.org/html/2503.10462v1) · [本仓库实现](../quantax_torch/nn/transformer.py)
- **振幅读出和采样。** 当前模型直接给整个构型一个带符号的实振幅。Deep ViT 和 ViT 微调用复数读出，TQS 和 Lange et al. 将 Born 概率分成逐步条件概率并另学相位。把这些设计换入当前模型时，读出的类型会决定如何计算振幅，以及是否还能逐步直接采样。[TQS](https://arxiv.org/html/2208.01758) · [Lange et al.](https://arxiv.org/html/2406.00091v2) · [本仓库的振幅读出](transformer-nqs-architectures.md#仓库中的两种-transformer)
- **远邻和长程。** FNQS 的二维方格算例显式含 $J_3$，Lange et al. 含二维偶极 XY 长程耦合，Roca-Jerat et al. 含一维长程 Ising 耦合。Deep ViT 和 CTWF 的受挫方格基态对照做到 $J_2$，仍可通过全局特征混合表达远距离关联。比较不同距离的物理关联时应直接计算关联函数。[已有算例](transformer-nqs-architectures.md#已有研究) · [FNQS](https://arxiv.org/html/2502.09488) · [偶极 XY](https://arxiv.org/html/2406.00091v2) · [长程 Ising](https://arxiv.org/html/2407.04773)
- **同体系基准。** PITQS 提供 10 × 10、$g=0.5$ 的权重共享对照。HQT 有同尺寸的迁移训练结果，Spatial Attention 有 20 × 20 的同哈密顿量结果。文献保留各自的尺寸、变分或外推口径及训练方式，仓库固定权重测量见复现表。[PITQS](#yamazaki-et-al-pitqs) · [HQT](#guo-et-al-hqt) · [Spatial Attention](#viteritti-et-al-spatial-attention) · [复现结果](reproduction-results.md#已完成的复现)

## Gu et al. Hubbard 反流

Solving the Hubbard model with neural quantum states · [Nature Communications 17, 7838 (2026)](https://www.nature.com/articles/s41467-026-74028-6)

**输入与主干。** 二维 Hubbard 模型一个格点可以空占据、只占据上自旋、只占据下自旋或双占据。网络把局部占据嵌入和可训练的格点位置嵌入相加，再用双向多头自注意力和带 SiLU 的前馈更新格点特征。因此一个格点的输出轨道可以随远处电子的占据而变化。[论文补充材料第 1.1 节与图 S31](https://arxiv.org/html/2507.02644)

**从轨道到振幅。** 对 $N$ 个格点和 $N_e$ 个电子，网络线性读出若干 $2N\times N_e$ 轨道矩阵。每一行对应一个格点和自旋组成的单粒子模式，每一列对应一个轨道。按当前构型挑出实际占据的 $N_e$ 行，得到一个方阵。对每套轨道矩阵做一次这样的选择，把得到的行列式相加，就得到整个构型的振幅。轨道矩阵本身随输入占据而变，这就是神经反流。行列式提供费米子交换的反对称结构，训练用马尔可夫链对振幅模平方采样。[论文补充材料式 (S4)–(S8)](https://arxiv.org/html/2507.02644)

**预训练发生在哪里。** 文中的一种初始化让较小的反流模型提供构型及其轨道矩阵，通过监督损失训练 Transformer 拟合这些矩阵，再进入目标哈密顿量的变分优化。监督信号作用在行列式之前。论文还报告了通过波函数保真度迁移参考态的做法。MARCH 属于随后优化变分参数的算法。[论文补充材料第 2、3 节](https://arxiv.org/html/2507.02644)

## Rende et al. 辅助层模型

Transformer Neural-Network Quantum States for Lattice Models of Spins and Fermions: Application to the Ancilla Layer Model · [PRX Intelligence 1, 023007 (2026)](https://journals.aps.org/prxintelligence/abstract/10.1103/swyd-jq37)

**输入与主干。** 研究对象是一条巡游电子链和与它耦合的局域自旋层。输入包含电子占据与局域自旋，Transformer 用嵌入将这些自由度组织为格点特征，再用因子化注意力在格点之间混合。输出头生成随联合构型变化的单粒子轨道，选取被占据的模式构造 Slater 行列式。局域自旋的改变也能影响电子的轨道矩阵，因此网络可以表达自旋与巡游电子之间的关联。[原文图 4 和补充训练设置](https://arxiv.org/html/2603.02316)

**数值检验。** 论文在一维辅助层模型中比较了基态能量及自旋、电荷结构。在同为开边界的测试中与密度矩阵重整化群（DMRG）比较。图 6 的尺寸扫描包含周期边界的 Transformer 结果和开边界的 DMRG 结果，因此各尺寸上的能量差还包含边界条件的影响。[论文的 DMRG 对照及图 6](https://arxiv.org/html/2603.02316)

## von Glehn et al. Psiformer

A Self-Attention Ansatz for Ab-initio Quantum Chemistry · [ICLR 2023 会议论文](https://openreview.net/forum?id=xveTeHVlF7j)

**输入与主干。** 每个 token 对应一个连续空间中的电子，其特征含电子自旋和相对于原子核位置的信息。双向多头注意力使一个电子的特征能依赖其他电子的位置。交换两个电子的输入时，输出特征按相同方式交换。将这些特征映射为构型依赖轨道，再用原子核附近衰减的包络修饰轨道，最后对轨道矩阵求行列式，使波函数在交换同自旋电子时取反。[论文第 III 节和图 1](https://arxiv.org/html/2211.13672)

**读出与算例。** 最终振幅由行列式之和乘 Jastrow 因子得到。Jastrow 项显式依赖电子对距离，用来编码电子靠得很近时的尖点条件。作者用 VMC 优化原子、分子以及苯二聚体的变分能量。连续坐标上的电子 token 和行列式读出可以与 Hubbard 反流的离散格点占据输入对照。[论文数值结果及附录 A.4](https://arxiv.org/html/2211.13672)

## Dai et al. TorFormer

Fast, Accurate, and Scalable Fermionic Neural Networks via Translation Equivariance · [arXiv:2609.10186, 预印本 (2026)](https://arxiv.org/abs/2609.10186)

**输入与主干。** 这篇预印本研究周期二维电子气。网络从电子对的相对位移生成单电子和双电子特征。整体平移所有电子时，位移保持不变，电子重新编号时，特征随编号一致重排。单电子特征生成广义轨道，其外部乘固定平面波包络，再组成 Slater 行列式。双电子特征用于 Jastrow 因子。平面波携带的动量之和决定波函数的总动量扇区，行列式则负责费米子交换符号。[预印本的 EVE 与 TorFormer 架构](https://arxiv.org/html/2609.10186)

**数值结果。** 在 91 个电子、$r_s=30$ 的算例中，原文表 1 报告扣除 Madelung 项并缩放后的每粒子能量为 $0.80962(2)$ Ha，训了 8000 步。对照的 Psiformer 加平面波方案使用 100000 步，报告 $0.810485(5)$ Ha。论文还用静态结构因子区分费米液体与 Wigner 晶体。这里的对称性是连续平移和总动量，方格 $A_1$ 描述的是旋转和反射。[预印本表 1 和图 2](https://arxiv.org/html/2609.10186)

## Sobral et al. 物理参考基底

Physics-informed transformers for electronic quantum states · [Nature Communications 16, 10811 (2025)](https://www.nature.com/articles/s41467-025-66844-z)

**先定基底。** 作者先用容易求解的有效哈密顿量 $H_0$ 定义多体计算基底，并选其基态作为参考态 $\ket{\mathrm{RS}}$。论文比较了 Hartree–Fock 基底和由强耦合极限得到的基底。在 Hartree–Fock 基底中，某个不同于参考态的费米子占据串可以按粒子–空穴激发理解。基底选定后，Transformer 输入按顺序排列的轨道占据，学习其他构型的系数。轨道本身由选定的基底给出。[论文图 1 与式 (2)–(4)](https://www.nature.com/articles/s41467-025-66844-z)

**波函数分两部分。** 参考态的系数单独用可训练标量 $\alpha$ 表示，其余正交分量由自回归 Transformer 给出。用归一化的正交态 $\ket{\psi_\theta^\perp}$ 表示论文的参数化，有

$$
\ket{\Psi}=\alpha\ket{\mathrm{RS}}+\sqrt{1-\alpha^2}\,\ket{\psi_\theta^\perp},
\qquad \bra{\mathrm{RS}}\psi_\theta^\perp\rangle=0.
$$

Transformer 的末层特征分别经 softmax 概率头和缩放后的 softsign 相位头来定义正交分量。参考构型的总 Born 权重由 $\alpha^2$ 单独决定。批量自回归采样合并相同前缀并记录计数，适合少数构型占主要权重的情形。论文比较不同基底下学到的修正时，还观察到相变附近有更多高阶激发参与。[论文式 (4)、图 1 与 Methods](https://www.nature.com/articles/s41467-025-66844-z#Sec10)

## Van de Walle et al. 含时量子态

Many-body dynamics with explicitly time-dependent neural quantum states · [Machine Learning: Science and Technology 6, 045011 (2025)](https://iopscience.iop.org/article/10.1088/2632-2153/ae0f39)

**输入与主干。** 编码器先把实时间 $t$ 嵌入为条件特征。自回归解码器一边读取这份时间信息，一边处理自旋前缀，输出给定 $t$ 的条件概率和相位。因此同一组权重可以在多个时刻求值，每个时刻都对应一个可直接抽样的波函数。训练同时使用多个时刻的样本，以约束波函数在整个区间内的演化。[论文第 II 节和表 1](https://arxiv.org/html/2412.11830)

**动力学结果。** 论文检验了二维横场 Ising 淬火和 Heisenberg 反铁磁态制备。在其短时间训练的外推算例中，模型只在 $Jt\in[0,1]$ 上训练，作者随后把可观测量的时间曲线与含时矩阵乘积态（MPS）的结果比较。这里的 $t$ 是波函数要预测的物理时间，PITQS 的隐空间虚时间则决定网络内部重复更新的方式。[论文的实时演化与外推算例](https://arxiv.org/html/2412.11830)
