# 神经网络量子态（NQS）的预训练与物理参考态：研究现状、理论机制及科研选题

**调研日期：2026-12-01**

## 一、核心问题与研究背景

传统神经网络量子态（Neural Quantum States, NQS）通常从随机参数出发，通过变分蒙特卡洛（VMC）寻找目标 Hamiltonian 的基态。对于受挫磁体和强关联费米子等困难体系，网络不仅要学习构型的概率分布，还要学习复杂的符号、相位与多体关联结构。这使得从零训练的计算成本很高，也可能造成优化不稳定。

预训练的基本思想是让网络在目标能量优化之前先获得有用的物理知识：

$$
\theta_{\rm random}\xrightarrow{\text{Pretraining}}\theta_{\rm ref}\xrightarrow{\text{VMC}}\theta_{\rm ground}.
$$

目前已有研究证明，在特定模型和训练条件下，预训练与迁移学习能够改善收敛效率、降低重复训练成本。但真正值得研究的问题已经不只是“预训练是否有用”，而是：

- 什么样的参考态更适合 NQS 训练？低能量、高保真度、正确符号结构之间，哪个因素更重要？
- 预训练是否能够改善变分流形的局部几何性质，从而提高 SR/MinSR 优化效率？
- 如何在考虑参考态制备、采样及预训练成本的前提下获得真正的整体加速？
- 一个参考态或预训练模型能否跨耦合参数、系统尺寸乃至不同物理相复用？

这些问题将量子多体物理、机器学习、量子几何与随机优化联系起来，具有理论和数值研究价值。

## 二、预训练的主要技术路线与代表性文献

| 路线 | 基本思想 | 主要研究价值 |
|---|---|---|
| 波函数监督预训练 | 学习 ED、DMRG、MPS 等参考波函数 | 分析参考态精度及振幅、相位信息的贡献 |
| Hamiltonian 迁移 | 复用其他耦合参数下训练好的 NQS | 降低困难 Hamiltonian 和相图计算的成本 |
| 系统尺寸迁移 | 从小晶格向大晶格迁移网络参数 | 提高可扩展性，分析局域和长程特征 |
| 物理参考态修正 | 神经网络直接学习参考态之外的关联 | 融入物理先验、改善表达效率 |
| 数据驱动预训练 | 利用经典数值模拟或量子测量数据 | 量子计算与经典 HPC 融合 |
| Foundation NQS | 单个网络表示多个 Hamiltonian 的量子态 | 预训练知识的泛化和长期复用 |

其中，物理参考态修正是一种 Ansatz 设计策略，并不必然包含独立的预训练阶段；Foundation NQS 也可以直接采用多 Hamiltonian 联合变分训练。需要将这些相关但不同的概念区分开来。

### 2.1 波函数监督预训练

设已有近似参考波函数

$$
|\Psi_{\rm ref}\rangle=\sum_{\sigma}\Psi_{\rm ref}(\sigma)|\sigma\rangle.
$$

参考态可以来自 ED、低键维数 DMRG/MPS、PEPS、Gutzwiller 投影态或其他已训练 NQS。通过监督学习，将这些波函数信息编码到神经网络参数中，然后在目标 Hamiltonian 上继续 VMC 优化。

**方法一：基于波函数保真度的预训练。**

$$
F(\theta)=\frac{|\langle\Psi_{\rm ref}|\Psi_\theta\rangle|^2}{\langle\Psi_{\rm ref}|\Psi_{\rm ref}\rangle\langle\Psi_\theta|\Psi_\theta\rangle},\qquad \mathcal L_{\rm pre}=1-F(\theta).
$$

保真度损失同时约束波函数振幅和相对相位，不依赖整体归一化或全局相位。小体系可以直接枚举全部构型；大体系则需要 Monte Carlo 重叠估计，并处理重要性采样及分布重叠不足导致的高方差。

**方法二：基于概率分布的预训练。**

若只有参考态的计算基测量样本，则可以最小化 KL 散度：

$$
D_{\rm KL}(p_{\rm ref}\|p_\theta)=\sum_\sigma p_{\rm ref}(\sigma)\log\frac{p_{\rm ref}(\sigma)}{p_\theta(\sigma)},
$$

其中

$$
p_\theta(\sigma)=\frac{|\Psi_\theta(\sigma)|^2}{\sum_{\sigma'}|\Psi_\theta(\sigma')|^2}.
$$

忽略与网络参数无关的常数，等价于最小化负对数似然 $-\mathbb E_{p_{\rm ref}}[\log p_\theta]$。这特别适合能够直接计算归一化概率的自回归 NQS；对于 MinSR 中的非归一化波函数网络，需要额外处理归一化常数或采用适当的估计方法。

需要强调的是，概率预训练并不等于完整量子态预训练。例如两个 Bell 态

$$
|\Phi_\pm\rangle=\frac{|00\rangle\pm|11\rangle}{\sqrt2}
$$

具有完全相同的计算基测量概率，却彼此正交。对于受挫磁体而言，单纯学习振幅而不学习符号或相位，未必足以改善目标态训练。

相关背景文献：[Generalization properties of neural network approximations to frustrated magnet ground states](https://www.nature.com/articles/s41467-020-15402-w)（2020），研究受挫磁体波函数的符号学习与泛化困难。这为振幅和符号预训练的分离研究提供了重要动机。

### 2.2 Hamiltonian 参数迁移

考虑二维方格 $J_1-J_2$ Heisenberg 模型：

$$
H=J_1\sum_{\langle i,j\rangle}\mathbf S_i\cdot\mathbf S_j+J_2\sum_{\langle\langle i,j\rangle\rangle}\mathbf S_i\cdot\mathbf S_j.
$$

令 $g=J_2/J_1$。在 $g=0$ 时，双分格反铁磁模型可利用 Marshall 符号规则；而 $g\approx0.5$ 附近属于强受挫区域，通常更加难以优化。因此可以先在容易求解的 Hamiltonian 上训练 NQS，再将参数迁移到目标 Hamiltonian：

$$
g=0\longrightarrow0.1\longrightarrow0.2\longrightarrow0.3\longrightarrow0.4\longrightarrow0.5.
$$

这属于 Hamiltonian 参数延续，而非真正的量子绝热演化。

**代表性文献：[Fine-tuning Neural Network Quantum States](https://arxiv.org/abs/2403.07795)**, Rende et al., Physical Review Research (2024)。

该工作发现，在相图中靠近相变的位置训练 NQS 后，可以复用已学到的深层特征，并通过微调输出层描述其他区域的基态。这意味着最容易训练的参考态未必是迁移能力最好的参考态：临界区域的丰富关联可能形成更有复用价值的网络特征。但该结论不能不加条件地推广至其他模型和架构。

值得进一步研究的是：在受挫磁体中，直接迁移、逐步迁移和临界区域预训练哪种更有效？冻结深层参数是否会限制目标态的长程关联？跨物理相迁移是否存在负迁移现象？

### 2.3 系统尺寸迁移

**代表性文献：[Transfer learning for scalability of neural-network quantum states](https://doi.org/10.1103/PhysRevE.101.053301)**，Physical Review E（2020）。该工作研究小体系向大体系迁移网络特征，并验证了一维最大 128 自旋及二维 $8\times8$ 系统。

[Empowering deep neural quantum states through efficient optimization](https://doi.org/10.1038/s41567-024-02566-1)（MinSR，Nature Physics，2024）也涉及尺寸迁移策略。因此，简单地把 $4\times4$ 网络迁移到 $6\times6$ 不能单独作为原创性贡献。

真正值得关注的是网络不同层所学习的物理信息：局域关联是否更容易跨尺寸迁移？长程关联是否需要重新训练？不同尺寸之间的关联长度、有限尺寸效应和符号结构会如何影响迁移效率？

卷积网络的参数共享使尺寸迁移具备一定天然优势，但需要检查位置编码、全连接层、对称性投影和边界条件是否兼容。

### 2.4 将物理参考态直接融入 NQS

与监督预训练不同，这条路线直接将参考波函数写入变分 Ansatz：

$$
\boxed{\Psi_\theta(\sigma)=\Psi_{\rm ref}(\sigma)e^{f_\theta(\sigma)}}.
$$

当网络输出 $f_{\theta_0}(\sigma)\approx0$ 时，初始变分态接近参考态。后续网络只需学习参考态无法描述的振幅、相位及关联修正，而非从零学习全部波函数。

代表性文献：

| 文献 | 主要贡献与启发 |
|---|---|
| [PauliNet](https://doi.org/10.1038/s41557-020-0544-y)，Nature Chemistry（2020） | 将多参考 Hartree–Fock 等物理结构融入神经网络电子波函数 |
| [FermiNet](https://doi.org/10.1103/PhysRevResearch.2.033429)（2020） | 反对称神经网络波函数，可使用 HF 轨道预训练 |
| [Physics-informed transformers for electronic quantum states](https://www.nature.com/articles/s41467-025-66844-z)（2025） | 利用 HF 与强耦合极限构造物理启发基底，使网络侧重学习参考态之外的关联 |
| [Neuralized fermionic tensor networks for quantum many-body systems](https://doi.org/10.1103/x8vl-qf14)（2026） | 神经网络对费米子张量网络进行依赖构型的修正 |

其中，Physics-informed transformers 的研究思路尤其值得重视：与其单纯提高初始波函数精度，不如选择更合理的多体计算基底，使参考态及其重要激发更容易被网络表达。这与量子化学中的参考态、组态相互作用和 SQD 等方法存在自然联系。

乘积修正存在一个重要局限：若 $\Psi_{\rm ref}(\sigma)=0$，则对于有限的 $f_\theta(\sigma)$，无论如何训练，$\Psi_\theta(\sigma)$ 都为零。单个计算基 Néel 产品态或 HF 构型尤其容易受到这种支撑集限制。注意连续空间费米子波函数的节点与离散构型空间的零振幅并不完全等同。

潜在替代方案包括加性修正和多参考态修正：

$$
\Psi_\theta(\sigma)=\Psi_{\rm ref}(\sigma)+f_\theta(\sigma),
$$

$$
\Psi_\theta(\sigma)=\sum_{a=1}^{K}c_a\Psi_a(\sigma)e^{f_{\theta,a}(\sigma)}.
$$

这些结构能否在保留物理先验的同时扩大变分表达空间，是值得研究的问题。实际设计时还必须保证目标对称性、费米子反对称性及采样稳定性。

### 2.5 利用量子实验或经典数值数据预训练

**[Data-enhanced variational Monte Carlo simulations for Rydberg atom arrays](https://doi.org/10.1103/PhysRevB.105.205108)**，Physical Review B（2022）。该研究表明，使用少量参考数据对 RNN 量子态进行预训练，可以在所研究的体系中缩短后续 VMC 优化时间。

**[Transformer neural networks and quantum simulators: a hybrid approach for simulating strongly correlated systems](https://quantum-journal.org/papers/q-2025-03-26-1675/)**，Quantum（2025）。该工作研究 $6\times6$ 和 $10\times10$ 体系，使用经典数值数据及 Rydberg 量子模拟器数据预训练 Transformer 量子态，并引入不同测量基的信息来改善训练。这说明量子数据的价值不应只局限于计算基的构型概率。

**[Data-enhanced self-learning projective quantum Monte Carlo with Rydberg-atom measurements](https://arxiv.org/abs/2611.34636)**（2026，预印本）。原调研将其列为数据预训练向投影 QMC 引导波函数扩展的近期工作，报告了有限 walker 效应与自学习收敛方面的改善。

对于量子计算与 HPC 融合，一个值得探索的研究构想是：

$$
\text{QPU}\longrightarrow\text{SQD}\longrightarrow\text{NQS}\longrightarrow\text{VMC}.
$$

QPU 提供构型样本，SQD 在选定子空间内对角化，提供具有符号或相位信息的稀疏波函数；NQS 对这些系数进行学习，再通过 VMC 探索原截断子空间以外的重要构型。应避免让监督损失错误地把所有未采样构型视为严格零振幅。

这个方向需要与纯经典 selected CI、DMRG 参考态及随机初始化 VMC 比较，分别统计量子测量成本、参考态生成成本与后续 GPU 优化成本。现阶段这是研究构想，尚未确认其原创性或量子优势。

### 2.6 Foundation NQS 与知识复用

**[Foundation neural-networks quantum states as a unified Ansatz for multiple Hamiltonians](https://www.nature.com/articles/s41467-025-62098-x)**，Nature Communications（2025）。

传统 NQS 针对一个 Hamiltonian 训练，而 Foundation NQS 将物理参数作为网络的条件输入：

$$
\Psi_\theta(\sigma)\longrightarrow\Psi_\theta(\sigma;\lambda),
$$

其中 $\lambda$ 可以表示耦合参数、晶格或其他物理条件。联合变分目标可表示为

$$
\mathcal L(\theta)=\mathbb E_{\lambda\sim q(\lambda)}\left[\frac{\langle\Psi_\theta(\lambda)|H(\lambda)|\Psi_\theta(\lambda)\rangle}{\langle\Psi_\theta(\lambda)|\Psi_\theta(\lambda)\rangle}\right].
$$

$q(\lambda)$ 是训练 Hamiltonian 的采样分布。该工作在一维 Ising 和二维 $J_1-J_2-J_3$ 模型上验证了统一 Ansatz 及未见参数的泛化能力，并发布了[预训练模型](https://huggingface.co/nqs-models)。

量子化学领域也有类似发展：[Transferable neural wavefunctions for solids](https://www.nature.com/articles/s43588-025-00872-z)（2025）报告 LiH 小超胞向大超胞迁移时优化步数显著减少。应区分优化步数减少与包含预训练成本的实际加速。

理论限制方面，[Topology Obstructs Pure Foundation Neural Quantum States](https://arxiv.org/abs/2609.07591)（2026，预印本）指出，非平凡基态丛可能阻碍在整个参数空间内构造连续、归一化且处处正确的纯态矢量表示。规范分片、投影算符表示及密度矩阵表示是值得探索的方向。这并不意味着所有 Foundation NQS 都存在拓扑障碍。

---

## 三、预训练为什么可能有效？理论与物理机制

### 3.1 初始保真度、能隙与虚时间演化

设目标 Hamiltonian 的本征态为 $|E_n\rangle$，参考态展开为

$$
|\Psi_{\rm ref}\rangle=\sum_n c_n|E_n\rangle.
$$

精确虚时间演化后，各激发态与基态的振幅之比满足

$$
\frac{c_n(\tau)}{c_0(\tau)}=\frac{c_n(0)}{c_0(0)}e^{-\tau(E_n-E_0)}.
$$

因此，初始态与目标基态的重叠越大，通常越有利于精确虚时间投影；若 $c_0(0)=0$，精确虚时间演化无法产生基态分量；小能隙则使低能激发分量更难消除。

以两能级系统为例，记能隙为 $\Delta=E_1-E_0$，初始保真度为 $F_0$，则

$$
F(\tau)=\frac{1}{1+\frac{1-F_0}{F_0}e^{-2\Delta\tau}}.
$$

若 $0<F_0<0.99$，达到 99% 保真度所需的理论虚时间为

$$
\tau_{99\%}=\frac{1}{2\Delta}\log\left[99\frac{1-F_0}{F_0}\right].
$$

但真实 NQS 的优化并非精确虚时间演化，还受到变分投影、正则化、离散步长和随机采样的影响，因此不能将这个公式直接当作实际训练速度预测。

对于非简并基态与有限能隙系统，参考态能量满足

$$
E_{\rm ref}-E_0\geq\Delta(1-F_{\rm ref}).
$$

这给出保真度下界 $F_{\rm ref}\geq1-(E_{\rm ref}-E_0)/\Delta$。当能隙很小时，低能量参考态未必具有高保真度。因此应避免仅凭初始能量评价参考态质量，近简并体系还应考虑目标低能子空间的重叠。

### 3.2 振幅、符号与相位信息

一般波函数可以表示为

$$
\Psi_\theta(\sigma)=A_\theta(\sigma)e^{i\phi_\theta(\sigma)}.
$$

振幅决定构型的概率权重，相位决定不同构型之间的量子干涉。对于实波函数，主要表现为正负号结构。正确的符号结构可能帮助网络避开困难的相位学习过程，但如果将错误符号固定为硬约束，也可能彻底限制目标态的表达能力。

实波函数的符号预训练质量可以使用概率加权符号一致率描述：

$$
C_{\rm sign}=\max_{q=\pm1}\sum_\sigma p_0(\sigma)\mathbf1[q\,s_\theta(\sigma)=s_0(\sigma)].
$$

其中 $p_0$ 为目标基态的 Born 概率，$s_0$ 和 $s_\theta$ 分别为目标态及 NQS 的符号，$q$ 消除任意全局正负号。该指标需要已知目标波函数，适合 ED 小体系的机制诊断，而非大系统普适评价。

对于一般复波函数，可以进一步研究消除全局相位后的概率加权相位一致性。

### 3.3 预训练与量子几何、MinSR 优化之间的关系

这是最值得深入研究的理论问题之一。SR 将精确虚时间演化方向投影到 NQS 的变分切空间。对于归一化量子态，定义

$$
|D_i\Psi_\theta\rangle=(I-|\Psi_\theta\rangle\langle\Psi_\theta|)|\partial_i\Psi_\theta\rangle,
$$

$$
|r_\theta\rangle=-(H-E_\theta)|\Psi_\theta\rangle.
$$

其中 $D_i$ 表示去除沿当前波函数方向的参数导数，$r_\theta$ 是精确归一化虚时间演化方向。记这些导数张成的切空间为 $\mathcal T_\theta$（实参数网络应使用相应的实切空间及实内积）。定义切空间投影效率：

$$
\boxed{\eta_{\rm tan}=\frac{\|P_{\mathcal T_\theta}r_\theta\|^2}{\|r_\theta\|^2}}.
$$

当 $\|r_\theta\|\ne0$ 时，$0\leq\eta_{\rm tan}\leq1$。其值越大，说明局部参数更新越能表达目标 Hamiltonian 所要求的精确演化方向。

相应的投影残差为

$$
R_{\rm tan}=\|(I-P_{\mathcal T_\theta})r_\theta\|^2=(1-\eta_{\rm tan})\operatorname{Var}_\theta(H).
$$

其中 $\operatorname{Var}_\theta(H)=\langle H^2\rangle_\theta-E_\theta^2$。应同时记录相对投影效率和绝对残差：绝对残差的下降也可能仅仅来自能量方差的降低。

MinSR 使用样本空间求解 SR 更新。在中心化、归一化对数导数矩阵 $O$ 和复参数 ridge 正则化约定下，

$$
\delta\theta_\lambda=O^\dagger(OO^\dagger+\lambda I)^{-1}b,
$$

其中 $b$ 包含中心化局域能量及更新方向的符号约定。若 $O=U\Sigma V^\dagger$，则

$$
\delta\theta_\lambda=\sum_i\frac{s_i}{s_i^2+\lambda}v_i(u_i^\dagger b).
$$

$s_i$ 是奇异值，$\lambda$ 控制谱滤波强度。有限样本下，精确切空间之外的演化分量可能通过采样误差进入拟合过程，造成更新噪声。

相关文献：[Stochastic Reconfiguration as Statistical Filtering for Overparameterized Neural Quantum States](https://arxiv.org/abs/2609.23334)（2026，预印本）；[MinSR](https://doi.org/10.1038/s41567-024-02566-1)（2024）。

由此提出一个可检验的假设：**预训练不仅可能提高初始保真度，还可能改变 NQS 局部切空间及其谱性质，改善 SR 对精确虚时间演化的拟合，并减少有限样本下的更新误差。**

这一假设不是已有文献的普遍结论。即使两个网络表示几乎相同的量子态，它们的参数化方式及局部切空间也可能不同。因此需要控制网络架构、参考态质量、正则化和采样规模，才能辨别真正的机制。

### 3.4 基于保真度磁化率预测迁移能力

对于光滑、非简并的 Hamiltonian 基态族，

$$
F(g,g+\delta g)=1-\chi_F(g)\delta g^2+O(\delta g^3),
$$

$$
\chi_F(g)=\sum_{n\ne0}\frac{|\langle E_n|\partial_gH|E_0\rangle|^2}{(E_n-E_0)^2}.
$$

保真度磁化率 $\chi_F$ 描述基态对 Hamiltonian 参数变化的敏感程度。接近量子临界区域时，它可能显著增大。因此可以尝试以目标局部保真度损失为约束，采用自适应参数迁移步长：

$$
\delta g\propto\frac{1}{\sqrt{\chi_F(g)+\epsilon}}.
$$

这一思路与已有量子几何、绝热延续及自适应参数扫描密切相关；其创新空间在于与 NQS/MinSR 的实际训练成本、有限样本误差及主动参考态选择联合研究，而不是公式本身。

## 四、值得马上开展的科研问题

### 4.1 不同参考态如何影响 MinSR 的优化动力学？（优先推荐）

核心问题不是再次证明预训练能够加速，而是建立参考态质量与优化效果之间的定量联系。

采用二维 $4\times4$ 的 $J_1-J_2$ 模型，以 $J_1=1$、$g=0.5$ 为目标，固定网络结构、对称性、优化器及目标阶段的计算预算，比较以下初始化：

| 组别 | 初始化方式 | 研究目的 |
|---|---|---|
| A | 随机初始化 | 直接训练基准 |
| B | Marshall 符号先验 | 单独考察物理符号知识 |
| C | $g=0$ 的预训练 NQS | 无阻挫向强阻挫迁移 |
| D | $g=0.3$ 的预训练 NQS | 中等阻挫参考态 |
| E | $g=0.4$ 的预训练 NQS | 更接近目标 Hamiltonian 的参考态 |
| F | 低键维数 DMRG 参考态 | 传统数值方法提供的近似多体态 |
| G | ED 构造的受控扰动参考态 | 精确诊断不同物理信息的作用 |

Marshall 先验应允许后续符号发生变化，否则其 Ansatz 与其他组的可达空间不同，无法简单归因于初始化。对于 DMRG 和 ED 组，应通过监督训练映射到相同网络，再进行统一的目标 VMC 优化。

重点分析以下关系：初始保真度是否能够预测训练时间？符号一致率是否提供了额外预测能力？参考态是否改善 $\eta_{\rm tan}$ 和 $R_{\rm tan}$？预训练是否减少 SR 更新的方差与对正则化的敏感性？

ED 精确目标态只能用于验证实现、构造受控对照及机制诊断，不能作为证明实际计算加速的参考态。实际算法优势需要由低成本、无需事先知道目标精确解的参考态验证。

### 4.2 分离振幅与符号预训练的贡献

在小系统中通过 ED 获得精确波函数 $\Psi_0(\sigma)=A_0(\sigma)e^{i\phi_0(\sigma)}$，分别构造以下对照：

| 组别 | 振幅 | 相位或符号 |
|---|---|---|
| A | 随机 | 随机 |
| B | 准确 | 随机 |
| C | 随机 | 准确 |
| D | 近似 | 近似 |
| E | 准确 | 准确（理想诊断上限） |

将各参考波函数监督预训练到相同 NQS 中，随后采用统一的 MinSR 优化流程。在弱阻挫与强阻挫区域分别比较。随机符号和振幅的构造应满足目标对称性，并记录监督训练实际达到的误差；否则对照组标称的“准确”信息可能并未真正被网络学到。

进一步控制初始能量或保真度，观察符号质量不同的参考态是否仍具有显著不同的训练动力学。这比简单地比较随机初始化与预训练更有物理解释力。

### 4.3 参考态与有限样本 SR 的联合优化

不同参考态可能需要不同的正则化强度 $\lambda$ 和 Monte Carlo 样本数 $M$。可以对独立训练样本和验证样本分别计算对数波函数导数矩阵及局域能量目标：

$$
\delta\theta_\lambda=\arg\min_{\delta\theta}\left[\|O_{\rm train}\delta\theta-b_{\rm train}\|^2+\lambda\|\delta\theta\|^2\right],
$$

$$
\lambda^*=\arg\min_\lambda\|O_{\rm val}\delta\theta_\lambda-b_{\rm val}\|^2.
$$

根据验证误差、有效样本数（ESS）和能量方差动态调整正则化与样本预算。重点比较预训练前后，达到相同物理精度所需的总采样数和计算成本。

需要注意，[MS-SR 相关工作](https://arxiv.org/abs/2609.23334)已经涉及 SR 的统计滤波与正则化，因此单独采用数据自适应正则化不足以证明创新性。更有潜力的问题是物理参考态与统计误差、计算预算之间的联合优化。

### 4.4 量子几何指导的自适应 Hamiltonian 迁移

比较四类策略：随机初始化直接训练目标 Hamiltonian、从单一参考态直接迁移、固定间隔逐步迁移、基于保真度磁化率的自适应迁移。

首先利用 ED 精确计算小体系相邻基态的保真度和 $\chi_F$，判断它们与实际迁移难度是否相关；再尝试利用 NQS 的近似波函数重叠等可扩展指标代替 ED。评价指标应为求解整个相图或目标点集合的总计算成本，而不是仅比较最终 Hamiltonian 的微调耗时。

该方向可以自然延伸至 Foundation NQS 的主动学习：根据基态变化速度和预测误差，决定哪些 Hamiltonian 最值得纳入训练集。

## 五、建议的实验方案与评价指标

第一阶段使用已有 MinSR / Quantax 的 $J_1-J_2$ 实现进行小系统验证。[MinSR 开源代码](https://github.com/ChenAo-Phys/MinSR)。

| 项目 | 初步设置 |
|---|---|
| 晶格 | $4\times4$ 方格，周期边界条件 |
| Hilbert 空间 | $S^z_{\rm tot}=0$，维数 $\binom{16}{8}=12870$ |
| 耦合参数 $g$ | 0、0.2、0.4、0.5、0.6 |
| 网络参数量 | $10^3$–$10^4$，优先小型网络 |
| Monte Carlo 样本数 | 256、512、1024 |
| 优化器 | MinSR 为主，Adam 为对照 |
| 随机种子 | 初筛 3 个，正式对照至少 5 个 |
| 初始训练预算 | 500–2000 步，根据收敛情况调整 |

不必一开始运行所有参数组合。先固定 $g=0.5$，只比较随机初始化、$g=0$ 预训练和 $g=0.4$ 预训练，确认代码、指标与实验流程正确，然后逐步增加其他对照。

小体系的独特价值在于可以利用完整 Hilbert 空间计算精确能量、保真度、能量方差与切空间投影。分别计算完整空间的 SR 更新以及 Monte Carlo SR 更新，有助于区分变分切空间的表达误差与有限采样的估计误差。较大参数量下应注意 Jacobian 内存成本，可以先使用小型网络或矩阵无关方法进行诊断。

| 评价指标 | 物理或算法意义 |
|---|---|
| 初始与最终能量误差 | 基础能量精度 |
| 波函数保真度 | 小体系中直接衡量与目标态的接近程度 |
| 能量方差 | 判断是否接近 Hamiltonian 本征态 |
| 符号/相位一致性 | 分离参考态包含的物理信息 |
| $\eta_{\rm tan}$ 与 $R_{\rm tan}$ | 切空间表达能力与投影误差 |
| QGT 谱与有效秩 | 局部几何和病态程度 |
| 精确与采样更新的差异 | 有限样本优化误差 |
| 目标精度耗时、总样本数、ESS | 实际计算与采样效率 |
| 自旋关联函数、结构因子 | 检查能量之外的物理性质 |

所有结果应同时报告目标阶段成本和端到端成本：

$$
T_{\rm total}=T_{\rm ref}+T_{\rm pretrain}+T_{\rm finetune}.
$$

例如直接训练耗时 10 小时，而参考态准备与预训练需要 8 小时、微调需要 4 小时，那么虽然目标阶段加速，整体并没有取得时间优势。如果预训练模型可复用于 $K$ 个 Hamiltonian，则平均成本为

$$
\overline T=\frac{T_{\rm ref}+T_{\rm pretrain}}{K}+\frac{1}{K}\sum_{i=1}^K T_{{\rm finetune},i}.
$$

多个参考态或多阶段迁移时，应累计各阶段实际成本，而不能只记录最终一步。另需使用独立样本评估最终精度，避免训练批次造成评价偏差。

第二阶段再扩展到 $6\times6$、$8\times8$ 模型，使用文献基准、DMRG、独立能量方差和物理观测量评价。GPU 资源优先用于多随机种子及独立对照的并行，而不是立即训练百万参数网络。最终可拓展到三角晶格、Kagome 或 Hubbard 模型，检验结论的普适性。

## 六、值得长期研究的方向

**1. 预训练与 NQS 的 Scaling Law。** [Scaling Laws for Neural-Network Quantum States](https://arxiv.org/abs/2606.02794)（2026，预印本）讨论 V-score 随训练计算量的近似幂律关系，以及阻挫程度对学习难度的影响。可进一步研究

$$
V_{\rm random}(C)\sim A_1C^{-\alpha_1},\qquad V_{\rm pretrained}(C)\sim A_2C^{-\alpha_2}.
$$

预训练究竟只是降低常数因子 $A$，还是能够改变可观察的 Scaling Law 指数 $\alpha$？需要控制模型容量、有效拟合区间、预训练成本与计算预算，避免将短暂的训练过渡过程误判为渐近规律。V-score 的背景可参考 [Variational benchmarks for quantum many-body problems](https://doi.org/10.1126/science.adg9774)（Science，2024）。

**2. 参考态质量与量子态可学习性的理论联系。** 不同量子态的纠缠、符号复杂度、非稳定子资源和量子几何性质可能对学习难度产生不同影响。寻找能够在不事先知道精确基态的条件下预测参考态价值的指标，比单纯使用保真度更具有实际意义。

**3. 物理先验驱动的 Foundation NQS。** 逐步从单一 $J_1-J_2$ 模型扩展到多参数 Hamiltonian 族，研究跨相变、跨尺寸和跨晶格迁移，结合量子几何选择训练点，并关注拓扑及对称性对统一 Ansatz 的限制。

**4. 量子数据辅助的 NQS 预训练。** 分别比较计算基构型样本、不同测量基、关联函数、classical shadows 和 SQD 子空间系数的预训练价值。核心是确定量子设备提供的信息能否在合理测量预算下减少经典计算成本，而不是预先假设量子优势。

## 七、重点文献阅读顺序

| 优先级 | 文献 | 重点掌握内容 |
|---|---|---|
| 1 | [Fine-tuning Neural Network Quantum States](https://arxiv.org/abs/2403.07795)（2024） | 预训练、特征复用及相图迁移 |
| 2 | [Empowering deep neural quantum states through efficient optimization](https://doi.org/10.1038/s41567-024-02566-1)（2024） | MinSR 基准及尺寸迁移 |
| 3 | [Stochastic Reconfiguration as Statistical Filtering](https://arxiv.org/abs/2609.23334)（2026） | 量子几何、切空间残差与统计误差 |
| 4 | [Physics-informed transformers for electronic quantum states](https://www.nature.com/articles/s41467-025-66844-z)（2025） | 物理参考态、基底设计 |
| 5 | [Generalization properties of neural network approximations to frustrated magnet ground states](https://www.nature.com/articles/s41467-020-15402-w)（2020） | 振幅和符号的学习困难 |
| 6 | [Transfer learning for scalability of neural-network quantum states](https://doi.org/10.1103/PhysRevE.101.053301)（2020） | 系统尺寸迁移 |
| 7 | [Data-enhanced variational Monte Carlo simulations for Rydberg atom arrays](https://doi.org/10.1103/PhysRevB.105.205108)（2022） | 数据预训练与 VMC |
| 8 | [Transformer neural networks and quantum simulators](https://quantum-journal.org/papers/q-2025-03-26-1675/)（2025） | 量子测量数据预训练 |
| 9 | [Foundation neural-networks quantum states](https://www.nature.com/articles/s41467-025-62098-x)（2025） | 多 Hamiltonian 统一 Ansatz |
| 10 | [Scaling Laws for Neural-Network Quantum States](https://arxiv.org/abs/2606.02794)（2026） | 学习难度与计算复杂度 |
| 11 | [Topology Obstructs Pure Foundation Neural Quantum States](https://arxiv.org/abs/2609.07591)（2026） | 纯态泛化的理论限制 |

## 八、结论与研究主线建议

综合已有研究，预训练在 NQS 中已经具有明确的研究基础：参数迁移、参考态结构、实验数据预训练和 Foundation NQS 均有代表性成果。因此，简单证明某种预训练方式优于随机初始化，通常不足以形成有说服力的独立创新。

更值得开展的主线是：**不同物理参考态如何影响 NQS 的符号学习、局部切空间表达能力与有限样本 MinSR 优化效率？**

先通过 $4\times4$ 的 $J_1-J_2$ 模型建立可精确验证的诊断框架，分离参考态能量、保真度、符号结构和局部量子几何的贡献；再根据结果决定是否进一步提出自适应参考态选择、正则化及迁移方法。该路线兼具物理解释、算法研究与可复现实验价值，并可以逐步延伸至 Foundation NQS 和 QPU–HPC 混合研究。

---

**调研边界：** 本文根据 2026-12-01 的 NQS 前沿调研重新整理，采用专题研究说明的口吻，不是组会口播稿。保留预训练相关文献链接、物理推导和实验建议，省去不直接相关的 NQS 领域全景及优化算法综述。文献链接和近期预印本结论沿用原调研，未在本次整理中重新逐篇核验；研究假设、实验配置及原创性判断仍需通过文献核查和数值实验验证。
