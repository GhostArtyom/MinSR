# PyTorch Transformer 波函数

## 体系与模型选择

这里比较固定耦合下的单态波函数。计算对象是 10 × 10 周期方格上的反铁磁 $J_1$–$J_2$ Heisenberg 模型，$J_1=1$、$J_2=0.5$，即 $g=J_2/J_1=0.5$。网络接收整张晶格的自旋构型 $\sigma$，返回一个实数波函数振幅 $\psi_\theta(\sigma)$。耦合常数用于构造哈密顿量。两个模型共用现有的 MinSR、第一和第二近邻交换采样器及局域能量实现。[训练与测量实现](../examples_torch/workflows.py) · [模型与能量约定](reproduction-results.md)

| 架构选项 | 特征主干 | 10 × 10 下的可训练参数 | 对称训练和测量每个构型的前向输入数 |
| --- | --- | ---: | ---: |
| `--architecture ressum` | 16 层周期卷积，16 通道，3 × 3 卷积核 | 34,944 | 16 |
| `--architecture conv-transformer` | 同规格周期卷积，中间插入一个 4 头注意力块 | 37,568 | 16 |
| `--architecture transformer` | 逐格点线性嵌入，4 个 Transformer 块，32 通道，每块 4 头 | 34,576 | 2 |

表中的 ResSum 是参数量相近的对照，运行时显式传入 `--depth 16 --channels 16`。另外两行使用各自的默认网络。两种 Transformer 均要求预先建立二维周期方格，且要求实参数和实振幅。命令行管线使用偶数边长，通道数须能被注意力头数整除。[网络实现](../quantax_torch/nn/transformer.py) · [管线配置](../examples_torch/run_pipeline.py)

## 注意力与波函数输出

**卷积 Transformer。** 默认的 16 层卷积由 8 个残差块组成。第 4 个块输出的特征从 `[B, C, L, L]` 转成 `[B, L*L, C]`，每个格点对应一个 token。注意力块完成处理后恢复原形状，再交给后面的周期卷积。这样可以在 ResSum 的局部卷积计算中加入一次全局格点交互。每个头有一张按有向周期位移索引的偏置表，初始值为零。

**纯 Transformer。** 共享线性层把每个自旋 $\sigma_i\in\{-1,1\}$ 映射到 $C$ 维特征。所有格点保留到最后一层。`--depth` 在这里表示 Transformer 块数，`--channels` 表示 token 的特征宽度。每个注意力头的周期位置偏置用标准差为 0.1 的正态分布初始化，使网络从训练开始就能区分不同的格点位移。

两个模型使用同一种注意力计算。每块先做层归一化，再生成查询、键和值。对第 $h$ 个头，格点 $i$ 对格点 $j$ 的注意力分数为

$$
\ell_{h,ij}=\frac{q_{h,i}^{\mathsf T}k_{h,j}}{\sqrt{d_h}}+b_h(\Delta_{ij}),
\qquad
\Delta_{ij}=(r_i-r_j)\bmod L.
$$

其中 $d_h$ 是每头的特征宽度。沿 $j$ 做 softmax 后，用得到的权重汇总值向量。注意力输出和宽度为 $2C$ 的 GELU 前馈层分别带残差连接，前馈层也先做层归一化。空间位置通过周期相对位移进入注意力。

**振幅读出。** 两种模型默认将末层特征缩放后逐元素应用 `SinhShift`，再对格点和通道取平均。这一步保留实波函数变号的能力。`--no-use-sinh` 改用指数读出。以 $z$ 表示缩放后的单个特征，默认激活为 $e^{\theta_0}(1+\sinh z)$。`Variational` 会随 MinSR 更新整体振幅尺度 $\theta_0$。[激活函数](../quantax_torch/nn/activation.py) · [变分态实现](../quantax_torch/state/variational.py)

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

| 参数 | Transformer 管线行为 |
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

用 `--from-checkpoint` 可以在管线中跳过普通训练，从已有权重开始对称训练。`--initial-weights` 则从给定权重运行全部三个阶段。仓库自带的 `.eqx` 和测量预设 `--network-idx` 对应 ResSum。输出默认写在 `runs/torch/<system>/<timestamp>/`，训练阶段生成日志、PDF 和权重，测量阶段生成 `measurement.log`、`measurement.csv` 和 `summary.json`。控制台在每个阶段开始时打印日志路径。[对称训练入口](../examples_torch/train_symm.py) · [测量入口](../examples_torch/measure.py)

## 验收与架构对照

下面的固定输入检查在 4 × 4 周期方格上验证平移和投影、检查点重载、局域能量以及 MinSR 分块雅可比，并检查更新有限且确实改变参数。纯 Transformer 还比较了内置点群对称性加两项自旋反演求值，与显式展开 16 个版本所得的振幅。[检查脚本](../scripts/check_torch.py)

```bash
OMP_NUM_THREADS=2 .venv/bin/python -m scripts.check_torch --transformer
OMP_NUM_THREADS=2 .venv/bin/python -m scripts.check_torch --pure-transformer
```

两种模型均通过 10 × 10 CUDA 三阶段短跑，每阶段使用 16 个样本，完成 2 步普通训练、2 步对称训练和 3 轮固定权重测量。每个阶段使用 4 次热化提议和每步或每轮 2 次交换提议。检查点能跨阶段加载，能量与中心方差均为有限值。这些短跑用于验证运行流程，架构精度和长时间训练稳定性需要单独评估。

比较架构时，可以从表中的三个近似等参数量配置开始。统一哈密顿量、最终测量扇区、采样指数、测量协议和种子集合，报告相同总 GPU 时间下独立测量的每格点能量、统计误差和中心方差。用分项计时记录采样、局域能量和 MinSR 的耗时，才能看出少做点群投影节省的时间占完整流程的多少。纯 Transformer 从普通训练起就限定在 $A_1$ 扇区，记录这个差异有助于解释训练轨迹。[训练分项基准](../scripts/benchmark_torch_training.py)

测量摘要中的 `energy_per_site` 使用仓库的 Pauli 矩阵约定，`variance` 是总能量的中心方差。与自旋算符口径的论文数据比较时，每格点能量除以 4，总能量方差除以 16。若文献报告每格点方差，还需按其归一化定义换算。方差和测量均值的统计误差应分别报告。[复现结果与论文口径](reproduction-results.md)
