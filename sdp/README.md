# SDP 计算与验证

**低阶与四点直线的交叉项消融。** 在下述 `line4` 命令中分别使用 `--no-line-cross 2x4` 和 `--no-line-cross 3x4`，各自使用新目录并保留末尾的区域参数 `3x4`。前者只禁用二点与四点的 15,120 个交叉矩阵元，后者只禁用三点与四点的 9,072 个交叉矩阵元。两组均保留水平与竖直直线的直接耦合。

**水平与竖直直线的交叉项消融。** 使用已完成的 10×10 `line4` 实验目录 `base`，令 `d` 指向全新的输出目录。运行 `.venv/bin/python -m sdp.direct "$base/coords" "$d" 3x4 --threads 27 --no-line-cross`，再沿用 `line4` 的 Julia 因子导出与两次整数验证流程。程序从 `base/witness.toml` 读取原始算符顺序，通过 `coords/lift.npz` 标记旋转约化后的水平和竖直子空间，保留所有低阶算符及其耦合。[消融程序](line_ablation.py)对原生 Gram 块施加 1,911 条零等式，在 `status.json` 中记录 `max_line_cross`。该参数用于检验全局平方和的表达能力，局域 RDM 不变。

**直线算符的规模和对偶分析。** 运行 `.venv/bin/python -m sdp.line_analysis` 枚举 10×10 周期晶格上最长三至六点直线的全局算符基，输出各自旋块的重数、各阶关联数及稠密系数体积。`dense_coefficient_GiB` 按每个变量在全部块中各存一份完整双精度矩阵计算，实际求解使用稀疏表示。运行 `.venv/bin/python -m sdp.line_analysis "$d"` 读取[导出程序](julia/fourier_exchange.jl)写入的 `witness.toml`，按两侧算符的阶数拆分全局平方和。`nn` 和 `nnn` 是合并对称等价项后的带符号系数；`l1_by_order` 先在每个通道内合并同类项，再按阶数取绝对值之和。各通道可互相抵消，局域 RDM 项另计。

物理推导和结果见[基态能量下界](../docs/sdp-ground-state.md)。从仓库根目录运行。Julia 生成 Wang et al. 的全局算符基和 Fourier 系数，Python 负责联合求解与独立验证。

运行 `OPENBLAS_NUM_THREADS=1 .venv/bin/python -m sdp.plaquettes` 可复算[局域方格谱](plaquettes.py)。输出按方格左下角坐标区分 6 到 9 个自旋的区域。这里对角化的是局域总自旋平方和，和完整周期方格的 ED 对照分开。

## 安装可选依赖

```sh
uv sync --locked --inexact --extra sdp
.venv/bin/python -m sdp.run_julia setup
```

只做 Python 计算时只需第一行。[根项目](../pyproject.toml) 的 `sdp` extra 安装 MOSEK 11.2.12、CVXPY、SCS 和 `juliapkg`，由 [uv.lock](../uv.lock) 锁定，沿用 PyTorch 环境的 NumPy 1.26.3 和 SciPy 1.13.1。`--inexact` 保留另装的 QuSpin。JAX 环境不受影响。

第二行仅首次使用 Julia 或更新 Julia 锁文件后需要。[启动器](run_julia.py) 从[默认锁文件](julia/Manifest.toml)读取 Julia 版本，优先复用匹配的安装。找不到时，`setup` 允许 `juliapkg` 安装运行时，再调用 `Pkg.instantiate()` 恢复包环境。普通 `uv sync` 不会安装 Julia 包。MOSEK 许可证仍需单独配置。

**怎样看内存与进度？** 两个求解入口在 Linux 上都用[独立采样进程](memory.py)每 60 秒写一次 `memory.csv`。`rss_bytes` 是常驻内存，`peak_rss_bytes` 是内核保存的进程历史峰值，`swap_bytes` 是进程交换量。最终峰值以求解摘要中的 `peak_rss_bytes` 为准，除以 $2^{30}$ 得 GiB。`group_` 开头的列是整个 cgroup 的统计，只有任务独占该组时才适合衡量作业开销，不能与进程常驻内存相加。采样途中接入可以取得此前峰值，但不能重建此前的曲线。

**为什么日志一开始是空的？** 上游 `GSB` 先枚举各对称扇区的算符对、做 Pauli 化简和对称归并，再排序去重、组装 JuMP 约束。第一条 `SDP size` 在 `optimize!` 之前才打印。仅第一次上三角枚举，$L=4$ 就有 3,618,289 对，$L=6$ 有 30,775,951 对。$L=4$ 本机总计约 3 分钟，其中 MOSEK 优化约 1 分钟。标准输出也可能缓冲，不能从空日志推断求解器已经启动或任务卡死。先对照内存曲线、CPU 累计时间和进程状态。

**怎样看求解日志？** [Python](solver_log.py) 和 [Julia](julia/solver_log.jl) 的原生 MOSEK 日志沿用神经网络训练的本地时间格式 `YYYY-MM-DD HH:MM:SS,mmm`，精确到毫秒。结束时 `primal`、`dual` 按求解器返回顺序列出两个目标，`abs_gap` 是两者之差的绝对值。Fourier 模型最小化负能量，因此 `MOSEK raw` 与 `spin/site` 的符号相反，后者才是每格点能量。固定因子模型的 `increment (spin/site)` 是解除内部缩放后的增量。两种浮点目标都不能代替 `lower_exact`。供程序解析的 JSON、TOML 和二进制数据保持原格式。

## Python：小体系验证和局域下界

默认使用 MOSEK 11，求解前保存 `local.task.gz`。无许可证时加 `--solver SCS` 或 `--solver CLARABEL`。单元测试显式使用 SCS。

```sh
export OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest -v sdp.test_sdp
.venv/bin/python -m sdp.solve --L 4 --degree 2 --stationary --stability --rdm corner
.venv/bin/python -m sdp.solve --L 10 --degree 2 --basis su2 --patch 3x3 --radius 2 --stationary --stability --tol 1e-6 --rdm corner
```

[求解器](solve.py) 默认取 $J_1=1,J_2=0.5$，在 `runs/diagnostics/sdp/` 下新建目录。查看 `summary.json` 中的目标、残差和开销，将 `RUN` 设为该目录，再用 `.venv/bin/python -m sdp.certificate "$RUN/certificate.npz"` [复核有理数下界](certificate.py)。去掉 `--rdm corner` 即可比较 7 自旋约束的效果。`--rdm` 可重复，显式区域至多 9 个自旋；`--basis` 可选 `pauli`、`exchange`、`singlet`、`su2`，后三者限二阶。

进行稀疏 NPA 对照，用 `.venv/bin/python -m sdp.solve --L 4 --patch corner --degree 2 --radius 1 --tol 1e-6`，再分别只改 `--radius 2` 或只改 `--degree 3`。`--patch corner` 选择算符的支撑，不等于 `--rdm corner` 施加完整区域正性。

[统计对照](compare.py) 读取指定测量目录中的逐轮能量；默认每批 10 轮。

```sh
.venv/bin/python -m sdp.compare runs/j1j2_square_10x10_J1-1_J2-0.5/20261209_184724/summary.json
```

## SU(2) 重叠约束与对称性 ED

**仅保存模型。** 若求解内存超出预算，使用 `.venv/bin/python -m sdp.direct "$out/coords" "$out/archive" 3x4 --threads 27 --save-only`。程序将模型写入 `direct.task.gz`，释放原模型后用 MOSEK 回读，核对维度和线性矩阵非零元数，确认没有内点解后写入 `archive.json`。保留原始 `coords` 目录供后续导出和验证使用。

**直接构造 9 和 12 自旋联合 SDP。** [直接建模程序](direct.py)只读取 Julia 生成的全局 Fourier 系数和算符基。每个局域区域都从头生成并保存独立的 `direct.task.gz`，同时求解全局和局域变量。以下命令使用 6×6 周期晶格，给单线程任务保留 CPU 0，给 GPU 调度保留 CPU 28–31。先在子 shell 中设置亲和性，避免影响其他任务。

```bash
(
set -eu
taskset -pc 1-27 "$BASHPID"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=27
mkdir -p runs/diagnostics/sdp
out=$(mktemp -d runs/diagnostics/sdp/direct6-XXXXXX)
echo "$out"
mkdir "$out/base"
exchange() { julia --startup-file=no --project=sdp/julia sdp/julia/fourier_exchange.jl "$1" 6 baseline "$2"; }
exchange build-joint "$out/base"
for shape in 3x3 3x4; do
    d="$out/$shape"
    mkdir "$d"
    .venv/bin/python -u -m sdp.direct "$out/base" "$d" "$shape" --threads 27 > "$d/solver.log" 2>&1 &
    pid=$!
    .venv/bin/python sdp/memory.py "$pid" "$d/memory.csv" &
    sampler=$!
    rc=0; wait "$pid" || rc=$?
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" || true
    test "$rc" = 0
    exchange export "$d"
    .venv/bin/python -m sdp.verify_direct "$d" --cross-check > "$d/cross.json"
    .venv/bin/python -m sdp.verify_direct "$d" > "$d/replay.json"
done
.venv/bin/python -m sdp.direct "$out/base" "$out/cost-4x4" 4x4 --estimate
)
```

[整数验证](verify_direct.py)使用 `witness.toml` 和 `local.json`，首次运行保存 `local-factor.npz`，重验时从已有整数因子计算修正量。比较两次的 `lower_exact` 应得到相同分数。`--cross-check` 额外比较直接计算基与总自旋基的局域谱，不参与下界计算。`4x4` 只开放资源估算，`dense_link_bytes` 仅计入稠密共享项系数表。运行 `OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest -q sdp.test_direct` 可检查配对映射、区域等价性、正性修正和资源计数。

**4×4。** 将 `exchange` 中的晶格边长改为 4，循环仅保留 `3x4`。区域横跨整个周期，建模时对四种水平循环平移取平均，验证时在计算基中独立重建这四项。

**8×8 和 10×10。** 沿用上面的直接建模流程，分别将 `exchange` 中的晶格边长 6 改为 8、10，每次使用新目录，只求解 `3x4`。8×8 沿用全局算符基；10×10 在 `build-joint` 后运行 `.venv/bin/python -m sdp.pair_reduce "$out/base" "$out/reduced"`，再用 `"$out/reduced"` 作为 `sdp.direct` 的输入。[全局配对约化](pair_reduce.py)对四阶、六阶关联直接代入配对恒等式，对八阶关联使用[有理消元](invariants.py)。重验时从未约化的平方和因子重新计算残差。

**16 自旋装配与资源评估。** 对上面 6×6 的 `base` 先运行 `sdp.pair_reduce`，再运行 `.venv/bin/python -m sdp.square_plan "$out/reduced" "$out/square"`。[装配程序](square_plan.py)写出配对乘积的稀疏系数 `polynomials.npz`、对应的 `columns.json` 和内存估算 `summary.json`。`spanning_equalities` 包含线性相关的等式，`independent_equalities` 按对称性计算独立维数。`dense_bytes` 是消除冗余后展开到所有半正定块所需的稠密存储量，不包括求解器的额外内存。

在同一目录下运行 `OPENBLAS_NUM_THREADS=1 .venv/bin/python -m sdp.square_action "$out/square"` 可检验[矩阵自由乘法](square_action.py)。令 $W(x)$ 为局域乘子 $x$ 对应的正性约束矩阵。程序在零磁化子空间中按顺序应用 $2P_{ij}-I$，对方格的 8 种对称变换取平均，返回 $W(x)v$ 和 $v^\mathsf T W(x)v$ 对 $x$ 的梯度 $g$。检查 $x^\mathsf T g=v^\mathsf T W(x)v$ 时使用全部 36,245 个系数，包括线性相关的等式。一次乘法可以绕过稠密系数表，但不能单独判定 $W(x)$ 半正定。

**16 自旋局域正性检验。** 用 `OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=8 .venv/bin/python -m sdp.square_spectrum "$out/square" "$out/spectrum"` 检查一组固定随机乘子。需要支持 OpenMP 的 `g++`。[Walsh 变换](walsh.cpp)按翻转格点集合计算矩阵元，针对给定乘子只存一份零磁化子空间矩阵。[Lanczos 检验](square_spectrum.py)寻找负方向 $v$，再用独立的交换算符乘法核对本征方程和全部梯度。输出的 `test_eigenvalue` 属于随机局域算符，不是 Hamiltonian 的基态能量。

**16 自旋联合诊断。** 使用同一份 6×6 配对约化系数和由它生成的 4×4 稀疏装配目录，运行 `OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=12 .venv/bin/python -m sdp.square_cuts "$out/reduced" "$out/square" "$out/cuts" --rounds 3 --radius 0.001`。[诊断程序](square_cuts.py)在每轮求解前保存 `master.task.gz`，随后把乘子、负方向和对应约束写入 `direction.npz`。`status.json` 中的 `master_primal` 和 `master_dual` 只对应有限条方向约束和临时乘子范围，不能用作能量下界。用前一轮的 `gradient` 与后一轮的 `x` 做内积，可检验旧约束是否生效。

默认每轮只搜索一个负方向。追加 `--batch 4` 后，同一轮的四个最低本征向量共用一份局域矩阵。只对期望小于 $-10^{-8}$ 的方向添加约束，额外方向分别保存为 `direction-01.npz` 等。`negative_directions` 记录本轮发现的负方向数，`cuts` 记录本轮求解前已加入的约束数。

**10×10 扩展算符基。** `standard` 保留三阶基线，`plaquette`、`line4`、`tee`、`zigzag`、`ell` 分别增加方格、直线、T 型、Z 型和 L 型四点算符。`oi` 同时加入方格和直线，`all5` 同时加入五种最近邻连通构型。`diagonal`、`diamond`、`diagbend` 对应对角直线、菱形和对角折线，`parallel`、`diagpair`、`mixed` 对应两条分离的最近邻键、两条分离的对角键和混合键。`radius4` 只扩展双点距离。用 `julia --startup-file=no --project=sdp/julia sdp/julia/draw_four_sites.jl` 从[建模坐标](julia/fourier.jl)输出[构型图](../assets/sdp/four-sites.svg)的 SVG 源码。以下命令只建模和检查分块谱。

```bash
(
set -eu
taskset -pc 1-27 "$BASHPID"
export OPENBLAS_NUM_THREADS=1
basis=plaquette
out=$(mktemp -d runs/diagnostics/sdp/expanded-XXXXXX)
echo "$out"
mkdir "$out/base"
julia --startup-file=no --project=sdp/julia sdp/julia/fourier_exchange.jl build-joint 10 baseline "$out/base" "$basis"
.venv/bin/python -m sdp.pair_reduce "$out/base" "$out/reduced"
julia --startup-file=no --project=sdp/julia sdp/julia/spin_project.jl "$out/reduced"
.venv/bin/python -m sdp.global_spin "$out/reduced" "$out/spin"
)
```

[全局分块](global_spin.py)保存 `lift.npz`，供 `sdp.direct` 从 `spin` 目录求解后还原原始 Fourier 基下的 Gram 矩阵。导出时在 `fourier_exchange.jl export 10 baseline` 的输出目录参数之后追加与建模相同的 `basis` 值，再按上述流程做两次整数验证。

**四点方格算符的 RDM 对照。** 固定 `basis=plaquette`，完成下述坐标变换后，三组求解共用同一份 `coords` 目录。分别执行 `.venv/bin/python -m sdp.direct "$out/coords" "$d" "$shape" --threads 27`，其中 `shape` 依次取 `none`、`3x3`、`3x4`，每组使用独立输出目录 `d`。`none` 仅保留全局矩矩阵约束，整数验证直接检查全局平方和展开残差，跳过局域谱检查。三组均使用 `plaquette` 导出因子，比对两次验证的 `lower_exact`。

**按格点集合变换关联坐标。** 在同一个子 shell 中运行 `.venv/bin/python -m sdp.coordinates "$out/spin" "$out/coords"`，再将 `coords` 用作 `sdp.direct` 的输入。[变换程序](coordinates.py)将作用在对称等价格点集合上的关联分为一组。若某一组在各块中的系数矩阵为 $A_b$，先将 $\sum_b A_b^\mathsf T A_b$ 化为单位矩阵，再对各项的固定随机加权和做正交对角化。奇异或条件数过大的组保留原坐标。程序将可逆变换 $T$ 保存到 `coordinates.npz`，并在 `incidence.json` 记录每个块变换前后的非零关联列数。

代入 $y=Tz$ 后，矩阵系数变成 $A_bT$。对偶的系数匹配方程两边同乘 $T^\mathsf T$，其中也包括局域乘子对应的列。整数验证仍从原始 Pauli 串计算残差。6×6、3×3 区域的 12 线程对照中，换坐标前后 Primal 相差 $4.47\times10^{-10}$，峰值内存为 2.02 GiB 和 2.15 GiB。减少非零列数不保证整次求解更省内存。

**比较两种求解器表示。** `sdp.direct` 默认把每个全局 Gram 矩阵 $Q$ 作为 MOSEK 的半正定矩阵变量。加 `--packed` 后，[装配程序](packed.py)只提取下三角，按列排列，非对角元乘 $\sqrt{2}$。记得到的向量为 $z=\mathrm{svec}(Q)$，则对称系数矩阵 $A$ 满足 $\mathrm{Tr}(AQ)=\mathrm{svec}(A)^\mathsf T z$。求解器在标量变量上匹配系数，用半正定锥约束 $z$。导出前还原 $Q$，后续验证流程不变。这会改变求解器内部的线性系统，内存开销要以实际测量为准。使用新目录分别保存两种表示的模型，避免覆盖已有结果。

6×6 对照使用同一份经八阶配对约化的系数、3×3 区域和 12 个求解线程。原生表示的峰值内存为 2.02 GiB，标量展开后为 21.78 GiB。两者的原始与对偶目标间隙都小于 $3\times10^{-9}$，但整数验证时的系数残差分别为 $3.52\times10^{-6}$ 和 $6.70\times10^{-4}$，Certified 分别为 -0.51456656 和 -0.51522063。优先使用原生表示。

**稳定性对照和 16 自旋分块。** 令 `base` 指向 6×6 的未约化 `baseline` 系数目录。以下命令在 3×4 联合 SDP 中[加入基态稳定性](stability.py)，将额外 Gram 块与原有 Fourier 块分开导出。`square_blocks` 单独检查[16 自旋点群分块](square_blocks.py)的维数、简并度和小体系能量。

```bash
(
set -eu
taskset -pc 1-27 "$BASHPID"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=27
out=$(mktemp -d runs/diagnostics/sdp/stability-XXXXXX)
echo "$out"
.venv/bin/python -m sdp.stability prepare "$base" "$out/input"
.venv/bin/python -u -m sdp.direct "$out/input" "$out" 3x4 --threads 27 > "$out/solver.log" 2>&1 &
pid=$!
.venv/bin/python sdp/memory.py "$pid" "$out/memory.csv" &
sampler=$!
rc=0; wait "$pid" || rc=$?
kill "$sampler" 2>/dev/null || true
wait "$sampler" || true
test "$rc" = 0
.venv/bin/python -m sdp.stability extract "$out" "$out/export"
julia --startup-file=no --project=sdp/julia sdp/julia/fourier_exchange.jl export 6 baseline "$out/export"
.venv/bin/python -m sdp.verify_direct "$out/export" --cross-check > "$out/cross.json"
.venv/bin/python -m sdp.verify_direct "$out/export" > "$out/replay.json"
OPENBLAS_NUM_THREADS=6 .venv/bin/python -m sdp.square_blocks "$out/d4.json"
.venv/bin/python -m unittest -q sdp.test_extensions
)
```

**6×6 联合求解。** [联合建模程序](joint.py)读取 Julia 导出的同一份全局和局域系数及 Pauli 串索引。`full` 沿用原奇偶块，`dense` 施加局域 SU(2) 恒等式但保留奇偶块，`spin` 进一步按总自旋分块。三个模型都重新求解全部 Fourier 块。分块版先把 Gram 矩阵还原到原始局域基，再导出整数因子。[验证程序](verify_witness.py)根据证书中的 `su2_local` 标志决定是否对残差做精确旋转平均。

```bash
set -e
export OPENBLAS_NUM_THREADS=1
out=$(mktemp -d runs/diagnostics/sdp/joint6-XXXXXX)
mkdir "$out/full"
exchange() { julia --startup-file=no --project=sdp/julia sdp/julia/fourier_exchange.jl "$1" 6 3x3 "$2"; }
exchange build-joint "$out/full"
.venv/bin/python -m sdp.joint "$out/dense" --source "$out/full" --dense
.venv/bin/python -m sdp.joint "$out/spin" --source "$out/full"
for mode in full dense spin; do
    d="$out/$mode"
    .venv/bin/python -m sdp.solve_fourier11 "$d"
    v=$d
    if [[ $mode != full ]]; then
        .venv/bin/python -m sdp.joint "$d"
        v="$d/lifted"
    fi
    exchange export "$v"
    .venv/bin/python -m sdp.verify_witness "$v/witness.toml" > "$d/verified.json"
done
```

[重叠约束](overlap.py)使用已验证的 3×3 方格平方和因子。将 `WITNESS` 设为对应的 `witness.toml` 路径。`status.json` 的目标值是局域增量，`verified.json` 的 `lower_exact` 才是相加后的每格点下界。区域可选 `3x3`、`3x4` 或 `4x4`。求解前保存 `overlap.task.gz`，重验时读取已有乘子。

```sh
.venv/bin/python -m sdp.overlap "$WITNESS" runs/diagnostics/sdp/overlap12 3x4
.venv/bin/python -m sdp.overlap "$WITNESS" runs/diagnostics/sdp/overlap12 3x4 --verify-only
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest -q sdp.test_sdp sdp.test_overlap
```

[对称性 ED](sector_ed.py)需要支持 OpenMP 的 `g++`，运行时编译[轨道枚举和矩阵乘法](orbits.cpp)。先用 4×4 完整零磁化子空间校验，再运行 6×6。`state.npz` 保存代表构型、轨道大小与归一化轨道基上的波函数系数，`summary.json` 记录扇区、能量、残差和峰值内存。输出目录须不存在。

```sh
OMP_NUM_THREADS=28 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m sdp.sector_ed 4 runs/diagnostics/sdp/ed4
OMP_NUM_THREADS=28 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m sdp.sector_ed 6 runs/diagnostics/sdp/ed6
```

## Julia：对照 Wang et al. 表 XI 至 XIII

[默认环境](julia/Project.toml)使用 Mosek.jl 11.2.1，本机加载 MOSEK 11.2.12。[兼容环境](julia/mosek10/Manifest.toml)保留 Mosek.jl 10.0.2 和本机 MOSEK 10.0.46。两者使用同一份 Julia 1.10.14、JuMP 1.33.0、MosekTools 0.15.11 和 [QMBCertify 0.1.0 历史提交](https://github.com/wangjie212/QMBCertify/tree/9cf8bc657d1c55e47e6c92df24bf7be9c143205a)。Julia 锁文件固定接口包版本，原生库的补丁版本以 `license` 输出为准。

复现旧环境时先运行 `.venv/bin/python -m sdp.run_julia --mosek10 setup`，后续在子命令前保留 `--mosek10`，如 `.venv/bin/python -m sdp.run_julia --mosek10 license`。直接运行 Julia 时，默认环境对应 `--project=sdp/julia`，兼容环境对应 `--project=sdp/julia/mosek10`。

```sh
.venv/bin/python -m sdp.run_julia check
.venv/bin/python -m sdp.run_julia license
.venv/bin/python -m sdp.run_julia test --full
.venv/bin/python -m sdp.run_julia 4 --fourier
```

`check` 和[分块测试](julia/test_fourier.jl)不调用求解器。2026-12-15 本机通过四个尺寸的算符列表检查、`license` 测试（最优值为 2 的小 SDP）和 $L=4$ 原版与双向分块对照。若换机器时报 1008，请检查 `~/mosek/mosek.lic`；符合资格时可申请 [MOSEK 个人学术许可](https://www.mosek.com/products/academic-licenses/)，不要将文件提交到 Git。

将最后一行的 4 换成 6、8、10 即可计算相应尺寸。保留 `--fourier` 使用[双向平移分块](julia/fourier.jl)，去掉则调用原版 `GSB`。二者使用相同的历史版 Pauli 算符基和化简规则，但内存、耗时和日志详细程度不同。每次只跑一个大尺寸，先看峰值再扩大。`--fourier` 后可另加一个消融参数：`no-plaquettes` 去掉四点方格算符，`short-pairs` 将上游 `extra` 设为 `false`，`corner` 额外加 7 自旋约化态正性。消融结果单独标识，不参与默认基准的验收。

给 `test_fourier.jl` 追加 `--full`，分别检查 $6\times6$ 和 $8\times8$ 的全部 36 和 64 个动量。测试直接合并重复平移副本的振幅，在两个自旋代表扇区内比较复 Fourier 块与点群约化后的实块本征谱。给求解命令追加 `--fourier table-ix` 则使用同一算符基计算 $J_2=0$，只对照论文表 IX，不替代表 XII 的受挫结果。

[求解入口](julia/reproduce_wang.jl)为每次计算在 `runs/diagnostics/sdp/` 下新建目录，包括 4×4。原版 `GSB` 检查解状态及与论文表值的绝对差是否超过 $10^{-5}$；Fourier 实验仅在 `summary.toml` 记录差值。与[原示例](https://github.com/wangjie212/QMBCertify/blob/9cf8bc657d1c55e47e6c92df24bf7be9c143205a/examples/example.jl)不同，这里显式传入两个键代表和系数 `[1.5, 0.75]`。只设 `J2` 不会改变无能量窗口时的目标。[旧版源码](https://github.com/wangjie212/QMBCertify/blob/9cf8bc657d1c55e47e6c92df24bf7be9c143205a/src/sos.jl) 的 `posepsd` 只作用于链。

`optimal` 表示原生解状态为 `OPTIMAL` 且目标和残差均有限，`normal_termination` 单独表示终止码为 `OK`。`STALL + OPTIMAL` 的有限解通过数值验收。旧归档中的 `optimal` 曾同时要求正常终止，应按 `status` 和 `return_code` 分别解读。Fourier 模型的整数验证独立执行，核对 `verified.json` 中的 `lower_exact` 和 `residual_l1_exact` 判断下界及修正量。

### 使用 MOSEK 11 从头建立 Fourier 模型

[Julia 入口](julia/fourier_exchange.jl)重新枚举算符和平移轨道，输出右端项及各块的稀疏系数。[Python 入口](solve_fourier11.py)用 MOSEK 11.2.12 创建空模型，填入系数，保存 `fourier.task.gz` 后直接优化内存中的模型。`status.json` 记录建模与求解版本、模型 SHA-256、组装时间、优化时间和进程峰值内存。`timing.txt` 等外部计时文件由实验队列另行生成。

在仓库根目录运行以下命令。`L` 可选 4、6、8、10。`variant` 取 `baseline` 时只使用全局矩阵，取 `2x2`、`2x3`、`corner`、`disjoint`、`2x4`、`notch` 或 `3x3` 时分别加入单方格、共边、共顶点、对角不相交、长条、缺角和完整方块区域的局域正性。每次使用空目录。

在 Python 求解命令后加 `--mode unscaled` 可关闭内点法自动缩放，`--mode dual` 请求对偶形式（核对日志中实际采用的形式），`--mode balanced` 按各等式系数矩阵的合并 Frobenius 范数选择最接近其倒数的二次幂缩放因子，同步缩放右端。后者保留目标与 Gram 变量，缩放后的残差不能直接与原始残差比较，以实空间整数验证为准。省略 `--mode` 时使用默认设置。

```bash
set -e
L=4; variant=baseline
mkdir -p runs/diagnostics/sdp
out=$(mktemp -d "runs/diagnostics/sdp/native11-L$L-$variant.XXXXXX")
exchange=(julia --startup-file=no --project=sdp/julia sdp/julia/fourier_exchange.jl)
taskset -c 0-27 "${exchange[@]}" build "$L" "$variant" "$out" > "$out/solver.log" 2>&1
taskset -c 0-27 .venv/bin/python -u sdp/solve_fourier11.py "$out" >> "$out/solver.log" 2>&1
taskset -c 0-27 "${exchange[@]}" export "$L" "$variant" "$out" >> "$out/solver.log" 2>&1
taskset -c 0-27 .venv/bin/python -m sdp.verify_witness "$out/witness.toml" > "$out/partial-verified.json"
mv "$out/partial-verified.json" "$out/verified.json"
```

默认 `setup` 会核对 Python 和 Julia 加载的 MOSEK 原生版本。若不一致，将 `MOSEKBINDIR` 指向与 Python 相同版本的 MOSEK 发行包的 `bin` 目录，运行 `julia --project=sdp/julia -e 'using Pkg; Pkg.build("Mosek")'`，再执行 `setup`。

### 默认保存与重求 MOSEK 模型

建模完成后，[原版入口](julia/gsb_checkpoint.jl)在 JuMP 将模型交给 MOSEK 后保存 `gsb.task.gz`；[双向分块入口](julia/fourier.jl)在最后一个矩阵块组装完成后保存 `fourier.task.gz`。两者都先写临时文件，改名成功后才启动优化。`solver.log` 中的 `Saved` 给出完整路径。`check`、`license`、`test` 不保存模型。

本机 32 线程环境下，[启动器](run_julia.py)将新求解和重求进程限制在 CPU 0–27，默认给 MOSEK 28 个线程，留出 CPU 28–31 给 GPU 调度和系统。其他 CPU 数量或自定义亲和性下保留原配置。

将 `RUN_DIR` 设为原运行目录，按模型类型选择一条命令。模型路径后可依次指定线程数和内点法线性系统的最大迭代精化步数。第一条命令沿用 6×6 诊断的最多 8 步精化，不改收敛容差。

```sh
.venv/bin/python -m sdp.run_julia --mosek10 replay "$RUN_DIR/gsb.task.gz" 28 8
.venv/bin/python -m sdp.run_julia replay "$RUN_DIR/fourier.task.gz"
```

6×6 停滞排查按 A、B、C 顺序进行。A 在原模型上加 `--dual-unscaled`，请求对偶形式并关闭自动缩放。MOSEK 10.0.46 对这个 SDP 报警告 950，实际仍解原问题。B 从原模型删除空行列，C 从同一原模型删除空行列及逐项验证的同号或反号重复行列。B、C 是预处理实验，输出目录必须尚不存在。三者均保留原收敛容差。

```bash
.venv/bin/python -m sdp.run_julia --mosek10 replay "$RUN_DIR/gsb.task.gz" 28 8 --dual-unscaled
# 仅在上一步停滞时执行下一步，MODE 先取 B，必要时再取 C。
MODE=B
julia --project=sdp/julia/mosek10 sdp/julia/reduce_gsb.jl "$RUN_DIR/gsb.task.gz" "$RUN_DIR/reduce-$MODE" "$MODE"
.venv/bin/python -m sdp.run_julia --mosek10 replay "$RUN_DIR/reduce-$MODE/gsb.task.gz" 28 8 --dual-unscaled
```

C 仍停滞时，C2 根据 6×6 原始算符的平移相位核对相关坐标，同时恢复默认缩放。输入仍是最初的 `gsb.task.gz`。输出的 `projection.toml` 记录保留坐标和最大系数差。

```bash
julia --project=sdp/julia/mosek10 sdp/julia/reduce_gsb.jl "$RUN_DIR/gsb.task.gz" "$RUN_DIR/reduce-C2" C2
.venv/bin/python -m sdp.run_julia --mosek10 replay "$RUN_DIR/reduce-C2/gsb.task.gz" 28 8
```

[重求入口](julia/replay.jl)跳过 Pauli 算符基和矩阵组装，从头优化已保存的任务。每次重求在原目录下新建 `replay-*`，分别写入 `solver.log`、`memory.csv` 和 `status.toml`。它按模型的最大化或最小化方向换算能量，保留原始终止码、可行性违反量和间隙。模型文件不含迭代进度或 Pauli 算符基到整数因子的映射。更改耦合、算符基或约束需要重新建模；需要 `witness.toml` 时用下面的导出命令。

### 全局平方和复核

在仓库根目录运行以下命令。第二行的路径换成第一行打印的求解日志所在目录。复核器需要 Python 3.11 或更新版本和 NumPy，无需 Julia 或 MOSEK。

```sh
.venv/bin/python -m sdp.run_julia 4 --fourier witness
.venv/bin/python -m sdp.verify_witness "$RUN_DIR/witness.toml"
```

`witness` 导出 $J_1=1,J_2=0.5$ 基准模型的 certificate，即 `witness.toml` 中的整数因子、算符和归一化数据。换成 `corner` 时，模型加入 7 自旋正性，并额外导出两个局域块的因子。[导出器](julia/fourier.jl)在比较论文表值之前保存数据。[verifier](verify_witness.py) 从实空间 Pauli 串重算平方和，不读取求解器目标值。输出中 `L` 是晶格边长，`lower_exact` 是每格点 Certified lower bound 的精确分数，`lower_approx` 是近似小数。与论文表值的差异另行比较。

<details>
<summary>本机旧版动态库兼容问题</summary>

仅在确认 MOSEK 10.0.46 报 `cannot enable executable stack` 且路径匹配时，清除该库的可执行栈标记并重启 Julia。本机已执行 `uvx patchelf --clear-execstack ~/.julia/packages/Mosek/5QnPP/deps/src/mosek/10.0/tools/platform/linux64x86/bin/libmosek64.so.10.0`。这与许可错误 1008 无关。

</details>
