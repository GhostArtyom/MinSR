# SDP 计算与验证

物理推导、结果和研究方向见[用半正定规划研究量子多体系统的基态能量](../docs/sdp-ground-state.md)。从仓库根目录运行。Python 计算局域松弛，Julia 对照 Wang 的全局算符基。

运行 `OPENBLAS_NUM_THREADS=1 .venv/bin/python -m sdp.plaquettes` 可复算[局域方格谱](plaquettes.py)。输出按方格左下角坐标区分 6 到 9 个自旋的区域。这里对角化的是局域总自旋平方和，和完整周期方格的 ED 对照分开。

## 安装可选依赖

```sh
uv sync --locked --inexact --extra sdp
.venv/bin/python -m sdp.run_julia setup
```

只做 Python 计算时只需第一行。[根项目](../pyproject.toml) 的 `sdp` extra 安装 MOSEK 11.2.9、CVXPY、SCS 和 `juliapkg`，由 [uv.lock](../uv.lock) 锁定，沿用 PyTorch 环境的 NumPy 1.26.3 和 SciPy 1.13.1。`--inexact` 保留另装的 QuSpin。JAX 环境不受影响。

第二行仅首次使用 Julia 或更新 Julia 锁文件后需要。[启动器](run_julia.py) 从[默认锁文件](julia/Manifest.toml)读取 Julia 版本，优先复用匹配的安装。找不到时，`setup` 允许 `juliapkg` 安装运行时，再调用 `Pkg.instantiate()` 恢复包环境。普通 `uv sync` 不会安装 Julia 包。MOSEK 许可证仍需单独配置。

**怎样看内存与进度？** 两个求解入口在 Linux 上都用[独立采样进程](memory.py)每 60 秒写一次 `memory.csv`。`rss_bytes` 是常驻内存，`peak_rss_bytes` 是内核保存的进程历史峰值，`swap_bytes` 是进程交换量。最终峰值以求解摘要中的 `peak_rss_bytes` 为准，除以 $2^{30}$ 得 GiB。`group_` 开头的列是整个 cgroup 的统计，只有任务独占该组时才适合衡量作业开销，不能与 RSS 相加。采样途中接入可以取得此前峰值，但不能重建此前的曲线。

**为什么日志一开始是空的？** 上游 `GSB` 先枚举各对称扇区的算符对、做 Pauli 化简和对称归并，再排序去重、组装 JuMP 约束。第一条 `SDP size` 在 `optimize!` 之前才打印。仅第一次上三角枚举，$L=4$ 就有 3,618,289 对，$L=6$ 有 30,775,951 对。$L=4$ 本机总计约 3 分钟，其中 MOSEK 优化约 1 分钟。标准输出也可能缓冲，不能从空日志推断求解器已经启动或任务卡死。先对照内存曲线、CPU 累计时间和进程状态。

## Python：小体系验证和局域下界

默认使用 MOSEK 11，求解前保存 `local.task.gz`。无许可证时加 `--solver SCS` 或 `--solver CLARABEL`。单元测试显式使用 SCS。

```sh
export OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest -v sdp.test_sdp
.venv/bin/python -m sdp.solve --L 4 --degree 2 --stationary --stability --rdm corner
.venv/bin/python -m sdp.solve --L 10 --degree 2 --basis su2 --patch 3x3 --radius 2 --stationary --stability --tol 1e-6 --rdm corner
```

[求解器](solve.py) 默认取 $J_1=1,J_2=0.5$，在 `runs/diagnostics/sdp/` 下新建目录。查看 `summary.json` 中的目标、残差和开销，将 `RUN` 设为该目录，再用 `.venv/bin/python -m sdp.certificate "$RUN/certificate.npz"` [复核有理数下界](certificate.py)。去掉 `--rdm corner` 即可比较 7 自旋约束的效果。`--rdm` 可重复，显式区域至多 9 个自旋；`--basis` 可选 `pauli`、`exchange`、`singlet`、`su2`，后三者限二阶。

复核正文第 8.1 节的稀疏 NPA 对照，用 `.venv/bin/python -m sdp.solve --L 4 --patch corner --degree 2 --radius 1 --tol 1e-6`，再分别只改 `--radius 2` 或只改 `--degree 3`。`--patch corner` 选择词的支撑，不等于 `--rdm corner` 施加完整区域正性。

[统计对照](compare.py) 读取指定测量目录中的逐轮能量；默认每批 10 轮。[选基脚本](guide.py) 使用根目录 PyTorch 环境加载论文权重，采用正式测量的默认热化与扫步数，可能耗时较长。输出文件须不存在。

```sh
.venv/bin/python -m sdp.compare runs/j1j2_square_10x10_J1-1_J2-0.5/20261209_184724/summary.json
.venv/bin/python -m sdp.guide runs/diagnostics/sdp/directions.json --preset 1 --device cpu
.venv/bin/python -m sdp.solve --L 10 --degree 2 --directions runs/diagnostics/sdp/directions.json
```

## Julia：对照 Wang 表 XI 至 XIII

[默认环境](julia/Project.toml)使用 Mosek.jl 11.2.1，本机加载 MOSEK 11.2.11。[兼容环境](julia/mosek10/Manifest.toml)保留 Mosek.jl 10.0.2 和本机 MOSEK 10.0.46。两者使用同一份 Julia 1.10.14、JuMP 1.33.0、MosekTools 0.15.11 和 [QMBCertify 0.1.0 历史提交](https://github.com/wangjie212/QMBCertify/tree/9cf8bc657d1c55e47e6c92df24bf7be9c143205a)。Julia 锁文件固定接口包版本，原生库的补丁版本以 `license` 输出为准。

复现旧环境时先运行 `.venv/bin/python -m sdp.run_julia --mosek10 setup`，后续在子命令前保留 `--mosek10`，如 `.venv/bin/python -m sdp.run_julia --mosek10 license`。直接运行 Julia 时，默认环境对应 `--project=sdp/julia`，兼容环境对应 `--project=sdp/julia/mosek10`。

```sh
.venv/bin/python -m sdp.run_julia check
.venv/bin/python -m sdp.run_julia license
.venv/bin/python -m sdp.run_julia test --full
.venv/bin/python -m sdp.run_julia 4 --fourier
```

`check` 和[分块测试](julia/test_fourier.jl)不调用求解器。2026-12-15 本机通过四个尺寸的算符列表检查、`license` 测试（最优值为 2 的小 SDP）和 $L=4$ 原版与双向分块对照。若换机器时报 1008，请检查 `~/mosek/mosek.lic`；符合资格时可申请 [MOSEK 个人学术许可](https://www.mosek.com/products/academic-licenses/)，不要将文件提交到 Git。

将最后一行的 4 换成 6、8、10 即可计算相应尺寸。保留 `--fourier` 使用[双向平移分块](julia/fourier.jl)，去掉则调用原版 `GSB`。二者使用相同的历史版 Pauli 词表和化简规则，但内存、耗时和日志详细程度不同。每次只跑一个大尺寸，先看峰值再扩大。`--fourier` 后可另加一个消融参数：`no-plaquettes` 去掉四点方格词，`short-pairs` 将上游 `extra` 设为 `false`，`corner` 额外加 7 自旋约化态正性。消融结果单独标识，不参与默认基准的验收。

给 `test_fourier.jl` 追加 `--full`，分别检查 $6\times6$ 和 $8\times8$ 的全部 36 和 64 个动量。测试直接合并重复平移副本的振幅，在两个自旋代表扇区内比较复 Fourier 块与点群约化后的实块本征谱。给求解命令追加 `--fourier table-ix` 则使用同一词表计算 $J_2=0$，只对照论文表 IX，不替代表 XII 的受挫结果。

[求解入口](julia/reproduce_wang.jl)为每次计算在 `runs/diagnostics/sdp/` 下新建目录，包括 4×4。原版 `GSB` 检查解状态及与论文表值的绝对差是否超过 $10^{-5}$；Fourier 实验仅在 `summary.toml` 记录差值。与[原示例](https://github.com/wangjie212/QMBCertify/blob/9cf8bc657d1c55e47e6c92df24bf7be9c143205a/examples/example.jl)不同，这里显式传入两个键代表和系数 `[1.5, 0.75]`。只设 `J2` 不会改变无能量窗口时的目标。[旧版源码](https://github.com/wangjie212/QMBCertify/blob/9cf8bc657d1c55e47e6c92df24bf7be9c143205a/src/sos.jl) 的 `posepsd` 只作用于链。

Fourier 的 `optimal` 要求正常终止、解状态为 `OPTIMAL` 且目标和残差均有限。即使发生 `STALL`，只要能取得完整且有限的 Gram 矩阵，仍可导出因子并独立执行整数验证。此时 `optimal` 保持 `false`。核对 `verified.json` 中的 `lower_exact` 和 `residual_l1_exact` 判断下界及修正量。若求解进程崩溃且未保存 Gram 矩阵，仅凭模型文件或迭代日志无法验证该次结果。

### 使用 MOSEK 11 从头建立 Fourier 模型

[Julia 入口](julia/fourier_exchange.jl)重新枚举算符和平移轨道，输出右端项及各块的稀疏系数。[Python 入口](solve_fourier11.py)用 MOSEK 11.2.9 创建空模型，填入系数，保存 `fourier.task.gz` 后直接优化内存中的模型。`status.json` 记录建模与求解版本、模型 SHA-256、组装时间、优化时间和进程峰值 RSS。`timing.txt` 等外部计时文件由实验队列另行生成。

在仓库根目录运行以下命令。`L` 可选 4、6、8、10；`variant` 取 `baseline` 或 `corner`。后者增加 7 自旋局域正性。每次使用空目录。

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

### 8×8 原版模型的跨版本重求记录

MOSEK 10.0.46 在原版 8×8 第 7 步后发生段错误。为保留 Julia 环境，方案 A 用独立 Python 环境中的 MOSEK 11.2.9 读取同一份任务文件。以下命令仅适用于本机这份 8×8 存档，`RUN_DIR` 指向原始模型所在目录，`OUT` 指向新建的独立输出目录。确认没有其他重求任务后再运行。

```bash
taskset -c 0-27 uv run --no-project --python 3.11 --with mosek==11.2.9 --with numpy==2.4.6 \
    python -u sdp/replay_gsb8.py "$RUN_DIR/gsb.task.gz" "$OUT" > "$OUT/solver.log" 2>&1
```

[重求程序](replay_gsb8.py)核对文件 SHA-256、约束数、PSD 块数、系数条目数、目标方向和容差，按 28 线程求解。新版读取旧参数名时会发出警告 511，部分旧选项不再适用。日志记录实际生效的可行性和间隙容差。`status.json` 分别记录正常收敛与表 XII 数值匹配，后者允许每格点绝对差不超过 $10^{-5}$。内存采样见 `memory.csv`。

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

C 仍停滞时，C2 根据 6×6 原始词的平移相位核对相关坐标，同时恢复默认缩放。输入仍是最初的 `gsb.task.gz`。输出的 `projection.toml` 记录保留坐标和最大系数差。

```bash
julia --project=sdp/julia/mosek10 sdp/julia/reduce_gsb.jl "$RUN_DIR/gsb.task.gz" "$RUN_DIR/reduce-C2" C2
.venv/bin/python -m sdp.run_julia --mosek10 replay "$RUN_DIR/reduce-C2/gsb.task.gz" 28 8
```

[重求入口](julia/replay.jl)跳过 Pauli 词表和矩阵组装，从头优化已保存的任务。每次重求在原目录下新建 `replay-*`，分别写入 `solver.log`、`memory.csv` 和 `status.toml`。它按模型的最大化或最小化方向换算能量，保留原始终止码、可行性违反量和间隙。模型文件不含迭代进度或 Pauli 词表到整数因子的映射。更改耦合、词表或约束需要重新建模；需要 `witness.toml` 时用下面的导出命令。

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
