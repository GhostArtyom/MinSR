# 方格 Heisenberg 模型的 SDP 实验记录

主要结果见 [bounds.csv](bounds.csv)。3×4 RDM 主表每组只列一个 Certified，`refined/verified.json` 保存精确分数，`refined/refinement.log` 记录平方和修正。复验时从 [sources.txt](sources.txt) 找到对应的完整因子目录，使用 `.venv/bin/python -m sdp.verify_direct` 加该目录路径。求解器的 Numerical、间隙和解状态来自同一次求解的 `status.json`。

## 本机模型与验证数据

模型放在对应实验目录的第一层，与求解日志和结果并列。本机的 `local-files.tsv` 按文件列出归档路径、字节数和原始路径，第一列相对于本目录，第三列相对于 `runs/diagnostics/sdp/`。模型与大型验证文件使用硬链接，不随 Git 分发。两个路径共享同一份数据，**请勿原地改写**；重算时使用新的输出目录。Git 归档文件的完整性另由 [SHA256SUMS](SHA256SUMS) 检查。

| 目录 | 模型文件 | 内容 |
|---|---|---|
| `GSB/L4`、`GSB/L6`、`GSB/L8` | `gsb.task.gz` | 6×6 主目录为去重模型，`original/` 保留去重前版本；8×8 为中断前保存的模型 |
| `RDM/L*/` 下的各实验 | `fourier.task.gz` 或 `direct.task.gz` | 与各组结果对应的 Fourier 或直接建模版本 |
| `four/` 下的各实验 | `direct.task.gz` | 四点构型和三组交叉项消融，包括仅建模的构型 |
| `ABC/A-*` | `direct.task.gz` | 原算符基与直线的 RDM 对照；B 和 C 分别为计数及已有解的分析 |

以 `four/line4/` 为例，`direct.task.gz` 是优化前的模型；`coords/` 保存同一次建模的系数、算符顺序和坐标变换。`gram.bin` 和 `lifted.bin` 分别保存约化及还原后的 Gram 矩阵。`witness.toml`、`local.json` 和 `local-factor.npz` 用于[独立验证](../../sdp/verify_direct.py)。从仓库根目录重验这一组的命令为 `.venv/bin/python -m sdp.verify_direct runs/sdp/four/line4`。求解前保存的任务可以重新优化，不能从中断迭代继续。

## 实验结果与日志

[二点 × 四点消融](four/line4-D2/verified.json)与[三点 × 四点消融](four/line4-D3/verified.json)均以完整直线模型为起点，每次只禁用一类交叉项。各目录的 `status.json` 记录被限制的矩阵元数量和最大绝对值，`timing.json` 记录分阶段耗时与内存。

[直线交叉项消融](four/line4-no-cross/status.json)复用 `four/line4` 的全局系数，新增 1,911 条 Gram 等式。计时从读取系数开始，分阶段记录见 [timing.json](four/line4-no-cross/timing.json)，[整数验证](four/line4-no-cross/verified.json)和[复验](four/line4-no-cross/replay.log)给出同一精确分数。`ABC` 记录 RDM 对照、规模计数与各构型的平方和分析。

[下界汇总](bounds.csv)按实验列出数值解、整数验证下界、对偶间隙、残差和求解状态。下界由精确分数向下截取到小数点后 8 位。GSB 的去重记录仅保留源模型文件名。

[研究正文](../../docs/sdp-ground-state.md)中的能量均按自旋算符口径折算到每格点。原始目录对应关系见 [sources.txt](sources.txt)，第二列相对于 `runs/diagnostics/sdp/`。在本目录执行 `sha256sum -c SHA256SUMS` 可检查归档文件的完整性。

- `GSB`：QMBCertify 的 [4×4 结果](GSB/L4/summary.toml)和 [6×6 去重后结果](GSB/L6/status.toml)。
- `ED`：[4×4](ED/L4/summary.json) 和 [6×6](ED/L6/summary.json) 的精确对角化对照。
- `RDM`：按晶格边长、局域区域整理第 3 节对照。10×10 使用四点方格算符的条目以 `plaquette-` 开头，3×4 的结果复用 [four/plaquette](four/plaquette/refined/verified.json)。
- `four`：第 4 节的 10×10 四点算符实验，固定 3×4 RDM。`standard` 为原算符基，`line4` 为直线，`diagonal` 为对角直线。`diagonal` 和 `oi` 复用上一轮建模数据，建模日志单列在 `build` 下。

以直线为例，[求解日志](four/line4/solver.log)记录迭代，[求解状态](four/line4/status.json)给出原始和对偶目标，[整数验证](four/line4/refined/verified.json)中的 `lower_exact` 为下界的精确分数。[分阶段记录](four/line4/timing.json)依次给出秒数和峰值内存字节数。[汇总](four/line4/summary.json)计入首次整数验证，排除二次验证。`tee` 建模的原始墙钟时间含约 1451 秒暂停。

`plan.json` 中的内存为估计值。方格与直线组合 `oi` [触及任务内存上限](four/oi/termination.log)，未获得最终下界。`tee`、`zigzag`、`ell`、`diagbend`、`mixed`、`all5` 仅导出模型，`archive/` 保存[回读记录](four/all5/archive/archive.json)，模型统一放在各自的实验目录下。
