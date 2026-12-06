"""Regenerate the architecture diagrams from the repository root.

Run .venv/bin/python scripts/figures/plot_architectures.py.
"""

from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as DrawingPath


ASSETS = Path(__file__).resolve().parents[2] / "assets"
INK = "#14243b"
LINE = "#587088"
GRAY = ("#f1f5f9", "#a4b5c5")
BLUE = ("#e3f2fc", "#6a9ec5")
PURPLE = ("#eee7fa", "#9b7ac2")
GREEN = ("#e0f3e9", "#69a68e")
WEIGHT = ("#fff1d9", "#ba8a46")
HIGHLIGHT = "#a9cdeb"
DEPTH_AXIS = "#385a73"


def canvas(width, height):
    figure = plt.figure(figsize=(width, height))
    ax = figure.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(0, height), aspect="equal")
    ax.set_axis_off()
    return figure, ax


def box(ax, x, y, width, height, label, colors=GRAY, fontsize=12):
    fill, edge = colors
    ax.add_patch(FancyBboxPatch(
        (x - width / 2, y - height / 2), width, height,
        boxstyle="round,pad=0,rounding_size=0.09", facecolor=fill, edgecolor=edge, linewidth=0.9,
    ))
    ax.text(x, y, label, ha="center", va="center", fontsize=fontsize, linespacing=1.3)


def arrow(ax, *points, color=LINE):
    route = DrawingPath(points, [DrawingPath.MOVETO] + [DrawingPath.LINETO] * (len(points) - 1))
    ax.add_patch(FancyArrowPatch(path=route, arrowstyle="-|>", mutation_scale=9,
                                 color=color, linewidth=1.15))


def gap_arrow(ax, left, right, y, *, padding=0.12):
    arrow(ax, (left + padding, y), (right - padding, y))


def merge(ax, x, y):
    ax.add_patch(Circle((x, y), 0.17, facecolor="white", edgecolor=LINE, linewidth=1.1))
    ax.text(x, y, "+", ha="center", va="center", fontsize=14)


def grid(ax, x, y, width, height, rows, columns, *, colors=BLUE, sheets=1,
         shade_row=None, shade_window=None, stride=0.09):
    """Draw a few representative cells of a matrix or stack of matrices."""
    left, bottom = x - width / 2, y - height / 2
    fill, edge = colors
    for sheet in range(sheets - 1, -1, -1):
        offset = sheet * stride
        ax.add_patch(Rectangle((left + offset, bottom + offset), width, height,
                               facecolor=fill, edgecolor=edge, linewidth=0.8))
    cell_width, cell_height = width / columns, height / rows
    if shade_row is not None:
        ax.add_patch(Rectangle((left, bottom + (rows - 1 - shade_row) * cell_height), width, cell_height,
                               facecolor=HIGHLIGHT, edgecolor="none"))
    if shade_window is not None:
        row, column, size = shade_window
        ax.add_patch(Rectangle((left + column * cell_width, bottom + (rows - row - size) * cell_height),
                               size * cell_width, size * cell_height, facecolor=HIGHLIGHT, edgecolor="none"))
    ax.vlines([left + i * cell_width for i in range(1, columns)], bottom, bottom + height, edge, linewidth=0.5)
    ax.hlines([bottom + i * cell_height for i in range(1, rows)], left, left + width, edge, linewidth=0.5)


def label(ax, x, y, text, *, size=11, color=INK, align="center", weight="normal"):
    ax.text(x, y, text, ha=align, va="center", fontsize=size, color=color, weight=weight, linespacing=1.27)


def band(ax, x, y, width, height, fill):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=0.10",
                                facecolor=fill, edgecolor="none", zorder=0.2))


def save(figure, filename, title):
    svg = StringIO()
    figure.savefig(svg, format="svg", facecolor="white", metadata={"Title": title, "Date": None})
    contents = "\n".join(line.rstrip() for line in svg.getvalue().split("\n"))
    (ASSETS / filename).write_text(contents, encoding="utf-8")
    plt.close(figure)


def resnet_blocks():
    figure, ax = canvas(10, 7.85)
    label(ax, 5, 7.59, "卷积输出沿通道轴叠放，每张网格对应一个通道", size=10, color=DEPTH_AXIS)
    designs = (
        (2.22, "ResNet1", True, "GELU", "对格点和通道取乘积"),
        (7.22, "ResNet2", False, "ReLU", "对格点和通道取平均"),
    )
    for x, title, normalize, activation, output in designs:
        label(ax, x, 7.13, title, size=16, weight="bold")
        band(ax, x - 1.96, 4.47, 3.63, 1.59, "#eef7fc")
        band(ax, x - 1.96, 2.79, 3.63, 1.59, "#eef7fc")
        branch = [(6.40, r"块输入 $x$", GRAY)]
        for index, y in enumerate((5.81, 4.13), start=1):
            if normalize:
                branch.append((y, "层归一化", GRAY))
            output_y = y - 1.08
            activation_y = y - 0.54 if normalize else (branch[-1][0] + output_y) / 2
            branch.extend(((activation_y, activation, GRAY), (output_y, f"周期卷积 {index} · 3 × 3", BLUE)))
            grid(ax, x - 1.68, output_y, 0.30, 0.30, 3, 3, sheets=3, stride=0.045)
            arrow(ax, (x - 1.21, output_y), (x - 1.40, output_y))
        for y, layer_text, colors in branch:
            box(ax, x, y, 2.35, 0.36, layer_text, colors)
        for (upper, _, _), (lower, _, _) in zip(branch, branch[1:]):
            arrow(ax, (x, upper - 0.21), (x, lower + 0.21))

        merge(ax, x, 2.48)
        arrow(ax, (x, 2.84), (x, 2.68))
        shortcut = x + 1.92
        arrow(ax, (x + 1.175, 6.40), (shortcut, 6.40), (shortcut, 2.48), (x + 0.17, 2.48))
        ax.text(shortcut + 0.12, 4.44, "捷径", va="center", fontsize=10, color=LINE)

        box(ax, x, 1.96, 2.75, 0.36, "块输出 · 16 通道 × 10 行 × 10 列", fontsize=10)
        arrow(ax, (x, 2.28), (x, 2.17))
        arrow(ax, (x, 1.78), (x, 1.62))
        ax.text(x, 1.37, r"$\vdots$", ha="center", va="center", fontsize=15)
        ax.text(x + 0.23, 1.37, "其余残差块", va="center", fontsize=10, color=LINE)
        arrow(ax, (x, 1.16), (x, 0.97))
        box(ax, x, 0.79, 2.75, 0.36, "逐元素激活")
        arrow(ax, (x, 0.58), (x, 0.46))
        box(ax, x, 0.25, 2.75, 0.36, output, GREEN)
    label(ax, 2.22, 6.80, "仓库用 GELU，论文用 ReLU", size=10, color=LINE)
    ax.plot([5, 5], [0.14, 7.22], color="#dce5ed", linewidth=0.9)
    save(figure, "resnet-blocks.svg", "ResNet1 和 ResNet2 的残差块与读出")


def convolution_tensors():
    figure, ax = canvas(10, 7.10)
    band(ax, 0.22, 3.02, 9.56, 3.83, "#eff7fc")
    label(ax, 0.46, 6.57, "中间的一层周期卷积", align="left", size=13, weight="bold")
    label(ax, 9.51, 6.57, "同一组卷积核在所有格点共用", align="right", size=10)

    y = 4.96
    grid(ax, 1.46, y, 1.36, 1.36, 10, 10, sheets=3, shade_window=(3, 3, 3))
    label(ax, 1.46, 3.92, "输入特征图")
    label(ax, 1.46, 3.57, "16 通道 × 10 行 × 10 列", size=10)

    window_x = 4.07
    grid(ax, window_x, y, 0.86, 0.86, 3, 3, sheets=4, stride=0.08)
    gap_arrow(ax, 2.32, window_x - 0.43, y)
    label(ax, (2.32 + window_x - 0.43) / 2, y + 0.28, "取邻域", size=9)
    label(ax, window_x, 3.92, "一个格点的输入窗口")

    grid(ax, 5.85, y, 0.86, 0.86, 3, 3, colors=WEIGHT, sheets=4, stride=0.08)
    label(ax, (window_x + 0.43 + 3 * 0.08 + 5.42) / 2, y, "×", size=15)
    label(ax, 5.85, 3.92, "一个输出通道的卷积核")
    label(ax, (window_x + 5.85) / 2, 3.57, "窗口与卷积核均为 16 输入通道 × 3 行 × 3 列", size=10)

    grid(ax, 8.52, y, 1.36, 1.36, 10, 10, sheets=3, shade_window=(4, 4, 1))
    gap_arrow(ax, 6.52, 7.84, y)
    label(ax, 7.18, y + 0.28, "逐项乘加", size=9)
    label(ax, 7.18, y - 0.28, "得一个输出值", size=9)
    label(ax, 8.52, 3.92, "输出特征图")
    label(ax, 8.52, 3.57, "16 通道 × 10 行 × 10 列", size=10)

    for x, axis in ((1.46, "输入通道"), (window_x, "输入通道"), (5.85, "输入通道"), (8.52, "输出通道")):
        label(ax, x + 0.10, 6.12, f"叠放 · 16 个{axis}", size=10, color=DEPTH_AXIS)

    band(ax, 0.22, 0.23, 9.56, 2.54, "#fcf3e7")
    label(ax, 0.46, 2.49, "整层卷积权重", align="left", size=13, weight="bold")
    ax.plot([5, 5], [0.56, 2.18], color="#e8d7be", linewidth=0.9)
    for offset, name, sheets, description in (
        (0, "中间层", 3, "16 输出通道 × 16 输入通道 × 3 行 × 3 列"),
        (5, "第一层", 1, "16 输出通道 × 1 自旋通道 × 3 行 × 3 列"),
    ):
        label(ax, offset + 2.52, 2.10, name, weight="bold")
        for x, channel in ((1.03, 1), (2.31, 2), (4.04, 16)):
            grid(ax, offset + x, 1.40, 0.51, 0.51, 3, 3, colors=WEIGHT, sheets=sheets, stride=0.07)
            label(ax, offset + x, 0.94, f"输出 {channel}", size=9)
        label(ax, offset + 3.23, 1.40, "…", size=13)
        label(ax, offset + 2.52, 0.52, description, size=10)
    label(ax, 0.98, 1.99, "叠放 · 输入通道", size=9, color=DEPTH_AXIS)
    save(figure, "convolution-tensors.svg", "周期卷积的特征图、窗口和权重张量")


def token_embedding():
    figure, ax = canvas(10, 4.48)
    band(ax, 0.21, 0.23, 9.58, 4.02, "#eef7fc")
    label(ax, 0.47, 3.99, "逐格点线性嵌入", align="left", size=13, weight="bold")
    label(ax, 9.47, 3.99, "数值为示意", align="right", size=9, color=LINE)

    y = 2.33
    label(ax, 1.33, 3.54, "输入构型", weight="bold")
    label(ax, 1.33, 3.25, "列 · 1 个自旋值", size=10)
    grid(ax, 1.33, y, 0.45, 1.44, 4, 1, shade_row=0)
    for row, spin in enumerate(("+1", "−1", "+1", "⋮")):
        label(ax, 1.33, y + 0.54 - 0.36 * row, spin, size=10)
    label(ax, 1.33, 1.24, "行 · 100 个格点", size=10)

    label(ax, 4.52, 3.54, "32 个通道各有一对参数", weight="bold")
    grid(ax, 4.52, y, 2.32, 0.76, 2, 4, colors=WEIGHT)
    columns = ("第 1 通道", "第 2 通道", "…", "第 32 通道")
    for index, title in enumerate(columns):
        label(ax, 3.65 + 0.58 * index, 2.98, title, size=9)
    for row, (name, entries) in enumerate((
        ("权重", ("0.6", "−0.3", "…", "0.2")),
        ("偏置", ("0.1", "0.2", "…", "0.0")),
    )):
        row_y = y + 0.19 - 0.38 * row
        label(ax, 3.17, row_y, name, size=10, align="right")
        for index, entry in enumerate(entries):
            label(ax, 3.65 + 0.58 * index, row_y, entry, size=10, weight="bold" if index == 0 else "normal")
    gap_arrow(ax, 1.555, 3.36, y)
    gap_arrow(ax, 5.68, 6.96, y)

    label(ax, 8.20, 3.54, "嵌入后的 token", weight="bold")
    label(ax, 8.20, 3.25, "列 · 32 个特征通道", size=10)
    grid(ax, 8.20, y, 2.48, 1.44, 4, 4, shade_row=0)
    for row, entries in enumerate((
        ("0.7", "−0.1", "…", "0.2"),
        ("−0.5", "0.5", "…", "−0.2"),
        ("0.7", "−0.1", "…", "0.2"),
        ("⋮", "⋮", "⋱", "⋮"),
    )):
        for column, entry in enumerate(entries):
            label(ax, 7.27 + 0.62 * column, y + 0.54 - 0.36 * row, entry, size=10,
                  weight="bold" if (row, column) == (0, 0) else "normal")
    label(ax, 8.20, 1.24, "行 · 100 个格点，每行一个 token", size=10)

    label(ax, 5, 0.66, "每个格点共用这 32 对参数。每个通道用自己的权重和偏置。\n例如第 1 通道用 +1 乘 0.6 再加 0.1，得到 0.7。", size=11)
    save(figure, "token-embedding.svg", "从自旋构型到 token 矩阵")


def attention_matrices():
    figure_width = 10.4
    figure, ax = canvas(figure_width, 8.02)
    band(ax, 0.22, 3.57, 9.96, 4.23, "#f4effa")
    band(ax, 0.22, 0.24, 9.96, 3.23, "#f4effa")
    label(ax, 0.47, 7.53, "同一个注意力子层 · 三个线性投影", align="left", size=13, weight="bold")
    label(ax, 0.47, 3.19, "其中一个头 · 给每个查询格点汇总特征", align="left", size=13, weight="bold")

    grid(ax, 1.54, 5.40, 1.43, 0.91, 5, 6, shade_row=0)
    label(ax, 1.54, 6.16, "归一化后的 token")
    label(ax, 1.54, 4.47, "行 · 100 个格点\n列 · 32 个通道", size=10)
    fork_x, weight_size = 2.79, 0.60
    head_x, head_width = 7.38, 0.43
    head_left = head_x - head_width / 2
    weight_x = (fork_x + head_left) / 2
    label(ax, weight_x, 7.03, "投影权重 · 32 × 32\n行 · 输出，列 · 输入", size=10)
    label(ax, 8.20, 7.03, "投影结果 · 每头 100 × 8\n行 · 格点，列 · 特征分量", size=10)
    ax.hlines(5.40, 1.54 + 1.43 / 2 + 0.12, fork_x, color=LINE, linewidth=1.1)
    ax.vlines(fork_x, 4.44, 6.36, color=LINE, linewidth=1.1)

    for y, name, symbol in ((6.36, "查询", "Q"), (5.40, "键", "K"), (4.44, "值", "V")):
        grid(ax, weight_x, y, weight_size, weight_size, 4, 4, colors=WEIGHT)
        label(ax, weight_x, y - 0.44, rf"$W_{symbol}$", size=10)
        grid(ax, head_x, y - 0.09, head_width, 0.56, 5, 3, sheets=4, stride=0.06, shade_row=0 if symbol == "Q" else None)
        label(ax, 8.02, y + 0.11, f"{name} ${symbol}$", align="left")
        label(ax, 8.02, y - 0.11, "叠放 · 4 个头", align="left", size=9, color=DEPTH_AXIS)
        gap_arrow(ax, weight_x + weight_size / 2, head_left, y)
        arrow(ax, (fork_x, y), (weight_x - weight_size / 2 - 0.12, y))
    label(ax, weight_x, 3.75, "各格点共用投影，每个头都读取全部 32 通道", size=10)

    matrices = (
        (0.54, 0.90, 5, 3, r"查询 $Q$", "行 · 100 查询格点\n列 · 8 个分量", 0),
        (0.90, 0.54, 3, 5, r"键 $K$ 转置", "行 · 8 个分量\n列 · 100 来源格点", None),
        (0.90, 0.90, 5, 5, "注意力权重", "行 · 100 查询格点\n列 · 100 来源格点", 0),
        (0.54, 0.90, 5, 3, r"值 $V$", "行 · 100 来源格点\n列 · 8 个分量", None),
        (0.54, 0.90, 5, 3, "单头输出", "行 · 100 查询格点\n列 · 8 个分量", 0),
    )
    multiplication_gap, arrow_gap = 0.62, 1.44
    row_width = sum(matrix[0] for matrix in matrices) + 2 * (multiplication_gap + arrow_gap)
    left, y = (figure_width - row_width) / 2, 1.91
    for index, (width, height, rows, columns, title, axes_labels, highlighted) in enumerate(matrices):
        x = left + width / 2
        grid(ax, x, y, width, height, rows, columns, colors=PURPLE, shade_row=highlighted)
        label(ax, x, 2.62, title)
        label(ax, x, 1.15, axes_labels, size=10)
        right = left + width
        if index in (0, 2):
            label(ax, right + multiplication_gap / 2, y, "×", size=13)
            left = right + multiplication_gap
        elif index in (1, 3):
            gap_arrow(ax, right, right + arrow_gap, y)
            caption = ("缩放点积，加位置偏置，再逐行 softmax" if index == 1 else "按权重汇总来源格点的值向量")
            label(ax, right + arrow_gap / 2, 0.55, caption, size=10)
            left = right + arrow_gap
    save(figure, "attention-matrices.svg", "注意力的查询、键、值和权重矩阵")


def transformer_block():
    width = 10
    figure, ax = canvas(width, 10.12)
    x = width / 2
    levels = [8.90 - index * 0.73 for index in range(12)]
    (input_y, attention_norm, heads, concatenate, project, attention_sum,
     mlp_norm, expand, gelu, contract, feedforward_sum, output_y) = levels

    band(ax, 0.22, project - 0.33, 9.56, attention_norm - project + 0.78, "#f4effa")
    band(ax, 0.22, contract - 0.33, 9.56, mlp_norm - contract + 0.78, "#eef7fc")
    label(ax, 0.46, 9.81, "Transformer 4 × 32 的单个块", align="left", size=13, weight="bold")
    label(ax, 0.54, attention_norm + 0.28, "自注意力子层", align="left", size=11, weight="bold")
    label(ax, 0.54, mlp_norm + 0.28, "逐点前馈子层", align="left", size=11, weight="bold")

    grid_height, stack_stride = 0.40, 0.040
    step_label_x = 1.08
    label(ax, step_label_x, 9.41, "处理步骤", align="left", size=10, color=LINE)
    label(ax, x, 9.41, "本步输出", size=10, color=LINE)
    label(ax, 6.12, 9.41, "行 · 格点，列 · 特征", align="left", size=10, color=LINE)
    label(ax, 8.59, 9.41, "线性层权重\n行 · 输出，列 · 输入", size=10, color=LINE)

    rows = (
        (input_y, "块输入", "100 格点 × 32 通道", BLUE, 6, 1),
        (attention_norm, "逐 token 层归一化", "100 格点 × 32 通道", BLUE, 6, 1),
        (heads, "各头对值向量加权求和", "每头 100 格点 × 8 维", PURPLE, 4, 4),
        (concatenate, "沿通道拼接各头输出", "100 格点 × 32 通道", PURPLE, 6, 1),
        (project, "对拼接结果做线性投影", "100 格点 × 32 通道", PURPLE, 6, 1),
        (mlp_norm, "逐 token 层归一化", "100 格点 × 32 通道", BLUE, 6, 1),
        (expand, "线性层扩宽到 64 维", "100 格点 × 64 隐藏特征", BLUE, 8, 1),
        (gelu, "逐元素应用 GELU", "100 格点 × 64 隐藏特征", BLUE, 8, 1),
        (contract, "线性层缩回 32 维", "100 格点 × 32 通道", BLUE, 6, 1),
        (output_y, "块输出", "100 格点 × 32 通道", GREEN, 6, 1),
    )
    for y, step, shape, colors, columns, sheets in rows:
        stack_offset = (sheets - 1) * stack_stride
        label(ax, step_label_x, y, step, align="left")
        grid(ax, x - stack_offset / 2, y - stack_offset / 2, columns * 0.24, grid_height - stack_offset,
             3, columns, colors=colors, sheets=sheets, stride=stack_stride, shade_row=0)
        label(ax, 6.12, y - 0.12 if sheets > 1 else y, shape, align="left", size=10)
        if sheets > 1:
            label(ax, 6.12, y + 0.12, "叠放 · 4 个注意力头", align="left", size=10, color=DEPTH_AXIS)

    weight_cell = 0.09
    for y, outputs, inputs in ((project, 32, 32), (expand, 64, 32), (contract, 32, 64)):
        drawn_rows, drawn_columns = 3 * (outputs // 32), 3 * (inputs // 32)
        grid(ax, 8.57, y, drawn_columns * weight_cell, drawn_rows * weight_cell,
             drawn_rows, drawn_columns, colors=WEIGHT)
        label(ax, 9.02, y, f"{outputs} × {inputs}", align="left", size=10)

    for y, step in ((attention_sum, "加上块输入"), (feedforward_sum, "加上前馈子层的输入")):
        merge(ax, x, y)
        label(ax, step_label_x, y, step, align="left")
    for upper, lower in zip(levels, levels[1:]):
        arrow(ax, (x, upper - 0.245), (x, lower + 0.245))

    rail = 9.70
    input_shortcut = input_y - 0.31
    arrow(ax, (x + 0.72, input_y), (5.91, input_y), (5.91, input_shortcut), (rail, input_shortcut),
          (rail, attention_sum), (x + 0.17, attention_sum))
    mlp_shortcut = attention_sum - 0.245
    ax.plot([x, x], [attention_sum - 0.17, mlp_shortcut], color=LINE, linewidth=1.15)
    arrow(ax, (x, mlp_shortcut), (rail, mlp_shortcut), (rail, feedforward_sum), (x + 0.17, feedforward_sum))
    ax.plot(x, mlp_shortcut, "o", color=LINE, markersize=2.5)
    for y in ((heads + concatenate) / 2, (gelu + contract) / 2):
        label(ax, rail - 0.12, y, "捷径", align="right", size=9, color=LINE)
    save(figure, "transformer-block.svg", "Transformer 块中的数据和参数矩阵")


def model_comparison():
    figure, ax = canvas(10, 7.42)
    levels = [6.55 - 0.74 * index for index in range(9)]
    band(ax, 3.50, levels[5] - 0.36, 3.00, levels[3] - levels[5] + 0.72, "#f4effa")
    models = (
        (1.75, "ResNet 16 × 16", (
            (1, "重排为 1 × 10 × 10", GRAY),
            (2, "第 1 个卷积残差块\n16 × 10 × 10", BLUE),
            (4, "$\\vdots$\n第 2–7 个卷积残差块", None),
            (6, "第 8 个卷积残差块\n16 × 10 × 10", BLUE),
        )),
        (5.00, "卷积 Transformer 16 × 16", (
            (1, "重排为 1 × 10 × 10", GRAY),
            (2, "前 4 个卷积残差块\n16 × 10 × 10", BLUE),
            (3, "展平空间轴并转置\n100 × 16", GRAY),
            (4, "1 个 Transformer 块\n100 × 16", PURPLE),
            (5, "恢复晶格形状\n16 × 10 × 10", GRAY),
            (6, "后 4 个卷积残差块\n16 × 10 × 10", BLUE),
        )),
        (8.25, "Transformer 4 × 32", (
            (1, "展平为 100 × 1", GRAY),
            (2, "逐格点线性嵌入 1 → 32\n100 × 32", GRAY),
            *((block + 2, f"第 {block} 个 Transformer 块\n100 × 32", PURPLE) for block in range(1, 5)),
        )),
    )
    for x, title, layers in models:
        ax.text(x, 7.05, title, ha="center", va="center", fontsize=13, weight="bold")
        nodes = [(0, "一张 10 × 10 自旋构型\n100 个 +1 或 −1", GRAY), *layers,
                 (7, "缩放 → 逐元素激活", GRAY), (8, "对格点和通道取平均\n输出这张构型的振幅", GREEN)]
        for row, label, colors in nodes:
            y = levels[row]
            if colors is None:
                ax.text(x, y, label, ha="center", va="center", fontsize=11, linespacing=1.2)
            else:
                box(ax, x, y, 2.85, 0.55, label, colors, fontsize=11)
        for (upper, _, _), (lower, _, _) in zip(nodes, nodes[1:]):
            arrow(ax, (x, levels[upper] - 0.305), (x, levels[lower] + 0.305))
    save(figure, "wavefunction-models.svg", "ResNet、卷积 Transformer 和 Transformer")


def lattice_neighborhood():
    size = 10
    center, nearest, diagonal = "#174976", "#60a5dd", "#73c9b3"
    attention_query, all_sites = "#62439c", "#d4c7f2"
    width, height, panel_size = 7.34, 4.10, 2.98
    figure = plt.figure(figsize=(width, height))
    axes = [figure.add_axes((left / width, 0.74 / height, panel_size / width, panel_size / height))
            for left in (0.53, 3.98)]

    for ax, title in zip(axes, ("单层 3 × 3 周期卷积", "单层全局自注意力"), strict=True):
        ax.set_title(title, loc="left", fontsize=14, weight="bold", pad=8)
        ax.set(xlim=(-0.5, 9.5), ylim=(9.5, -0.5), aspect="equal")
        ax.set_xlabel("列", labelpad=1)
        ax.set_ylabel("行", rotation=0, labelpad=9)
        ax.set_xticks(range(size))
        ax.set_yticks(range(size))
        ax.tick_params(length=0, labelsize=9, colors=LINE)
        for spine in ax.spines.values():
            spine.set_visible(False)

    convolution, attention = axes
    centers = ((0, 0), (5, 5))
    neighborhood_colors = {0: center, 1: nearest, 2: diagonal}
    for row in range(size):
        for col in range(size):
            distance = min(
                min(abs(row - r), size - abs(row - r)) ** 2 + min(abs(col - c), size - abs(col - c)) ** 2
                for r, c in centers
            )
            color = neighborhood_colors.get(distance, GRAY[0])
            bounds = (col - 0.44, row - 0.44), 0.88, 0.88
            convolution.add_patch(Rectangle(*bounds, facecolor=color, edgecolor="none"))
            attention.add_patch(Rectangle(*bounds, facecolor=attention_query if row == col == 0 else all_sites,
                                          edgecolor="none"))

    for row, col in centers:
        convolution.plot(col, row, "o", markersize=3.5, color="white")
    attention.plot(0, 0, "o", markersize=3.5, color="white")
    legends = (((center, "中心格点"), (nearest, "第一近邻"), (diagonal, "第二近邻")),
               ((attention_query, "查询格点"), (all_sites, "其余可读取的格点")))
    for ax, entries in zip(axes, legends, strict=True):
        handles = [Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="none", label=text)
                   for color, text in entries]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=len(handles),
                  frameon=False, fontsize=9, columnspacing=0.95, handlelength=0.85, handletextpad=0.4,
                  borderaxespad=0)
    save(figure, "lattice-neighborhood.svg", "单层周期卷积和全局自注意力的读取范围")


def main():
    plt.switch_backend("Agg")
    families = {font.name for font in font_manager.fontManager.ttflist}
    candidates = ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Zen Hei",
                  "Droid Sans Fallback", "FandolHei", "SimHei")
    chinese_font = next((font for font in candidates if font in families), None)
    if chinese_font is None:
        raise RuntimeError("Install a Simplified Chinese font, such as Noto Sans CJK SC, before drawing the diagrams.")
    plt.rcParams.update({
        "font.family": [chinese_font, "DejaVu Sans"],
        "text.color": INK,
        "svg.fonttype": "path",
        "svg.hashsalt": "minsr-architecture-diagrams",
    })
    ASSETS.mkdir(exist_ok=True)
    resnet_blocks()
    convolution_tensors()
    lattice_neighborhood()
    token_embedding()
    attention_matrices()
    transformer_block()
    model_comparison()


if __name__ == "__main__":
    main()
