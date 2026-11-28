"""Fused FP64 centering for wide, real MinSR Jacobian blocks."""

import torch
import triton
import triton.language as tl


@triton.jit
def _center(JAC, WEIGHT, SCALE, OUT, MEAN, N: tl.constexpr, P: tl.constexpr,
            ROWS: tl.constexpr, COLS: tl.constexpr, WITH_MEAN: tl.constexpr):
    row = tl.arange(0, ROWS)
    col = tl.program_id(0) * COLS + tl.arange(0, COLS)
    offset = row[:, None] * P + col[None, :]
    valid = (row[:, None] < N) & (col[None, :] < P)
    jac = tl.load(JAC + offset, valid, 0).to(tl.float64)
    if WITH_MEAN:
        weight = tl.load(WEIGHT + row, row < N, 0)
        weighted_mean = tl.sum(jac * weight[:, None], 0) / N
        tl.store(MEAN + col, weighted_mean, col < P)
    # MinSR centers on the unweighted mean. The weighted mean above is
    # used separately when building the wave-function scale update.
    mean = tl.sum(jac, 0) / N
    scale = tl.load(SCALE + row, row < N, 0)
    tl.store(OUT + offset, (jac - mean[None, :]) * scale[:, None], valid)


def center_jacobian(jac, weight, with_mean):
    n, p = jac.shape
    cols = 8
    with torch.cuda.device(jac.device):
        centered = torch.empty_like(jac, dtype=torch.float64)
        mean = torch.empty(p, device=jac.device, dtype=torch.float64) if with_mean else None
        _center[(triton.cdiv(p, cols),)](
            jac, weight, (weight / n).sqrt(), centered, mean, n, p, triton.next_power_of_2(n), cols, with_mean,
            num_warps=4, enable_fp_fusion=False,
        )
    return (centered, mean) if with_mean else centered
