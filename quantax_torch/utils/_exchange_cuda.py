"""Gather spin configurations and apply a bond exchange in one CUDA launch."""

import torch
import triton
import triton.language as tl
from triton.errors import TritonError


@triton.jit
def _gather_exchanged(SPINS, ROWS, BONDS, TERMS, OUT, length, row_stride, site_stride, index_stride,
                      term_stride, SITES: tl.constexpr, FLIP: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    sites = tl.arange(0, BLOCK)
    valid = rows < length
    source = tl.load(ROWS + rows * index_stride, valid, 0)
    bond = tl.load(TERMS + rows * term_stride, valid, 0) if FLIP else source
    first = tl.load(BONDS + 2 * bond, valid, 0)
    second = tl.load(BONDS + 2 * bond + 1, valid, 0)
    at_first = sites[None, :] == first[:, None]
    at_second = sites[None, :] == second[:, None]
    mask = valid[:, None] & (sites[None, :] < SITES)
    if FLIP:
        values = tl.load(SPINS + source[:, None] * row_stride + sites[None, :] * site_stride, mask, 0)
        values = tl.where(at_first | at_second, -values, values)
    else:
        exchanged = tl.where(at_first, second[:, None], tl.where(at_second, first[:, None], sites[None, :]))
        values = tl.load(SPINS + source[:, None] * row_stride + exchanged * site_stride, mask, 0)
    tl.store(OUT + rows[:, None] * SITES + sites[None, :], values, mask)


def gather_exchanged_spins(spins, rows, bonds, terms=None):
    """Swap a pair per selected row, or flip the Hamiltonian bond. Return None on compilation failure."""
    count, sites = len(rows), spins.shape[1]
    out = spins.new_empty((count, sites))
    if not count:
        return out
    try:
        with torch.cuda.device(spins.device):
            _gather_exchanged[(triton.cdiv(count, 16),)](
                spins, rows, bonds, terms, out, count, *spins.stride(), rows.stride(0),
                0 if terms is None else terms.stride(0), sites, terms is not None, triton.next_power_of_2(sites),
            )
    except TritonError:
        return None
    return out
