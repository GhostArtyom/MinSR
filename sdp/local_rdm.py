"""Local density operators in the computational basis, split by Z parity."""

from itertools import product

import numpy as np

from .pauli import parity


def add_rdm(model, sites):
    k = len(sites)
    if k > 9:
        raise ValueError("Explicit local density matrices support at most 9 sites")
    dim = 1 << k
    # Row bit zero is fixed by the other bits and global parity. Every
    # surviving Pauli permutation preserves that parity.
    states = np.arange(dim, dtype=np.int32)
    signs = np.array([(-1)**i.bit_count() for i in range(dim)], dtype=np.int8)
    src = np.stack([states[signs == s] for s in (1, -1)])
    flips, phases, columns = [], [], []
    for axes in product((-1, 0, 1, 2), repeat=k):
        word = tuple((i, a) for i, a in zip(sites, axes) if a >= 0)
        if parity(word):
            continue
        flips.append(sum(1 << j for j, a in enumerate(axes) if a in (0, 1)))
        phases.append(sum(1 << j for j, a in enumerate(axes) if a in (1, 2)))
        columns.append(model.column(word))
    flips = np.asarray(flips, dtype=np.int32)[:, None]
    phases = np.asarray(phases, dtype=np.int32)[:, None]
    prefactor = np.array([(-1)**(int(i).bit_count() // 2)
                          for i in (flips & phases)[:, 0]], dtype=np.int8)[:, None]
    n = dim // 2
    for sector in src:
        positions = ((flips ^ sector) >> 1) * n + (sector >> 1)
        values = prefactor * signs[phases & sector]
        model.add_block(n, positions.ravel(), np.repeat(np.asarray(columns, dtype=np.int32), n),
                        values.ravel(), dim)
