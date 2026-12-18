"""SU(2) reduction of overlapping 3x3 SOS terms, not a full k-site RDM solve."""

from functools import lru_cache
from itertools import product
from math import comb, factorial

import numpy as np
from scipy import sparse


@lru_cache(None)
def states(k, down):
    return np.array([i for i in range(1 << k) if i.bit_count() == down], dtype=int)


def casimir(matrix, k):
    """Adjoint Casimir on operators commuting with Sz, in integer arithmetic.

    C(X) = [S-,[S+,X]]. Apply each sparse raising/lowering map by bit flips.
    """
    def commutator(x, raising):
        y = np.zeros_like(x)
        for i in range(k):
            bit = 1 << i
            a = np.flatnonzero((np.arange(1 << k) & bit) == 0)
            b = a + bit
            if not raising:
                a, b = b, a
            y[a] += x[b]
            y[:, b] -= x[:, a]
        return y

    return commutator(commutator(matrix, True), False)


def twirl(matrix, k):
    """Exact time-reversal-even SU(2) average; return numerator and divisor."""
    weight = np.array([i.bit_count() for i in range(1 << k)])
    x = np.where(weight[:, None] == weight, matrix, 0).astype(object)
    x = x + x[::-1, ::-1]  # spin flip removes odd tensor ranks in the m=0 slice
    for j in range(2, k+1, 2):
        x = j*(j+1)*x - casimir(x, k)
    return x, 2 * factorial(k if k % 2 else k+1)


def invariant_term(data):
    """Recover the physical 512 F F^T term and average it over D4 and SU(2)."""
    if data.get('region') != '3x3' or len(data['rdm']) != 2:
        raise ValueError('Expected a 3x3 Fourier witness')
    w = np.zeros((512, 512), dtype=object)
    for p, raw in enumerate(data['rdm']):
        if any(type(c) is not int for c in raw):
            raise ValueError('Noninteger factor')
        f = np.asarray(raw, dtype=object).reshape(256, 256, order='F')
        indices = [i for i in range(512) if i.bit_count() % 2 == p]
        w[np.ix_(indices, indices)] = f @ f.T
    total = np.zeros_like(w)
    grid = np.arange(9).reshape(3, 3)
    for rotation, reflect in product(range(4), (False, True)):
        order = np.rot90(grid.T if reflect else grid, rotation).ravel()
        idx = extract(np.arange(512), order)
        total += w[np.ix_(idx, idx)]
    numerator, divisor = twirl(total, 9)
    return numerator, divisor * 8 * data['scale']**2 // 512


def extract(words, order):
    return sum((((words >> int(site)) & 1) << i for i, site in enumerate(order)),
               np.zeros_like(words))


def placements(shape):
    h, w = shape
    grid = np.arange(h*w).reshape(shape)
    return [grid[x:x+3, y:y+3].ravel() for x in range(h-2) for y in range(w-2)]


def central_slice(term, shape):
    """Independent computational-basis construction at minimal |Sz|."""
    k = int(np.prod(shape))
    basis = states(k, k//2)
    out = np.zeros((len(basis), len(basis)), dtype=term.dtype)
    for sites in placements(shape):
        outside = extract(basis, sorted(set(range(k)) - set(sites)))
        inside = extract(basis, sites)
        for key in np.unique(outside):
            ix = np.flatnonzero(outside == key)
            pos = inside[ix]
            out[np.ix_(ix, ix)] += term[np.ix_(pos, pos)]
    return out


@lru_cache(None)
def paths(k):
    """Successive doubled spins of a left-associated spin-1/2 coupling tree."""
    if k == 0:
        return {0: [()]}
    result = {}
    for j, group in paths(k-1).items():
        for t in (j+1, j-1):
            if t >= 0:
                result.setdefault(t, []).extend(p+(t,) for p in group)
    return result


def coupling(k, j, m):
    """Columns |path,j,m> in the fixed-m computational basis (small k only)."""
    if k == 0:
        return np.ones((1, 1))
    basis = states(k, (k-m)//2)
    pieces = []
    for prev, group in paths(k-1).items():
        if abs(prev-j) != 1:
            continue
        u = np.zeros((len(basis), len(group)))
        for spin in (1, -1):
            z = m-spin
            if abs(z) > prev:
                continue
            up = j > prev
            factor = np.sqrt((prev+1+(1 if up else -1)*spin*m)/(2*(prev+1)))
            if not up and spin == 1:
                factor *= -1
            u[(basis >> (k-1)) == (spin == -1)] = factor * coupling(k-1, prev, z)
        pieces.append(u)
    return np.hstack(pieces)


def adjacent(group, i):
    """Young orthogonal representation of swap (i,i+1), zero-based sites."""
    lookup = {p: a for a, p in enumerate(group)}
    rows, cols, values = [], [], []
    for a, p in enumerate(group):
        before = p[i-1] if i else 0
        step = p[i]-before
        diag = 1. if p[i+1] != before else -step/(before+1)
        rows.append(a)
        cols.append(a)
        values.append(diag)
        if abs(diag) < 1:
            other = p[:i]+(before-step,)+p[i+1:]
            rows.append(a)
            cols.append(lookup[other])
            values.append(np.sqrt(1-diag**2))
    return sparse.csr_matrix((values, (rows, cols)), shape=(len(group),)*2)


def shift_block(block, swaps, sites, k):
    # Label a site by its original position; move the nine patch labels into place.
    order = list(range(k))
    for original, target in reversed(list(enumerate(sites))):
        for i in range(order.index(original), target):
            block = swaps[i] @ (swaps[i] @ block).T
            order[i], order[i+1] = order[i+1], order[i]
    return block


def spin_blocks(term, shape):
    """Embed an invariant 3x3 operator in multiplicity spaces, one sector at a time."""
    k = int(np.prod(shape))
    local = {}
    sub = states(9, 4)
    for j in paths(9):
        u = coupling(9, j, 1)
        local[j] = u.T @ term[np.ix_(sub, sub)] @ u
    for j, group in sorted(paths(k).items()):
        down = (k-j)//2
        assert len(group) == comb(k, down) - (comb(k, down-1) if down else 0)
        # Prefix spin and all later spins fix a copy of the same local operator.
        copies = {}
        for i, p in enumerate(group):
            copies.setdefault(p[8:], []).append(i)
        block = np.zeros((len(group),)*2)
        for suffix, ix in copies.items():
            block[np.ix_(ix, ix)] = local[suffix[0]]
        swaps = [adjacent(group, i) for i in range(k-1)]
        patches = placements(shape)
        total = sum(shift_block(block, swaps, sites, k) for sites in patches)
        yield j, (total + total.T) / (2*len(patches))
