"""SU(2) x D4 square multiplicities and streamed invariant bond operators."""

import argparse
import json
import resource
import time
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from scipy import sparse

from .direct import mirrors, pairing_image
from .lattice import bonds, ed_energy
from .spin_blocks import adjacent, paths


def square_group(side):
    grid = np.arange(side**2).reshape(side, side)
    return mirrors((side, side)) + [tuple(grid.T[::x, ::y].ravel().tolist())
                                   for x, y in product((1, -1), repeat=2)]


def character(perm, down):
    # Count binary strings fixed by each permutation, then remove the
    # magnetization space one step higher to isolate this total spin.
    coeff = [1] + [0]*len(perm)
    unseen = set(range(len(perm)))
    while unseen:
        p = min(unseen)
        length = 0
        while p in unseen:
            unseen.remove(p)
            p = perm[p]
            length += 1
        for i in range(down, length-1, -1):
            coeff[i] += coeff[i-length]
    return coeff[down] - (coeff[down-1] if down else 0)


def dimensions(side, spin):
    traces = [character(p, (side**2-spin)//2) for p in square_group(side)]
    result = {}
    for x, y in product((1, -1), repeat=2):
        signs = [1, x, x, 1, y, x*y, x*y, y]
        result[x, y] = sum(c*s for c, s in zip(traces, signs))//8
    result[0, 0] = (traces[0]-traces[3])//4
    return {label: n for label, n in result.items() if n}


def permute(swaps, image, u):
    """Apply a reflection by adjacent transpositions without dense products."""
    order = list(range(len(image)))
    for i, label in enumerate(image):
        for j in range(order.index(label)-1, i-1, -1):
            order[j], order[j+1] = order[j+1], order[j]
            u = swaps[j] @ u
    return u


def split(swaps, image, u):
    v = permute(swaps, image, u)
    eig, q = np.linalg.eigh(u.T @ v)
    if np.max(abs(abs(eig)-1)) > 1e-9:
        raise ValueError('Subspace not preserved by reflection')
    for sign in (1, -1):
        mask = sign*eig > 0
        if mask.any():
            yield sign, u @ q[:, mask]


def square_bases(side, spin, swaps):
    group = square_group(side)
    n = swaps[0].shape[0]
    bases = {}
    for a, u in split(swaps, group[1], np.eye(n)):
        for b, v in split(swaps, group[2], u):
            if a == b:
                for c, w in split(swaps, group[4], v):
                    bases[a, c] = w
            elif a == 1:
                # The other mirror parity is its transpose image, with
                # identical spectrum for any D4-invariant operator.
                bases[0, 0] = v
    if {s: u.shape[1] for s, u in bases.items()} != dimensions(side, spin):
        raise ValueError('Young and character dimensions disagree')
    return bases


def invariant_operator(side, swaps, bases, terms):
    """Project a D4 average of products of Pauli dot pairs, one spin at a time."""
    n = swaps[0].shape[0]
    eye = sparse.eye(n, format='csr')
    group = square_group(side)
    diagonal = group[4]
    reduced = Counter()
    for pairs, c in terms:
        reduced[min(pairing_image(pairs, g) for g in group)] += c

    @lru_cache(maxsize=16)
    def bond(i, j):
        op = swaps[i]
        for r in range(i+1, j):
            op = swaps[r] @ op @ swaps[r]
        return 2*op-eye

    # On a one-dimensional irrep the group average is automatic. For E
    # both partners contribute to the same reduced operator.
    for label, u in bases.items():
        partners = [u] if label != (0, 0) else [u, permute(swaps, diagonal, u)]
        block = np.zeros((u.shape[1],)*2)
        for v in partners:
            applied = np.zeros_like(v)
            for pairs, weight in reduced.items():
                x = v
                for i, j in pairs:
                    x = bond(i, j) @ x
                applied += weight*x
            block += v.T @ applied
        yield label, (block+block.T)/(2*len(partners))


def check():
    start = time.monotonic()
    side = 4
    terms = [(((i, j),), (1 if shell == 0 else .5)/4) for i, j, shell in bonds(side)]
    dims, levels = [], []
    spin_dim = 0
    for spin, group in sorted(paths(side**2).items()):
        swaps = [adjacent(group, i) for i in range(side**2-1)]
        bases = square_bases(side, spin, swaps)
        row = []
        for label, a in invariant_operator(side, swaps, bases, terms):
            vals = np.linalg.eigvalsh(a)
            mult = 2 if label == (0, 0) else 1
            spin_dim += mult*len(vals)*(spin+1)
            row.append(len(vals))
            levels.append(float(vals[0])/side**2)
        dims.extend(row)
        print(f'2S={spin} dims={row} lowest={min(levels)} elapsed={time.monotonic()-start:.1f}', flush=True)
    ref = ed_energy()
    if spin_dim != 2**16 or abs(min(levels)-ref) > 1e-10:
        raise ValueError('Full-space dimension or ED regression failed')
    return {'blocks': len(dims), 'largest': max(dims), 'entries': sum(d*(d+1)//2 for d in dims),
            'dimension': spin_dim, 'lowest': min(levels), 'reference': ref,
            'peak_rss_bytes': resource.getrusage(0).ru_maxrss*1024, 'seconds': time.monotonic()-start}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    with args.output.open('x') as f:
        json.dump(check(), f, indent=2, allow_nan=False)
