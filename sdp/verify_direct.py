"""Verify a direct joint SOS independently of Young matrices and MOSEK.

Rebuild its local polynomial on bit strings. Average over mirrors and spin
rotations exactly, then certify positivity on the central magnetization slice.
"""

import argparse
import json
import resource
import time
import tomllib
from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import factorial
from pathlib import Path

import numpy as np

from .overlap import integer_product
from .pauli import parity, representative
from .spin_blocks import casimir, extract, states, twirl
from .verify_witness import expansion


def place(word, L, shape):
    h, w = shape
    # Find the first embedding in lexicographic order, directly in coordinates.
    def images():
        for sx, sy, turn in product((1, -1), (1, -1), (0, 1)):
            coords = [divmod(i, L)[::1-2*turn] for i, _ in word]
            for dx, dy in product(range(L), repeat=2):
                xy = [((sx*x+dx) % L, (sy*y+dy) % L) for x, y in coords]
                if all(x < h and y < w for x, y in xy):
                    yield tuple(x*w+y for x, y in xy)
    return min(images())


def orbit(term, L, shape):
    """Canonical lattice image of a matching, with unordered endpoints."""
    sites = [i for edge in term for i in edge]
    if not sites or len(set(sites)) != len(sites) or any(
            type(i) is not int or not 0 <= i < shape[0]*shape[1] for i in sites):
        raise ValueError('Invalid product of bonds')
    coords = {i: divmod(i, shape[1]) for i in sites}
    images = []
    for p, sx, sy, turn in product(sites, (1, -1), (1, -1), (0, 1)):
        labels = {i: ((z[turn]-coords[p][turn])*sx % L)*L + (z[1-turn]-coords[p][1-turn])*sy % L
                  for i, z in coords.items()}
        images.append(sorted(tuple(sorted((labels[i], labels[j]))) for i, j in term))
    return min(images)


def local_matrix(local, L, residual, denominator):
    shape = tuple(local['shape'])
    if shape not in ((3, 3), (3, 4)) or (L < 6 and (L, shape) != (4, (3, 4))):
        raise ValueError('Invalid region')
    h, w = shape
    k = h*w
    unit = 1 << 60
    coeff = [round(float(x)*unit) for x in local['x']]
    words = local['words']
    if words[0] or len(coeff) != len(words)+len(local['differences']):
        raise ValueError('Invalid local coefficients')
    parts = {}
    for raw, value in zip(words[1:], coeff[1:len(words)], strict=True):
        word = tuple((i, a) for i, a in raw)
        n = len(word)
        if n not in (2, 4, 6, 8) or parity(word) or len({i for i, _ in word}) != n or any(
                type(i) is not int or type(a) is not int or i not in range(L*L) or a not in range(3)
                for i, a in word):
            raise ValueError('Invalid Pauli word')
        residual[representative(L, word, True)] -= value*denominator
        sites = place(word, L, shape)
        support = tuple(sorted(sites))
        if support not in parts:
            parts[support] = np.zeros((1 << n,)*2, dtype=object)
        axes = [word[sites.index(i)][1] for i in support]
        flip = sum(1 << j for j, a in enumerate(axes) if a != 2)
        phase = sum(1 << j for j, a in enumerate(axes) if a != 0)
        for src in range(1 << n):
            parts[support][src ^ flip, src] += value*(-1)**((src & phase).bit_count()+axes.count(1)//2)

    basis = states(k, k//2)
    rows = np.arange(len(basis))
    norm = 2*factorial(9)
    matrix = np.zeros((len(basis),)*2, dtype=object)
    matrix[rows, rows] = coeff[0]*norm
    for support, term in parts.items():
        num, den = twirl(term, len(support))
        if norm % den or casimir(num, len(support)).any():
            raise ValueError('Invalid Haar projection')
        num *= norm//den
        outside = extract(basis, sorted(set(range(k))-set(support)))
        inside = extract(basis, support)
        for key in np.unique(outside):
            ix = np.flatnonzero(outside == key)
            matrix[np.ix_(ix, ix)] += num[np.ix_(inside[ix], inside[ix])]

    for (p, q), c in zip(local['differences'], coeff[len(words):], strict=True):
        if orbit(p, L, shape) != orbit(q, L, shape):
            raise ValueError('Inequivalent bond products')
        for sign, pairs in ((1, p), (-1, q)):
            # Expand each Pauli dot product as 2*SWAP-I.
            for bits in product((0, 1), repeat=len(pairs)):
                target = basis.copy()
                for flag, (a, b) in zip(bits, pairs):
                    if flag:
                        target ^= (((target >> a) ^ (target >> b)) & 1)*((1 << a)+(1 << b))
                weight = 2**sum(bits)*(-1)**bits.count(0)
                matrix[rows, np.searchsorted(basis, target)] += weight*sign*c*norm

    total = np.zeros_like(matrix)
    for a, b in product((1, -1), repeat=2):
        order = np.arange(k).reshape(shape)[::a, ::b].ravel()
        ix = np.searchsorted(basis, extract(basis, order))
        total += matrix[np.ix_(ix, ix)]
    if w == L:
        # Independently average the computational-basis operator over C_L.
        reflected = total
        total = np.zeros_like(matrix)
        for d in range(w):
            order = np.roll(np.arange(k).reshape(shape), d, axis=1).ravel()
            ix = np.searchsorted(basis, extract(basis, order))
            total += reflected[np.ix_(ix, ix)]
        norm *= w
    return total, 4*unit*norm, Fraction(coeff[0], unit)


def psd_penalty(matrix, denominator, factors=None):
    """Subtract max absolute row sum after an exact integer Gram product."""
    a = np.asarray(matrix, float)/float(denominator)
    if not np.array_equal(matrix, matrix.T):
        raise ValueError('Nonsymmetric local term')
    d, v = np.linalg.eigh(a)
    if factors is not None and factors.exists():
        with np.load(factors, allow_pickle=False) as f:
            limbs = [f[name] for name in ('hi', 'lo')]
        if any(x.dtype != np.int64 or x.shape != a.shape or x.min() < -2**24 or x.max() > 2**24
               for x in limbs):
            raise ValueError('Invalid integer Gram factors')
        hi, lo = (x.astype(float) for x in limbs)
    else:
        factor = v*np.sqrt(np.maximum(d, 0))
        hi = np.rint(factor * 2**19)
        lo = np.rint((factor * 2**19-hi) * 2**21)
        if not all(np.max(abs(x)) <= 2**24 for x in (hi, lo)):
            raise ValueError('Invalid factors')
        if factors is not None:
            with factors.open('xb') as f:
                np.savez(f, hi=hi.astype(np.int64), lo=lo.astype(np.int64))
    gram = integer_product(hi, hi).astype(object) << 42
    cross = integer_product(hi, lo).astype(object)
    gram += (cross+cross.T) << 21
    gram += integer_product(lo, lo).astype(object)
    residual = matrix*(1 << 80) - gram*denominator
    return Fraction(int(max(np.sum(abs(residual), axis=1))), denominator << 80), float(d[0])


def verify(out, cross_check=False):
    start = time.monotonic()
    data = tomllib.loads((out/'witness.toml').read_text())
    local = json.loads((out/'local.json').read_text())
    constant, raw, denominator = expansion(data)
    unit = 1 << 60
    residual = defaultdict(int, {w: unit*v for w, v in raw.items()})
    if (out/'stability.json').exists():
        from .stability import subtract

        subtract(data['L'], json.loads((out/'stability.json').read_text()), residual, denominator*unit)
    if local['shape'] == []:
        if any(local[key] for key in ('words', 'differences', 'x')):
            raise ValueError('Unexpected local coefficients for Fourier-only control')
        cost = penalty = Fraction(0)
        minimum = None
    else:
        matrix, den, cost = local_matrix(local, data['L'], residual, denominator)
        penalty, minimum = psd_penalty(matrix, den, out/'local-factor.npz')
    checks = {}
    if cross_check and local['shape']:
        # Diagnostic only. The integer bound never trusts this decomposition.
        from .direct import bond_blocks, columns, sectors

        shape = tuple(local['shape'])
        links, diffs, terms, t = columns(local['words'], data['L'], shape)
        if len(links) != len(local['words']) or json.loads(json.dumps(diffs)) != local['differences']:
            raise ValueError('Mismatch in reconstructed local columns')
        spectra = []
        for _, swaps, bases in sectors(shape):
            for u, block in zip(bases, bond_blocks(swaps, bases, terms, t), strict=True):
                n = u.shape[1]
                i, j = np.triu_indices(n)
                a = np.zeros((n, n))
                a[i, j] = (block @ local['x'])/np.where(i == j, 1, np.sqrt(2))
                spectra.extend(np.linalg.eigvalsh(a, UPLO='U'))
        ref = np.linalg.eigvalsh(matrix.astype(float)/float(den))
        error = float(np.max(abs(np.sort(spectra)-ref)))
        if not error < 1e-10:
            raise ValueError(f'Spectrum mismatch {error}')
        checks['spectrum_error'] = error
    norm = sum(map(abs, residual.values()))
    if local.get('pair_reduced'):
        from .pair_reduce import residual_norm

        norm = residual_norm(data['L'], residual)
    mismatch = Fraction(norm, denominator*unit)
    lower = constant-cost-penalty-mismatch
    return {**checks, 'L': data['L'], 'shape': local['shape'], 'lower_exact': str(lower), 'lower_approx': float(lower),
            'min_eigenvalue': minimum, 'local_penalty': float(penalty), 'residual_l1': float(mismatch),
            'seconds': time.monotonic()-start, 'peak_rss_bytes': resource.getrusage(0).ru_maxrss*1024}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--cross-check', action='store_true')
    args = p.parse_args()
    print(json.dumps(verify(args.out, args.cross_check), indent=2, allow_nan=False))
