"""Ground-state double-commutator cones for all nonidentity plaquette words."""

import argparse
import json
import shutil
import tomllib
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from scipy import sparse

from .basis import region
from .ground_constraints import commutator
from .joint import read_matrix, write_matrix
from .pauli import multiply, parity, representative


def plaquette_rows(L):
    # Independent pi rotations separate axis parities. Cyclic relabeling
    # gives the three copies with exactly one or two odd axes.
    sites = region(L, '2x2')
    groups = {p: [] for p in (0, 1, 3, 7)}
    for axes in product(range(4), repeat=4):
        w = tuple((i, a) for i, a in zip(sites, axes) if a != 3)
        if w and parity(w) in groups:
            groups[parity(w)].append(w)
    return list(groups.values())


def coefficients(L, rows):
    """Symmetric real part of <P_i [8H,P_j]> in the averaged ground state."""
    rhs = [commutator(L, (2, 1), {w: 1}) for w in rows]
    for i, a in enumerate(rows):
        for j in range(i+1):
            terms = defaultdict(int)
            for left, right in ((a, rhs[j]), (rows[j], rhs[i])):
                for w, c in right.items():
                    p, phase = multiply(left, w)
                    weight = (phase*c).real/2
                    if weight and not parity(p):
                        if int(weight) != weight:
                            raise ValueError('Expected integer double commutator')
                        terms[representative(L, p, True)] += int(weight)
            yield i, j, {w: c for w, c in terms.items() if c}


def prepare(src, out):
    model = tomllib.loads((src/'model.toml').read_text())
    if model['variant'] != 'baseline' or model.get('pair_reduced'):
        raise ValueError('Use an unreduced Fourier baseline')
    L = model['L']
    words = [tuple(divmod(int(p), 3) for p in line.split()) for line in (src/'words.txt').read_text().splitlines()]
    ids = {representative(L, w, True): i for i, w in enumerate(words)}
    if len(ids) != model['moments']+1 or ids.get(()) != 0:
        raise ValueError('Invalid moment labels')
    blocks = []
    for rows in plaquette_rows(L):
        n = len(rows)
        entries = []
        for i, j, terms in coefficients(L, rows):
            for w, c in terms.items():
                if w not in ids:
                    ids[w] = len(words)
                    words.append(w)
                entries.append((i+j*n, ids[w], c))
        blocks.append((n, entries))
    out.mkdir()
    sizes = model['blocks'].copy()
    with (src/'coefficients.bin').open('rb') as f, (out/'coefficients.bin').open('xb') as g:
        old = model['moments']
        np.fromfile(f, np.float64, old).tofile(g)
        np.zeros(len(words)-1-old).tofile(g)
        for n in sizes:
            a = read_matrix(f, n, old+1)
            a.resize((n*n, len(words)))
            write_matrix(g, a)
        if f.read(1):
            raise ValueError('Trailing data')
        for n, entries in blocks:
            i, j, c = zip(*entries)
            write_matrix(g, sparse.csc_matrix((np.asarray(c, float), (i, j)), shape=(n*n, len(words))))
            sizes.append(n)
    with (out/'words.txt').open('x') as f:
        for w in words:
            print(' '.join(str(i*3+a) for i, a in w), file=f)
    (out/'model.toml').write_text(f'L = {L}\nvariant = "baseline"\nblocks = {sizes}\n'
                                  f'moments = {len(words)-1}\nstability = true\n')
    print(f'Augmented by {[n for n, _ in blocks]}, extra moments={len(words)-old-1}')


def extract(src, out):
    model = tomllib.loads((src/'model.toml').read_text())
    L = model['L']
    sizes = model['blocks'][:-4]
    if not model.get('stability') or model['blocks'][-4:] != list(map(len, plaquette_rows(L))):
        raise ValueError('Not a plaquette stability solve')
    out.mkdir()
    factors = []
    with (src/'gram.bin').open('rb') as f, (out/'gram.bin').open('xb') as g:
        for n in sizes:
            np.fromfile(f, np.float64, n*(n+1)//2).tofile(g)
        for n in model['blocks'][-4:]:
            a = np.zeros((n, n))
            a.T[np.triu_indices(n)] = np.fromfile(f, np.float64, n*(n+1)//2)
            d, v = np.linalg.eigh(a, UPLO='L')
            factors.append(np.rint(v*np.sqrt(np.maximum(d, 0))*2**38).astype(np.int64).tolist())
        if f.read(1):
            raise ValueError('Trailing Gram entries')
    (out/'model.toml').write_text(f'L = {L}\nvariant = "baseline"\nblocks = {sizes}\n')
    (out/'stability.json').write_text(json.dumps(factors))
    shutil.copyfile(src/'local.json', out/'local.json')


def subtract(L, factors, residual, denominator):
    """Expand the rational PSD multipliers using nested Pauli commutators."""
    from .lattice import bonds

    if denominator % (1 << 76):
        raise ValueError('Incompatible denominator')
    for rows, raw in zip(plaquette_rows(L), factors, strict=True):
        f = np.asarray(raw, dtype=object)
        if f.shape != (len(rows),)*2 or any(type(x) is not int for x in f.flat):
            raise ValueError('Invalid stability factors')
        gram = f @ f.T
        for j, w in enumerate(rows):
            sites = {i for i, _ in w}
            for a, b, shell in bonds(L):
                if a not in sites and b not in sites:
                    continue
                for axis in range(3):
                    mid, p = multiply(((a, axis), (b, axis)), w)
                    if not p.imag:
                        continue
                    for i, left in enumerate(rows):
                        key, q = multiply(left, mid)
                        if q.imag and not parity(key):
                            # [left,[8H,w]]/2; Gram symmetry averages i,j.
                            c = -2*(2-shell)*int(p.imag*q.imag)
                            residual[representative(L, key, True)] -= c*gram[i, j]*(denominator >> 76)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'extract'))
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    (prepare if args.action == 'prepare' else extract)(args.source, args.output)
