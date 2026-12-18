"""Eliminate repeated-axis Fourier moments using exact SU(2) identities."""

import argparse
import json
import tomllib
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import sparse

from .invariants import eighth
from .joint import read_matrix, write_matrix
from .pauli import parity, representative


@lru_cache(None)
def labels(axes):
    """Distinct matching labels isolate a single invariant contraction for n<=6."""
    if not axes:
        return ((),)
    result = []
    for i in range(1, len(axes)):
        if axes[0] == axes[i]:
            for rest in labels(axes[1:i]+axes[i+1:]):
                shifted = tuple(a+1 for a in rest)
                result.append((0, *shifted[:i-1], 0, *shifted[i-1:]))
    return tuple(result)


def expand(L, word):
    if len(word) not in (4, 6) or max(Counter(a for _, a in word).values()) <= 2:
        return [word]
    if parity(word):
        raise ValueError('Expected even axis counts')
    sites, axes = zip(*word)
    return [representative(L, tuple(zip(sites, new)), True) for new in labels(axes)]


def residual_norm(L, residual):
    """Bound residuals on rotation-averaged states, independently of column order."""
    result = defaultdict(int)
    for word, coeff in residual.items():
        for key in expand(L, word):
            result[key] += coeff
    words = sorted(result)
    before = sum(map(abs, result.values()))
    for i, row in eighth(L, words):
        value = result.pop(words[i])
        for j, x in row.items():
            result[words[j]] += x*value
    return min(sum(map(abs, residual.values())), before, sum(map(abs, result.values())))


def transform(L, words):
    keys = [representative(L, w, True) for w in words]
    lookup = {w: i for i, w in enumerate(keys)}
    if len(lookup) != len(words) or keys[0]:
        raise ValueError('Invalid Fourier labels')
    relations = dict(eighth(L, keys))
    targets = []
    keep = []
    for i, w in enumerate(keys):
        if i in relations:
            targets.append(relations[i])
            continue
        expansion = expand(L, w)
        if len(expansion) == 1 or not all(k in lookup for k in expansion):
            targets.append([i])
            keep.append(i)
        else:
            targets.append([lookup[k] for k in expansion])
    index = {i: j for j, i in enumerate(keep)}
    ptr = np.cumsum([0, *map(len, targets)])
    cols = [index[j] for row in targets for j in row]
    values = [float(row[j]) if isinstance(row, dict) else 1. for row in targets for j in row]
    t = sparse.csr_matrix((values, cols, ptr), shape=(len(words), len(keep)))
    t.sum_duplicates()
    return t.tocsc(), [words[i] for i in keep]


def prepare(src, dst):
    model = tomllib.loads((src/'model.toml').read_text())
    words = [tuple(divmod(int(p), 3) for p in line.split()) for line in (src/'words.txt').read_text().splitlines()]
    if model['variant'] != 'baseline' or len(words) != model['moments']+1:
        raise ValueError('Expected Fourier-only coefficients')
    t, kept = transform(model['L'], words)
    print(f'Fourier moments {len(words)-1} -> {len(kept)-1}', flush=True)
    dst.mkdir()
    with (src/'coefficients.bin').open('rb') as f, (dst/'coefficients.bin').open('xb') as g:
        rhs = np.fromfile(f, np.float64, len(words)-1)
        (t[1:, 1:].T @ rhs).tofile(g)
        for n in model['blocks']:
            write_matrix(g, read_matrix(f, n, len(words)) @ t)
        if f.read(1):
            raise ValueError('Trailing coefficient data')
    with (dst/'words.txt').open('x') as f:
        for word in kept:
            print(' '.join(str(i*3+a) for i, a in word), file=f)
    (dst/'model.toml').write_text(f'L = {model["L"]}\nvariant = "baseline"\nblocks = {model["blocks"]}\n'
                                  f'moments = {len(kept)-1}\npair_reduced = true\n'
                                  f'basis = {json.dumps(model.get("basis", "standard"))}\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src', type=Path)
    p.add_argument('dst', type=Path)
    args = p.parse_args()
    prepare(args.src, args.dst)
