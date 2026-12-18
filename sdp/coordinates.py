"""Change moment coordinates within each lattice support; never discard a direction."""

import argparse
import json
import shutil
import tomllib
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import eigh

from .invariants import images
from .joint import read_matrix, write_matrix
from .solver_log import log


@lru_cache(None)
def support(sites, L):
    return min(tuple(sorted(im)) for im in images(sites, L, (L, L), origin=True))


def metric(block, labels):
    # Stack contributions to different supports on separate rows. This
    # computes just the small diagonal submatrices of block.T @ block.
    a = block.tocoo()
    _, rows = np.unique(a.row.astype(np.int64)*len(labels)+labels[a.col], return_inverse=True)
    separated = sparse.csr_matrix((a.data, (rows, a.col)), shape=(len(rows), len(labels)))
    return separated.T @ separated


def basis(blocks, groups, count):
    """Whiten the total metric and diagonalize a generic weighted sum.

    If a support has independent channels for distinct operator spins, this
    separates them. Shared channels can remain coupled. A singular or badly
    conditioned group is left unchanged, not truncated.
    """
    labels = np.zeros(count, dtype=int)
    for label, ids in enumerate(groups, 1):
        labels[ids] = label
    total = weighted = sparse.csr_matrix((count, count))
    rng = np.random.default_rng(706)
    for block in blocks:
        g = metric(block, labels)
        total = total + g
        weighted = weighted + rng.normal()*g
    permutation = [0]
    transforms = [np.eye(1)]
    for ids in groups:
        permutation.extend(ids)
        u = np.eye(len(ids))
        if len(ids) > 1:
            g = total[ids, :][:, ids].toarray()
            if np.linalg.cond(g) < 1e6:
                _, u = eigh(weighted[ids, :][:, ids].toarray(), g)
                u /= np.linalg.norm(u, axis=0)
        transforms.append(u)
    if sorted(permutation) != list(range(count)):
        raise ValueError('Moment groups must partition the nonidentity columns')
    ix = np.argsort(permutation)
    t = sparse.block_diag(transforms, format='csr')[ix, :][:, ix]
    t.eliminate_zeros()
    return t


def prepare(src, dst):
    model = tomllib.loads((src/'model.toml').read_text())
    count = model['moments']+1
    groups = defaultdict(list)
    lines = (src/'words.txt').read_text().splitlines()
    if len(lines) != count or lines[0] or model.get('coordinates'):
        raise ValueError('Expected original moment coordinates')
    for i, row in enumerate(lines[1:], 1):
        sites = tuple(int(p)//3 for p in row.split())
        groups[support(sites, model['L'])].append(i)
    dst.mkdir()
    stats = []
    with (src/'coefficients.bin').open('rb') as f, (dst/'coefficients.bin').open('xb') as out:
        rhs = np.fromfile(f, np.float64, count-1)
        t = basis((read_matrix(f, n, count) for n in model['blocks']), list(groups.values()), count)
        if f.read(1):
            raise ValueError('Trailing data')
        (t[1:, 1:].T @ rhs).tofile(out)
        f.seek(rhs.nbytes)
        for n in model['blocks']:
            a = read_matrix(f, n, count)
            b = (a @ t).tocsc()
            b.data[abs(b.data) < 1e-10] = 0
            b.eliminate_zeros()
            error = sparse.linalg.norm(a @ t-b)
            if not error < 1e-8:
                raise ValueError(f'Excessive coordinate residual: {error}')
            stats.append([int(np.count_nonzero(np.diff(x.indptr)[1:])) for x in (a, b)])
            write_matrix(out, b)
    sparse.save_npz(dst/'coordinates.npz', t)
    for name in ['words.txt', 'lift.npz']:
        if (src/name).exists():
            shutil.copyfile(src/name, dst/name)
    (dst/'model.toml').write_text((src/'model.toml').read_text()+'\ncoordinates = true\n')
    (dst/'incidence.json').write_text(json.dumps(stats))
    log(f'{src}: peak incident columns {np.max(stats, axis=0)}, sum of squares {np.sum(np.square(stats), axis=0)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('dst', type=Path)
    args = parser.parse_args()
    prepare(args.src, args.dst)
