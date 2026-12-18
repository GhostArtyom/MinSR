"""Joint Fourier and SU(2)-invariant 3x3 SDP, with optional multiplicity reduction."""

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import null_space
from scipy.sparse.csgraph import connected_components

from .pauli import representative
from .rotation import angular_laplacian, in_patch
from .spin_blocks import coupling, paths, states


def parametrization(L, words):
    """y = T z, with local rotation identities imposed on the shared y."""
    ids = {w: i for i, w in enumerate(words)}
    if len(ids) != len(words) or words[0]:
        raise ValueError('Expected unique moments starting with identity')
    triples = [(i, ids[key], c) for i, w in enumerate(words) if in_patch(L, w)
               for key, c in angular_laplacian(L, w)]
    i, j, c = zip(*triples)
    lap = sparse.csr_matrix((c, (i, j)), shape=(len(words),)*2)
    _, labels = connected_components(lap, directed=False)
    rows, cols, values = [], [], []
    offset = 0
    for label in np.unique(labels):
        ix = np.flatnonzero(labels == label)
        u = np.ones((1, 1)) if len(ix) == 1 and not lap[ix[0], ix[0]] else null_space(lap[ix][:, ix].toarray())
        a, b = np.where(abs(u) > 1e-12)
        rows.extend(ix[a])
        cols.extend(offset+b)
        values.extend(u[a, b])
        offset += u.shape[1]
    t = sparse.csc_matrix((values, (rows, cols)), shape=(len(words), offset))
    if t[0, 0] != 1 or sparse.linalg.norm(lap @ t) > 1e-9:
        raise ValueError('Rotation constraint mismatch')
    return t


def read_matrix(f, n, count):
    ptr = np.fromfile(f, np.int64, count+1)
    ix = np.fromfile(f, np.int32, ptr[-1])
    val = np.fromfile(f, np.float64, ptr[-1])
    return sparse.csc_matrix((val, ix, ptr), shape=(n*n, count))


def write_matrix(f, matrix):
    matrix = matrix.tocsc()
    matrix.data[abs(matrix.data) < 1e-12] = 0
    matrix.eliminate_zeros()
    matrix.indptr.astype(np.int64).tofile(f)
    matrix.indices.astype(np.int32).tofile(f)
    matrix.data.tofile(f)


def bases():
    # The m=+1/2 slice is in the even parity block. It sees every irrep.
    return [coupling(9, j, 1) for j in sorted(paths(9))]


def compress(even):
    ix = states(9, 4) >> 1
    sub = even[(ix[:, None] + 256*ix).ravel()].tocsc()
    active = np.flatnonzero(np.diff(sub.indptr))
    a = sub[:, active].T.toarray().reshape(-1, len(ix), len(ix))
    a += np.tril(a, -1).transpose(0, 2, 1)
    blocks = []
    recovered = np.zeros_like(a)
    for u in bases():
        n = u.shape[1]
        b = u.T @ a @ u
        recovered += u @ b @ u.T
        i, j = np.tril_indices(n)
        rows = i+n*j
        blocks.append(sparse.csc_matrix((b[:, i, j].ravel(), (np.tile(rows, len(active)),
                                          np.repeat(active, len(i)))), shape=(n*n, even.shape[1])))
    error = np.max(abs(a-recovered))
    print(f'Central slice reconstruction error {error}', flush=True)
    if error > 1e-9:
        raise ValueError('Spin blocks fail to reconstruct shared moments')
    return blocks


def prepare(src, out, dense):
    model = tomllib.loads((src/'model.toml').read_text())
    L = model['L']
    if model['variant'] != '3x3' or model['blocks'][-2:] != [256, 256]:
        raise ValueError('Expected a full 3x3 model')
    words = [representative(L, tuple(sorted(divmod(int(p), 3) for p in line.split())), True)
             for line in (src/'words.txt').read_text().splitlines()]
    t = parametrization(L, words)
    print(f'Moment map: {t.shape}', flush=True)
    out.mkdir(exist_ok=False)
    sizes = model['blocks'][:-2]
    with (src/'coefficients.bin').open('rb') as f, (out/'coefficients.bin').open('xb') as g:
        rhs = np.fromfile(f, np.float64, model['moments'])
        (t[1:, 1:].T @ rhs).tofile(g)
        for n in sizes:
            write_matrix(g, read_matrix(f, n, len(words)) @ t)
        even, odd = [read_matrix(f, 256, len(words)) @ t for _ in range(2)]
        if f.read(1):
            raise ValueError('Unexpected trailing coefficients')
        for block in ([even, odd] if dense else compress(even)):
            write_matrix(g, block)
            sizes.append(int(np.sqrt(block.shape[0])))
    (out/'model.toml').write_text(f'L = {L}\nvariant = "3x3"\nblocks = {sizes}\nmoments = {t.shape[1]-1}\n'
                                 f'su2_dense = {str(dense).lower()}\n')


def lift(out):
    """Lift numerical SOS matrices to parity coordinates for the integer verifier."""
    model = json.loads((out/'status.json').read_text())
    dense = model['su2_dense']
    sizes = model['blocks'][:(-2 if dense else -5)]
    dst = out/'lifted'
    dst.mkdir()
    with (out/'gram.bin').open('rb') as f, (dst/'gram.bin').open('xb') as g:
        for n in (model['blocks'] if dense else sizes):
            np.fromfile(f, np.float64, n*(n+1)//2).tofile(g)
        if not dense:
            ix = states(9, 4) >> 1
            z = np.zeros((256, 256))
            for u in bases():
                n = u.shape[1]
                b = np.zeros((n, n))
                b.T[np.triu_indices(n)] = np.fromfile(f, np.float64, n*(n+1)//2)
                z[np.ix_(ix, ix)] += u @ (b+np.tril(b, -1).T) @ u.T
            z.T[np.triu_indices(256)].tofile(g)
            np.zeros(256*257//2).tofile(g)
        if f.read(1):
            raise ValueError('Extra Gram entries')
    (dst/'model.toml').write_text(f'L = {model["L"]}\nvariant = "3x3"\nblocks = {sizes+[256,256]}\nsu2_local = true\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--source', type=Path)
    p.add_argument('--dense', action='store_true')
    args = p.parse_args()
    if args.source:
        prepare(args.source, args.output, args.dense)
    else:
        lift(args.output)
