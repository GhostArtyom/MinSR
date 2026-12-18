"""Lanczos ED in the zero-momentum, A1, even spin-inversion sector at Sz=0."""

import argparse
import ctypes
import json
import math
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

from .lattice import bonds, ed_energy


def solve(L, out):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    library = out / 'orbits.so'
    subprocess.run(['g++', '-std=c++17', '-O3', '-march=native', '-fopenmp', '-shared', '-fPIC',
                    '-Wall', f'-DSIDE={L}', str(Path(__file__).with_name('orbits.cpp')), '-o', str(library)],
                   check=True)
    lib = ctypes.CDLL(str(library.resolve()))
    lib.multiply.restype = None
    n = {4: 107, 6: 15804956}[L]
    basis = np.empty(n, dtype=np.uint64)
    sizes = np.empty(n, dtype=np.int32)

    def ptr(x):
        return x.ctypes.data_as(ctypes.c_void_p)

    print(f'Enumerating L={L}', flush=True)
    count = lib.enumerate_basis(ptr(basis), ptr(sizes), n)
    if count != n or sizes.sum() != math.comb(L*L, L*L//2):
        raise ValueError(f'Invalid orbit count or multiplicities: {count=}')
    order = np.argsort(basis)
    basis, sizes = basis[order], sizes[order]
    if np.any(basis[1:] <= basis[:-1]):
        raise ValueError('Duplicate orbits')
    print(f'Assembling {n} rows after {time.monotonic()-start:.2f}s', flush=True)
    edges = np.asarray(list(bonds(L)), dtype=np.int32)
    indices = np.empty((n, 4*L*L+1), dtype=np.int32)
    values = np.empty(indices.shape, dtype=float)
    lengths = np.empty_like(sizes)
    if lib.assemble(n, ptr(basis), ptr(sizes), ptr(edges), ptr(indices), ptr(values), ptr(lengths)):
        raise ValueError('Missing orbit')
    print(f'Lanczos: {lengths.sum()} entries after {time.monotonic()-start:.2f}s', flush=True)
    steps = 0

    def apply(x):
        nonlocal steps
        x = np.ascontiguousarray(x, dtype=np.float64)
        y = np.empty(n)
        lib.multiply(n, ptr(indices), ptr(values), ptr(lengths), ptr(x), ptr(y))
        steps += 1
        if steps <= 3 or steps % 10 == 0:
            print(f'matvec={steps} norm={np.linalg.norm(y):.10g} elapsed={time.monotonic()-start:.1f}', flush=True)
        return y

    rng = np.random.default_rng(2347)
    a, b = rng.normal(size=(2, n))
    skew = abs(a @ apply(b) - b @ apply(a))/n
    # The fully symmetric Dicke vector is an exact high-energy eigenstate.
    dicke = np.sqrt(sizes.astype(float))
    check = np.max(abs(apply(dicke) - 0.75*L*L*dicke))
    if not (skew < 1e-11 and check < 1e-9):
        raise ValueError(f'Operator check failed: {skew=} {check=}')
    operator = LinearOperator((n, n), matvec=apply, dtype=float)
    energy, vectors = eigsh(operator, k=1, which='SA', tol=1e-12, v0=a, ncv=32, maxiter=100)
    psi = vectors[:, 0]
    residual = np.linalg.norm(apply(psi)-energy[0]*psi)
    norm = np.linalg.norm(psi)
    e = energy[0]/(L*L)
    if not (residual < 1e-9 and abs(norm-1) < 1e-11):
        raise ValueError(f'Failed eigenpair check: {norm=} {residual=}')
    if L == 4 and abs(ed_energy()-e) > 1e-11:
        raise ValueError('Disagreement with full zero-magnetization ED')
    np.savez(out/'state.npz', basis=basis, sizes=sizes, psi=psi)
    result = {'L': L, 'dimension': n, 'sector': 'Sz=0 k=(0,0) A1 inversion=+', 'spin_per_site': e,
              'pauli_total': 4*energy[0], 'norm': norm, 'residual': residual, 'steps': steps,
              'skew': skew, 'dicke_error': check, 'seconds': time.monotonic()-start,
              'peak_rss_bytes': resource.getrusage(0).ru_maxrss*1024}
    (out/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('L', type=int, choices=(4, 6))
    p.add_argument('output', type=Path)
    args = p.parse_args()
    solve(args.L, args.output)
