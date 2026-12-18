"""Lowest local eigenpair and separating linear inequality for the square SDP."""

import argparse
import ctypes
import json
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

from .square_action import SquareAction


class Spectrum:
    def __init__(self, action, terms, work):
        self.action = action
        self.k = int(action.bits[-1]).bit_length()
        if self.k > 16 or len(terms) != action.coefficients.shape[0]:
            raise ValueError('Unexpected square dimensions')
        self.edges = np.zeros((len(terms), self.k//2+1), np.int32)
        for i, term in enumerate(terms):
            sites = [j for edge in term for j in edge]
            if len(set(sites)) != len(sites) or any(j not in range(self.k) for j in sites):
                raise ValueError('Invalid disjoint bond product')
            self.edges[i, :len(term)] = [(1 << a)+(1 << b) for a, b in term]
        self.maps = np.ascontiguousarray(action.maps, dtype=np.int32)
        self.bits = action.bits.astype(np.int32)
        library = work/'walsh.so'
        subprocess.run(['g++', '-std=c++17', '-O3', '-march=native', '-fopenmp', '-shared', '-fPIC',
                        '-Wall', str(Path(__file__).with_name('walsh.cpp')), '-o', str(library)], check=True)
        self.kernel = ctypes.CDLL(str(library.resolve())).apply
        self.kernel.argtypes = [ctypes.c_int]*3 + [ctypes.c_void_p]*5 + [ctypes.c_int]
        self.kernel.restype = None

    def apply(self, vector, reverse):
        n, count = len(self.bits), len(self.edges)
        x = np.ascontiguousarray(vector, dtype=np.float64)
        if x.shape != (n if reverse else count,) or not np.isfinite(x).all():
            raise ValueError('Invalid Walsh input')
        out = np.zeros(count if reverse else (n, n))
        self.kernel(self.k, n, count, self.edges.ctypes.data, self.bits.ctypes.data,
                    self.maps.ctypes.data, x.ctypes.data, out.ctypes.data, reverse)
        return out

    def operator(self, x):
        matrix = self.apply(self.action.coefficients @ x, False)

        def multiply(v):
            rotated = v.reshape(-1)[self.maps]
            products = matrix @ rotated.T
            result = np.zeros(len(self.bits))
            for perm, values in zip(self.maps, products.T):
                result[perm] += values/8
            return result

        return LinearOperator(matrix.shape, matvec=multiply, dtype=float)

    def cut(self, x, tol=1e-9):
        return self.directions(x, 1, tol)[0]

    def directions(self, x, count, tol=1e-9):
        """Reuse one local matrix for the lowest Ritz vectors in a round."""
        if not 1 <= count < len(self.bits):
            raise ValueError('Invalid number of directions')
        op = self.operator(x)
        vals, vecs = eigsh(op, k=count, which='SA', tol=tol, v0=np.random.default_rng(17).normal(size=len(self.bits)))
        results = []
        for j in np.argsort(vals):
            value, v = vals[j], vecs[:, j]
            if results and value >= -1e-8:
                break
            gradient = self.action.coefficients.T @ self.apply(v, True)
            residual = np.linalg.norm(op @ v - value*v)
            if not abs(gradient @ x-value) <= 1e-9*max(1., abs(value)):
                raise ValueError('Separation mismatch')
            results.append((value, v, gradient, residual))
        return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src', type=Path)
    p.add_argument('work', type=Path)
    args = p.parse_args()
    start = time.monotonic()
    args.work.mkdir()
    action = SquareAction.load(args.src)
    terms = json.loads((args.src/'columns.json').read_text())['terms']
    spec = Spectrum(action, terms, args.work)
    x = np.random.default_rng(16).normal(size=action.coefficients.shape[1])
    x /= np.linalg.norm(x)
    value, v, gradient, residual = spec.cut(x)
    ref, adj = action.evaluate(x, v)
    error = np.linalg.norm(ref-value*v)
    np.testing.assert_allclose(gradient, adj, atol=1e-10, rtol=1e-10)
    if error > 1e-7 or value >= 0:
        raise ValueError('Expected a validated negative direction')
    np.savez(args.work/'cut.npz', x=x, v=v, gradient=gradient)
    print(json.dumps({'test_eigenvalue': value, 'residual': residual, 'independent_error': error,
                      'seconds': time.monotonic()-start, 'peak_rss_bytes': resource.getrusage(0).ru_maxrss*1024}))
