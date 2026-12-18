"""Matrix-free action of the D4-averaged local SOS and its rank-one adjoint."""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
from scipy import sparse

from .spin_blocks import extract, states
from .square_blocks import square_group


class SquareAction:
    def __init__(self, side, terms, coefficients):
        k = side**2
        self.bits = states(k, k//2)
        self.maps = [np.searchsorted(self.bits, extract(self.bits, g)) for g in square_group(side)]
        self.coefficients = coefficients.tocsr()
        if len(terms) != self.coefficients.shape[0]:
            raise ValueError('One coefficient row per bond product required')
        self.tree = {}
        self.swaps = {}
        for index, term in enumerate(terms):
            sites = [i for edge in term for i in edge]
            if len(set(sites)) != len(sites) or any(i not in range(k) for i in sites):
                raise ValueError('Expected disjoint bonds in the square')
            node = self.tree
            for i, j in term:
                if (i, j) not in self.swaps:
                    mask = ((self.bits >> i) ^ (self.bits >> j)) & 1
                    dest = self.bits ^ (mask*((1 << i)+(1 << j)))
                    self.swaps[i, j] = np.searchsorted(self.bits, dest)
                node = node.setdefault((i, j), {})
            if None in node:
                raise ValueError('Duplicate product')
            node[None] = index

    @classmethod
    def load(cls, src):
        data = json.loads((src/'columns.json').read_text())
        return cls(4, data['terms'], sparse.load_npz(src/'polynomials.npz'))

    def evaluate(self, x, v):
        """Return W(x)v and the derivatives of v^T W(x)v w.r.t. all multipliers."""
        if v.shape != self.bits.shape or x.shape != (self.coefficients.shape[1],):
            raise ValueError('Incorrect vector or multiplier dimension')
        weights = self.coefficients @ x
        output = np.zeros(len(v))
        gradient = np.zeros(len(weights))

        def visit(node, z):
            for edge, child in node.items():
                if edge is None:
                    result[:] += weights[child]*z
                    gradient[child] += rotated @ z
                else:
                    # Disjoint 2*SWAP-I factors commute. Reuse partial products
                    # only along the current branch, not across all operators.
                    visit(child, 2*z[self.swaps[edge]]-z)

        for perm in self.maps:
            rotated = v[perm]
            result = np.zeros(len(v))
            visit(self.tree, rotated)
            output[perm] += result
        return output/len(self.maps), (self.coefficients.T @ gradient)/len(self.maps)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    action = SquareAction.load(args.src)
    rng = np.random.default_rng(16)
    x = rng.normal(size=action.coefficients.shape[1])
    v = rng.normal(size=len(action.bits))
    v /= np.linalg.norm(v)
    y, grad = action.evaluate(x, v)
    err = abs(v @ y - x @ grad)
    if not err < 1e-9 or not abs(grad[0]-1) < 1e-12:
        raise ValueError('Adjoint or identity mismatch')
    print(json.dumps({'dimension': len(v), 'columns': len(x), 'adjoint_error': err,
                      'seconds': time.monotonic()-start, 'peak_rss_bytes': resource.getrusage(0).ru_maxrss*1024}))
