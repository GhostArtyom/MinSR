"""Sparse integer maps from symmetry-reduced Pauli moments to PSD blocks."""

from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from math import lcm

import numpy as np
from scipy.sparse import coo_matrix

from .basis import local_basis, region
from .ground_constraints import ground_blocks
from .lattice import bonds
from .local_rdm import add_rdm
from .pauli import multiply, parity, representative


class Model:
    def __init__(self, L=4, J1="1", J2="0.5", degree=1, patch="2x2", radius=1,
                 basis="pauli", point_group=True, rdms=(), stationary=False,
                 stability=False, directions=()):
        self.L = L
        self.point_group = point_group
        self.index = {(): 0}
        self.blocks = []
        self.equalities = []
        couplings = [Fraction(str(x)) for x in (J1, J2)]
        scale = lcm(*(x.denominator for x in couplings))
        self.weights = [int(x * scale) for x in couplings]
        if max(map(abs, self.weights)) > 10**6:
            raise ValueError("Use small rational couplings for exact integer assembly")
        self.denominator = 4 * L**2 * scale
        self.objective = defaultdict(int)
        for i, j, shell in bonds(L):
            self.objective[self.column(((i, 2), (j, 2)))] += 3 * self.weights[shell]
        # All three single-axis blocks coincide. Identity has norm one.
        self.gram([{((i, 2),): 1} for i in range(L**2)])
        if degree not in (1, 2, 3, 4) or radius < 1 or basis not in ("pauli", "exchange", "singlet", "su2"):
            raise ValueError("Invalid basis settings")
        if basis != "pauli" and degree != 2:
            raise ValueError("Spin-adapted rows require degree 2")
        if degree > 1 or directions:
            if len(region(L, patch)) > 9:
                raise ValueError("Use a patch of at most 9 sites, or the Julia global solver")
            for block in local_basis(L, patch, degree, radius, basis, directions).values():
                self.gram(block)
            if basis == "su2":
                # For distinct sites, an invariant rank-four spin tensor is
                # a sum of the three delta pairings: xxxx=xxyy+xyxy+xyyx.
                for sites in combinations(region(L, patch), 4):
                    self.equality({tuple(zip(sites, axes)): c for axes, c in (
                        ((0, 0, 0, 0), 1), ((0, 0, 1, 1), -1),
                        ((0, 1, 0, 1), -1), ((0, 1, 1, 0), -1))})
        self.operator_rows = sum(n for n, _, _ in self.blocks)
        for name in rdms:
            add_rdm(self, region(L, name))
        ground_blocks(self, stationary, stability)

    def column(self, word):
        key = representative(self.L, word, self.point_group)
        return self.index.setdefault(key, len(self.index))

    def equality(self, terms):
        row = defaultdict(int)
        for word, c in terms.items():
            if not parity(word):
                assert not c.imag
                row[self.column(word)] += int(c.real)
        clean = {i: c for i, c in row.items() if c}
        if clean and clean not in self.equalities:
            self.equalities.append(clean)

    def gram(self, left, right=None):
        # For K use the symmetric part. It equals K on a stationary state.
        n = len(left)
        if n > 512:
            raise ValueError("Local block too large; reduce the patch, radius or degree")
        rows, columns, values = [], [], []
        for i, a in enumerate(left):
            for j, b in enumerate(left if right is None else right):
                if right is None and j < i:
                    continue
                for u, x in a.items():
                    for v, y in b.items():
                        word, phase = multiply(u, v)
                        if parity(word):
                            continue
                        c = x.conjugate() * y * phase
                        if not c.real:
                            continue  # real part of a Hermitian PSD matrix is PSD
                        assert c.real == int(c.real)
                        col = self.column(word)
                        for pos in (i * n + j, j * n + i):
                            rows.append(pos)
                            columns.append(col)
                            values.append(int(c.real))
                            if right is None and i == j:
                                break
        self.add_block(n, rows, columns, values, 1 if right is None else 8 * max(1, *map(abs, self.weights)))

    def add_block(self, n, rows, cols, values, divisor):
        matrix = coo_matrix((np.asarray(values, dtype=np.int64), (rows, cols)),
                            shape=(n*n, len(self.index))).tocsr()
        matrix.eliminate_zeros()
        if matrix.nnz:
            self.blocks.append((n, matrix, divisor))
