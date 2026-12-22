"""Reference counts and physical meaning of the fixed three-site spaces."""

import unittest
from itertools import permutations

import numpy as np

from .bond_queue import cases
from .bond_space import supports


class BondSpaces(unittest.TestCase):
    def test_paths(self):
        self.assertEqual(supports("11"), [(0, 1, 2), (0, 1, 10)])
        self.assertEqual(supports("12"), [(0, 1, 10), (0, 1, 12)])
        self.assertEqual(supports("22"), [(0, 2, 11), (0, 11, 22)])
        self.assertEqual(len(supports("all")), 5)
        names = [name for f in ("11", "12", "22", "all") for name, _, _ in cases(f)]
        self.assertEqual(len(set(names)), 34)

    def test_composites_span_spin_zero_and_one(self):
        # Independently check J^2 on all 27 Cartesian products of three spins.
        eps = np.zeros((3, 3, 3))
        for a, b, c in permutations(range(3)):
            eps[a, b, c] = 1 if (b - a) % 3 == 1 else -1
        eye = np.eye(3)
        casimir = np.zeros((27, 27))
        for g in eps:
            op = (
                np.kron(g, np.eye(9))
                + np.kron(eye, np.kron(g, eye))
                + np.kron(np.eye(9), g)
            )
            casimir -= op @ op
        np.testing.assert_allclose(casimir @ eps.ravel(), 0)
        rows = np.stack(
            [
                np.moveaxis(np.einsum("i,jk->ijk", a, eye), 0, i).ravel()
                for a in eye
                for i in range(3)
            ]
        )
        self.assertEqual(np.linalg.matrix_rank(rows), 9)
        np.testing.assert_allclose(rows @ casimir, 2 * rows)
        np.testing.assert_array_equal(
            np.rint(np.linalg.eigvalsh(casimir)), [0] + 9 * [2] + 10 * [6] + 7 * [12]
        )
