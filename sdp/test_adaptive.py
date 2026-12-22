"""Regression checks for the graph bootstrap and its completion oracle."""

import unittest

import numpy as np

from .adaptive import cut_coefficients, entry
from .low_order import orbits
from .screen import margin, patches


class AdaptiveTest(unittest.TestCase):
    def test_low_order(self):
        self.assertEqual(len(orbits(10, 2)), 40)
        self.assertEqual(len(orbits(10, 3)), 1180)

    def test_phase(self):
        # Degree-dependent phases: (i X)^dagger (i^2 YZ) = -ZZ.
        a, b = ((0, 0),), ((0, 1), (1, 2))
        self.assertEqual(entry(10, a, b), (((0, 0), (1, 0)), -1))
        self.assertEqual(entry(10, b, a), entry(10, a, b))
        self.assertEqual(entry(10, a, a), ((), 1))
        self.assertEqual(entry(10, a, ())[1], 0)

    def test_completion(self):
        rows = [((i, 0),) for i in range(3)]
        near = entry(10, rows[0], rows[1])[0]
        far = entry(10, rows[0], rows[2])[0]
        known = {(): 1.0, near: 0.9}
        # Missing end-to-end correlation can make the matrix positive.
        t, n = margin(10, rows, known)
        self.assertEqual(n, 1)
        self.assertAlmostEqual(t, 0.1, places=6)
        known[far] = 0.0
        q = np.empty((3, 3))
        t, n = margin(10, rows, known, separator=q)
        self.assertLess(t, 0)
        self.assertEqual(n, 0)
        coeff = cut_coefficients(10, rows, {(): 0, near: 1, far: 2}, q)
        self.assertAlmostEqual(sum(v * [1, 0.9, 0][j] for _, j, v in coeff), t)

    def test_patch_support(self):
        for sector, n in [("scalar", 128), ("vector", 138), ("linked", 232)]:
            group = next(patches(10, 1, 42, sector))
            self.assertEqual(len(set(group)), n)
            self.assertEqual(len(group[-1]), 6)
            for w in group:
                self.assertEqual(entry(10, w, w), ((), 1))
