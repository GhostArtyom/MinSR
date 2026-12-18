"""Small independent checks of local extensions and sample-based selection."""

import unittest
from collections import defaultdict
from fractions import Fraction
from itertools import product

import numpy as np

from .guide import comparison
from .joint import parametrization
from .overlap import certified_shift, differences, integer_product
from .pauli import parity, representative
from .rotation import rotation_penalty
from .spin_blocks import (
    adjacent,
    casimir,
    central_slice,
    coupling,
    paths,
    spin_blocks,
    states,
    twirl,
)


class ExtensionTest(unittest.TestCase):
    def test_rotation_projection(self):
        # Four sites of a plaquette. Compare the symbolic Casimir with a
        # direct Hilbert-space average of ZZZZ and exact Pauli traces.
        sites = [0, 1, 6, 7]
        w = representative(6, tuple((i, 2) for i in sites), True)
        x = np.diag([(-1)**i.bit_count() for i in range(16)])
        averaged, den = twirl(x, 4)
        pauli = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
        residual = defaultdict(int)
        for axes in product(range(3), repeat=4):
            word = tuple(zip(sites, axes))
            if parity(word):
                continue
            matrix = np.array([[1]])
            for a in axes:
                matrix = np.kron(matrix, pauli[a])
            residual[representative(6, word, True)] += int((averaged*matrix).sum().real)
        residual[w] -= 16*den
        self.assertEqual(rotation_penalty(6, residual), 0)
        # Three equal-axis strings with weight 1/5 and 18 mixed with 1/15.
        self.assertEqual(rotation_penalty(6, {w: 1}), Fraction(9, 5))
        # xxxx, xxyy (adjacent), xyxy (opposite) give a single identity.
        t = parametrization(6, [(), *residual])
        self.assertEqual(t.shape, (4, 3))
        np.testing.assert_allclose(np.array([0, *residual.values()]) @ t, 0, atol=1e-10)

    def test_swap_and_coupling(self):
        basis = states(6, 3)
        for j, group in paths(6).items():
            u = coupling(6, j, 0)
            np.testing.assert_allclose(u.T @ u, np.eye(len(group)), atol=1e-14)
            for i in range(5):
                change = ((basis >> i) ^ (basis >> (i+1))) & 1
                target = basis ^ (change * (3 << i))
                np.testing.assert_allclose(adjacent(group, i).toarray(),
                                           u.T @ u[np.searchsorted(basis, target)], atol=1e-14)

    def test_average(self):
        x = np.diag(np.arange(32)**2)
        num, den = twirl(x, 5)
        self.assertFalse(casimir(num, 5).any())
        self.assertEqual(num.trace(), den*x.trace())
        other, divisor = twirl(num, 5)
        np.testing.assert_array_equal(other, num*divisor)

    def test_rectangle(self):
        # Exchange the two opposite corners of the embedded patch.
        b = np.arange(512)
        p = b ^ (((b ^ (b >> 8)) & 1)*257)
        term = np.eye(512)[p]
        spectrum = np.concatenate([np.linalg.eigvalsh(a) for _, a in spin_blocks(term, (3, 4))])
        ref = np.linalg.eigvalsh(central_slice(term, (3, 4))/2)
        np.testing.assert_allclose(np.sort(spectrum), ref, atol=1e-12)

    def test_shift(self):
        shape = (3, 3)
        term = np.eye(512, dtype=object)
        y = [1/64] + [0]*len(differences(shape))
        shift, penalty = certified_shift(term, 64, shape, y)
        self.assertLessEqual(shift+penalty, Fraction(1, 64))
        self.assertAlmostEqual(float(shift), 1/64, places=9)
        with self.assertRaises(ValueError):
            certified_shift(term, 64, shape, [0.1, *y[1:]])
        with self.assertRaises(OverflowError):
            integer_product(np.array([[2.**30]]), np.array([[2.**30]]))

    def test_fixed_budget(self):
        spins = np.random.default_rng(5).choice([-1, 1], size=(16, 100))
        modes = comparison(spins, 10, 4, 9)
        self.assertEqual(set(modes), {'geometry', 'random', 'minsr'})
        for data in modes.values():
            self.assertEqual(len(data['directions']), 4)
            for row in data['directions']:
                self.assertTrue(all(len(w) == 4 and c for w, c in row))
        self.assertLess(np.mean(modes['minsr']['scores']), 1)
