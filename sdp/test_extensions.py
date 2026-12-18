"""Checks for rotational compression, stability, D4 and SDP logging."""

import unittest
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .direct import contractions, matchings, mirrors
from .global_spin import lift
from .invariants import counts, eighth, singlet_trace
from .pair_reduce import labels, residual_norm, transform
from .pauli import representative
from .solver_log import objectives, stream
from .spin_blocks import adjacent, paths, states
from .square_action import SquareAction
from .square_blocks import dimensions, invariant_operator, square_bases, square_group
from .square_spectrum import Spectrum
from .stability import coefficients, plaquette_rows, subtract


class ExtensionTests(unittest.TestCase):
    def test_square_action(self):
        from scipy import sparse

        terms = [(), ((0, 2),), ((0, 2), (1, 5)), ((3, 4), (0, 7), (1, 2))]
        rng = np.random.default_rng(16)
        t = rng.normal(size=(len(terms), 3))
        action = SquareAction(3, terms, sparse.csr_matrix(t))
        bits = action.bits
        v = rng.normal(size=len(bits))
        x = rng.normal(size=3)
        value, gradient = action.evaluate(x, v)
        expected = np.zeros((len(bits), len(terms)))
        # Independent expansion as a sum of permutations, with D4 acting
        # on bond endpoints rather than the input and output vectors.
        for g in square_group(3):
            for col, term in enumerate(terms):
                for flags in product((0, 1), repeat=len(term)):
                    dest = bits.copy()
                    for (a, b), flag in zip(term, flags):
                        if flag:
                            i, j = g[a], g[b]
                            dest ^= (((bits >> i) ^ (bits >> j)) & 1)*((1 << i)+(1 << j))
                    weight = 2**sum(flags)*(-1)**flags.count(0)
                    expected[:, col] += weight*v[np.searchsorted(bits, dest)]/8
        np.testing.assert_allclose(value, expected @ t @ x, atol=1e-12)
        np.testing.assert_allclose(gradient, v @ expected @ t, atol=1e-12)
        with TemporaryDirectory() as tmp:
            spec = Spectrum(action, terms, Path(tmp))
            op = spec.operator(x)
            np.testing.assert_allclose(op @ v, value, atol=1e-12)
            np.testing.assert_allclose(t.T @ spec.apply(v, True), gradient, atol=1e-12)
            dense = op @ np.eye(len(bits))
            minimum, _, cut, residual = spec.cut(x)
            self.assertAlmostEqual(minimum, np.linalg.eigvalsh(dense)[0], places=9)
            self.assertAlmostEqual(minimum, cut @ x, places=9)
            self.assertLess(residual, 1e-7)
            batch = spec.directions(x, 4)
            self.assertEqual(len(batch), 4)
            for (value, _, g, _), exact in zip(batch, np.linalg.eigvalsh(dense)[:4]):
                self.assertAlmostEqual(value, exact, places=8)
                self.assertAlmostEqual(g @ x, exact, places=8)

    def test_lift_gram(self):
        packed = [[2., 1., 3.], [4.]]
        with TemporaryDirectory() as tmp:
            src = Path(tmp)
            u = np.array([[1., 0., 0.], [0., .6, .8], [0., -.8, .6]])
            np.savez(src/'lift.npz', **{'0_0': u[:2], '0_1': u[2:]})
            lift(packed, src, {'blocks': [2, 1], 'original_blocks': [3]}, src)
            expected = u.T @ np.array([[2, 1, 0], [1, 3, 0], [0, 0, 4]]) @ u
            np.testing.assert_allclose(np.fromfile(src/'lifted.bin'), expected[np.triu_indices(3)])

    def test_eighth_order(self):
        # Asymmetric support: verify every rational relation against all 105
        # Cartesian pairings, independently of the spatial orbit reduction.
        sites = (0, 1, 2, 4, 10, 24, 32, 43)
        axes = sorted({tuple(map(tuple(dict.fromkeys(a)).index, a)) for a in product(range(3), repeat=8)
                       if all(a.count(x)%2 == 0 for x in range(3))})
        words = [tuple(zip(sites, a)) for a in axes]
        relations = dict(eighth(10, words))
        self.assertEqual(len(words)-len(relations), 91)
        self.assertEqual(singlet_trace(tuple(range(8))), 91)
        a = contractions(8)[:, [sum(x*3**i for i, x in enumerate(row)) for row in axes]].astype(int)
        for i, row in relations.items():
            np.testing.assert_array_equal(a[:, i], sum(a[:, j].astype(object)*v for j, v in row.items()))

    def test_constraint_rank(self):
        for shape, expected in [((3, 3), 331), ((3, 4), 1068)]:
            self.assertEqual(sum(r for _, _, r in counts(6, shape, mirrors(shape))), expected)
        ranks = list(counts(6, (4, 4), square_group(4)))
        self.assertEqual(sum(r for _, _, r in ranks), 25674)
        self.assertEqual(sum(n for _, n, _ in ranks)+1, 2217565)

    def test_pairing_expansion(self):
        for n in (4, 6):
            for axes in product(range(3), repeat=n):
                if any(axes.count(a) % 2 for a in range(3)):
                    continue
                for matching in matchings(tuple(range(n))):
                    original = all(axes[i] == axes[j] for i, j in matching)
                    terms = sum(all(row[i] == row[j] for i, j in matching) for row in labels(axes))
                    self.assertEqual(terms, int(original))
        words = [(), tuple((i, 0) for i in range(4))]
        matrix, kept = transform(8, words)
        self.assertEqual(kept, words)  # Missing partners must not be dropped.
        self.assertEqual(matrix.shape, (2, 2))
        partners = {representative(8, tuple(enumerate(a)), True) for a in labels((0,)*4)}
        matrix, kept = transform(8, words+sorted(partners))
        self.assertEqual(len(kept), 1+len(partners))
        residual = {w: int(x) for w, x in zip(kept, matrix.toarray()[1])}
        residual[words[1]] = -1
        self.assertEqual(residual_norm(8, residual), 0)

    def test_stability_expansion(self):
        rng = np.random.default_rng(7)
        factors = []
        expected = defaultdict(int)
        for rows in plaquette_rows(6):
            f = rng.integers(-5, 6, (len(rows),)*2)
            factors.append(f.tolist())
            g = f @ f.T
            for i, j, terms in coefficients(6, rows):
                for w, value in terms.items():
                    expected[w] += int(g[i, j])*value*(1 if i == j else 2)
        subtract(6, factors, expected, 1 << 76)
        self.assertFalse(any(expected.values()))
        # A single X on one site changes four nearest and four diagonal bonds.
        _, _, row = next(coefficients(6, [((0, 0),)]))
        self.assertEqual(row, {((0, 0), (1, 0)): -32, ((0, 0), (7, 0)): -16})

    def test_square_spectrum(self):
        terms = [(((0, 1),), 0.4), (((1, 4), (2, 6)), -0.3)]
        group = square_group(3)
        bits = states(9, 4)
        identity = np.eye(len(bits))
        matrix = np.zeros_like(identity)
        for image in group:
            for pairs, value in terms:
                a = identity
                for i, j in pairs:
                    i, j = image[i], image[j]
                    flip = ((bits >> i) ^ (bits >> j)) & 1
                    swapped = bits ^ (flip*((1 << i)+(1 << j)))
                    a = 2*a[np.searchsorted(bits, swapped)]-a
                matrix += a*value/8
        eig = []
        for spin, rows in paths(9).items():
            swaps = [adjacent(rows, i) for i in range(8)]
            bases = square_bases(3, spin, swaps)
            for label, a in invariant_operator(3, swaps, bases, terms):
                eig.extend(np.linalg.eigvalsh(a).tolist()*(2 if label == (0, 0) else 1))
        np.testing.assert_allclose(np.sort(eig), np.linalg.eigvalsh(matrix), atol=1e-12)
        sizes = [n for spin in paths(16) for n in dimensions(4, spin).values()]
        self.assertEqual(sum(n*(n+1)//2 for n in sizes), 2217565)

    def test_solver_log(self):
        buf = StringIO()
        with redirect_stdout(buf):
            emit = stream()
            emit('Iter')
            emit('ation 1\nIteration 2\n')
            objectives(.5, .49, scale=-1)
        lines = buf.getvalue().splitlines()
        self.assertEqual(len(lines), 4)
        for line in lines:
            self.assertRegex(line, r'^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} ')
        self.assertIn('Iteration 1', lines[0])
        self.assertIn('primal=0.5 dual=0.49', lines[2])
        self.assertIn('primal=-0.5 dual=-0.49', lines[3])
