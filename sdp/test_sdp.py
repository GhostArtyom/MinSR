"""CPU checks: OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest sdp.test_sdp."""

import json
import unittest
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse.linalg import eigsh

from .certificate import verify
from .compare import compare
from .guide import directions
from .lattice import bonds, ed_matrix
from .moment import Model
from .pauli import multiply, representative
from .plaquettes import plaquette_spectrum
from .solve import solve
from .verify_witness import accumulate
from .verify_witness import verify as verify_global


def expectation(word, states, psi):
    # Apply the full Pauli product directly to computational basis vectors.
    target = states.copy()
    phase = np.ones(len(states), dtype=complex)
    for i, a in word:
        if a != 0:
            phase *= (1 - 2 * ((states >> i) & 1)) * (1j if a == 1 else 1)
        if a != 2:
            target ^= 1 << i
    return np.vdot(psi[target], phase * psi[states]).real


class SquareTest(unittest.TestCase):
    def test_plaquette_geometry(self):
        for origins, size, minimum in (
            ([(0, 0), (1, 0)], 6, 0),
            ([(0, 0), (1, 1)], 7, 1),
            ([(0, 0), (2, 0)], 8, 0),
            ([(0, 0), (1, 0), (2, 0)], 8, 0),
            ([(0, 0), (1, 0), (0, 1), (1, 1)], 9, 2.668608087256),
        ):
            with self.subTest(origins=origins):
                spectrum = plaquette_spectrum(origins)
                self.assertEqual(len(spectrum), 1 << size)
                self.assertAlmostEqual(spectrum[0], minimum, places=10)

    def test_witness_against_dense_operator(self):
        # Direct 3x3 Hilbert-space check. No orbit sums, products of symbolic
        # words, or Fourier assumptions: the waves need not even be characters.
        L = 3
        codes = [[0], [1, 5], [0, 4, 10], [0, 3], []]
        rng = np.random.default_rng(731)
        blocks = []
        gram = np.zeros((512, 512), dtype=complex)
        paulis = np.array([np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], np.diag([1, -1])])
        for rank in (1, 2):
            block = {f'{name}_{part}': rng.integers(-3, 4, size=size).tolist()
                     for name, size in [('factor', rank * len(codes)), ('wave', 9)]
                     for part in ('re', 'im')}
            blocks.append(block)
            for col in range(rank):
                op = np.zeros_like(gram)
                for t in range(9):
                    wave = complex(block['wave_re'][t], block['wave_im'][t])
                    for i, word in enumerate(codes):
                        axes = np.zeros((L, L), dtype=int)
                        for p in word:
                            axes.flat[p // 3] = p % 3 + 1
                        axes = np.roll(axes, divmod(t, L), axis=(0, 1))
                        j = col * len(codes) + i
                        term = wave * complex(block['factor_re'][j], block['factor_im'][j])
                        for axis in axes.flat:
                            term = np.kron(term, paulis[axis])
                        op += term
                gram += op.conj().T @ op

        # Trace against the full Pauli basis, contracting one spin at a time.
        tensor = gram.reshape((2,) * 18)
        for left in range(9, 0, -1):
            tensor = np.tensordot(tensor, paulis, axes=([0, left], [2, 1]))
        expected = defaultdict(int)
        for axes in zip(*np.nonzero(tensor)):
            if any(axes.count(a) % 2 for a in (1, 2, 3)):
                continue
            word = tuple((i, a - 1) for i, a in enumerate(axes) if a)
            value = tensor[axes] / 512
            self.assertEqual(value, int(value.real))
            expected[representative(L, word, True)] += int(value.real)
        actual = defaultdict(int)
        accumulate({'words': codes, 'blocks': blocks}, L, actual)
        for key in expected.keys() | actual.keys():
            self.assertEqual(actual[key], expected[key], key)

    def test_corner_witness(self):
        # Each column is (|01> - |10>) tensored with one spectator state.
        # 128 F F^T / 16^2 = (I - XX - YY - ZZ)/4 on the first bond.
        factors = [[0] * 4096 for _ in range(2)]
        for rest in range(32):
            p = (rest.bit_count() + 1) % 2
            i = 64 * rest + 2 * rest
            factors[p][i:i+2] = [1, -1]
        data = {"L": 4, "scale": 16, "groups": [], "corner": factors}
        self.assertEqual(verify_global(data), (Fraction(-13, 4), 3))
        factors.pop()
        with self.assertRaises(ValueError):
            verify_global(data)

    def test_region_witness(self):
        # Identity factors produce 2^k I before division by scale^2.
        for name, k in [('2x2', 4), ('2x3', 6), ('corner', 7), ('2x4', 8),
                        ('notch', 8), ('disjoint', 8), ('3x3', 9)]:
            n = 1 << (k-1)
            factor = np.eye(n, dtype=int).ravel().tolist()
            data = {'L': 6, 'scale': 16, 'groups': [], 'region': name, 'rdm': [factor]*2}
            penalty = Fraction(9, 4)
            self.assertEqual(verify_global(data), (-Fraction(2**k, 256)-penalty, penalty))

    def test_real_space_witness(self):
        # Three copies of (X0 + X1 + X4 + X5)^2 / 16 after spin averaging.
        scale = 2**38
        block = {"factor_re": [scale] * 12, "factor_im": [0] * 12,
                 "wave_re": [scale] + [0] * 15, "wave_im": [0] * 16}
        group = {"words": [[0], [3], [12], [15]], "blocks": [block]}
        data = {"L": 4, "scale": scale, "groups": [group]}
        self.assertEqual(verify_global(data), (Fraction(-3, 4), 0))
        block["factor_re"] = [0] * 12
        self.assertEqual(verify_global(data), (Fraction(-9, 4), Fraction(9, 4)))
        # (Y0 - i Z0 X1)^dagger (Y0 - i Z0 X1) = 2 I + 2 X0 X1.
        group["words"] = [[1], [2, 3]]
        block.update(factor_re=[scale, 0], factor_im=[0, -scale])
        # The one nonzero translation has weight 1/N in the square.
        self.assertEqual(verify_global(data), (Fraction(-9, 4), Fraction(17, 8)))
        # A single seed with opposite amplitudes across a periodic bond.
        group["words"] = [[0]]
        block.update(factor_re=[scale], factor_im=[0], wave_re=[0] * 16,
                     wave_im=[scale, 0, 0, -scale] + [0] * 12)
        self.assertEqual(verify_global(data), (Fraction(-5, 2), Fraction(19, 8)))
        for word in ([0, 1], [-1], [48], [1.0]):
            group["words"][0] = word
            with self.assertRaises(ValueError):
                verify_global(data)

    def test_algebra_and_analytic_bounds(self):
        x, y, z = (((0, a),) for a in range(3))
        self.assertEqual(multiply(x, y), (z, 1j))
        self.assertEqual(multiply(y, x), (z, -1j))
        self.assertEqual(multiply(z, z), ((), 1))
        self.assertEqual(multiply(x, ((1, 1),)), (((0, 0), (1, 1)), 1))
        for L in (4, 6, 8, 10):
            pairs = list(bonds(L))
            self.assertEqual(len({tuple(sorted((i, j))) for i, j, _ in pairs}), 4*L**2)
            self.assertEqual(sum(s for _, _, s in pairs), 2*L**2)
        sx = np.array([[0, 1], [1, 0]]) / 2
        sy = np.array([[0, -1j], [1j, 0]]) / 2
        sz = np.diag([1, -1]) / 2
        squares = []
        for start in (0, 3):
            q2 = np.zeros((128, 128), dtype=complex)
            for s in (sx, sy, sz):
                q = sum(np.kron(np.kron(np.eye(2**i), s), np.eye(2**(6-i)))
                        for i in range(start, start+4))
                q2 += q @ q
            squares.append(q2)
        self.assertAlmostEqual(np.linalg.eigvalsh(squares[0])[0] / 4 - .75, -.75)
        self.assertAlmostEqual(np.linalg.eigvalsh(sum(squares))[0] / 8 - .75, -.625)

    def test_ed_and_physical_moments(self):
        h, states = ed_matrix()
        rotated, _ = ed_matrix(marshall=True)
        signs = np.prod([1 - 2*((states >> i) & 1) for i in range(16) if (i//4+i%4)%2], axis=0)
        self.assertEqual((rotated - h.multiply(signs[:, None]).multiply(signs)).nnz, 0)
        energies, vectors = eigsh(h, k=1, which="SA", tol=1e-13)
        self.assertAlmostEqual(energies[0]/16, -0.528620209462177)
        psi = np.zeros(65536)
        psi[states] = vectors[:, 0]
        model = Model(degree=2, stationary=True, stability=True, rdms=["corner"])
        moments = np.array([expectation(w, states, psi) for w in model.index])
        self.assertAlmostEqual(sum(c*moments[j] for j, c in model.objective.items()) / model.denominator,
                               energies[0]/16)
        for row in model.equalities:
            self.assertAlmostEqual(sum(c*moments[j] for j, c in row.items()), 0)
        for n, matrix, scale in model.blocks:
            block = (matrix @ moments[:matrix.shape[1]]).reshape(n, n) / scale
            np.testing.assert_allclose(block, block.T, atol=1e-12)
            self.assertGreaterEqual(np.linalg.eigvalsh(block)[0], -1e-10)
        # Compare local density matrix spectrum against an explicit partial trace.
        tensor = psi.reshape([2]*16).transpose([15-i for i in (0,1,4,5,6,9,10,2,3,7,8,11,12,13,14,15)])
        a = tensor.reshape(128, -1)
        spectra = [np.linalg.eigvalsh((m @ moments[:m.shape[1]]).reshape(n, n) / d)
                   for n,m,d in model.blocks[-3:-1]]
        np.testing.assert_allclose(np.sort(np.concatenate(spectra)), np.linalg.eigvalsh(a @ a.T), atol=1e-10)
        adapted = Model(degree=2, basis="su2", patch="3x3", radius=2)
        physical = np.array([expectation(w, states, psi) for w in adapted.index])
        for row in adapted.equalities:
            self.assertAlmostEqual(sum(c*physical[j] for j, c in row.items()), 0)
        for n, matrix, scale in adapted.blocks:
            block = (matrix @ physical[:matrix.shape[1]]).reshape(n, n) / scale
            self.assertGreaterEqual(np.linalg.eigvalsh(block)[0], -1e-10)

    def test_hierarchy_and_replay(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            previous = -1
            for config in ({}, {"degree": 2}, {"degree": 2, "rdms": ["2x3"], "stability": True,
                                               "stationary": True}):
                result = solve(config, path, tol=1e-6, solver="SCS")
                self.assertGreaterEqual(result["primal"], previous-1e-5)
                previous = result["primal"]
                certificate = verify(path / "certificate.npz")
                lower = float(Fraction(certificate["exact_lower"]))
                self.assertLessEqual(lower, -0.528620209462177)
                self.assertAlmostEqual(lower, previous, delta=1e-4)
            self.assertGreater(previous, -.625)
            # Replacing the dual by zero must lose the bound, not replay
            # the original solver objective from summary.json.
            with np.load(path / "certificate.npz") as data:
                zero = {k: data[k] if k == "config" else np.zeros_like(data[k]) for k in data.files}
            np.savez(path / "zero.npz", **zero)
            self.assertEqual(Fraction(verify(path / "zero.npz")["exact_lower"]), Fraction(-9, 4))

    def test_batch_means(self):
        with TemporaryDirectory() as tmp:
            summary = Path(tmp) / "summary.json"
            summary.write_text(json.dumps({"system": "j1j2_square_4x4_J1-1_J2-0.5", "steps": 4, "energy": -32}))
            summary.with_name("measurement.csv").write_text("energy\n-31\n-31\n-33\n-33\n")
            result = compare(summary, batch=2)
            self.assertEqual(result["mean"], -.5)
            self.assertAlmostEqual(result["standard_error"], 1 / 64)
            self.assertGreater(result["statistical_upper"], -.5)
            with self.assertRaises(ValueError):
                compare(summary, batch=3)

    def test_guidance_and_settings(self):
        spins = np.array(list(product((-1, 1), repeat=4))).repeat(4, axis=1)
        selected = directions(spins, 4, 2)
        self.assertEqual(len(selected), 2)
        for basis in ("singlet", "exchange", "pauli"):
            model = Model(degree=2, basis=basis, point_group=False, directions=selected)
            self.assertGreater(model.operator_rows, 18)
        with self.assertRaises(ValueError):
            Model(directions=[[[[0, 0], 1]]])
        with self.assertRaises(ValueError):
            Model(L=3)
