"""Checks for the numerical refinement and exact bound selection."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse

from .certify import certify, select_result
from .refine_sparse import correct, projected


class Refinement(unittest.TestCase):
    def test_null_damping_is_self_adjoint(self):
        a = np.array([[1.0, 2.0], [2.0, 3.0]])
        b = np.diag([2.0, 3.0])
        n = np.array([[0.0], [1.0]])
        np.testing.assert_allclose(projected(a, n), [[1, 2], [2, 0.6]])
        self.assertAlmostEqual(np.sum(a * projected(b, n)), np.sum(projected(a, n) * b))

    def test_symmetric_coefficients(self):
        # Tr(Q) is the cost and 2 Q_12 is the coefficient to match.
        block = sparse.csr_matrix([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
        (q,) = correct([block], [np.eye(2)], np.array([0.0, 1.0]), steps=2)
        np.testing.assert_allclose(q, [[1, 0.5], [0.5, 1]])
        self.assertGreaterEqual(np.linalg.eigvalsh(q).min(), 0)

    def test_select_exact_and_round_down(self):
        with TemporaryDirectory() as name:
            src = Path(name)
            out = src / "result"
            out.mkdir()
            for d, val in [
                (src, "-1/2"),
                (out, "-500000000000000001/1000000000000000000"),
            ]:
                (d / "verified.json").write_text(
                    json.dumps(dict(L=6, shape=[3, 4], lower_exact=val))
                )
            self.assertEqual(select_result(src, out, 6), src / "verified.json")
            (src / "verified.json").unlink()
            self.assertEqual(select_result(src, out, 6), out / "verified.json")
            self.assertEqual(
                json.loads((out / "certified.json").read_text())["certified_floor_8"],
                "-0.50000001",
            )
            with self.assertRaises(ValueError):
                select_result(src, out, 8)

    def test_reject_extra_constraints(self):
        with TemporaryDirectory() as name:
            src = Path(name)
            (src / "coords").mkdir()
            for d in (src, src / "coords"):
                (d / "model.toml").write_text('L=10\nvariant="baseline"\n')
            (src / "local.json").write_text('{"shape":[3,4]}')
            for file, data in [
                ("selected.json", "[]"),
                ("status.json", '{"line_ablation":"hv"}'),
            ]:
                (src / file).write_text(data)
                with self.assertRaisesRegex(ValueError, "unmodified"):
                    certify(src, src / "out")
                (src / file).unlink()
