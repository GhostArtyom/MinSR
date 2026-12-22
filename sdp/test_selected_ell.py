import json
import tomllib
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .selected_ell import attach, candidates, product_terms
from .verify_witness import accumulate
from .pair_reduce import expand


class SelectedEllTest(unittest.TestCase):
    def test_cross_terms(self):
        rows = list(candidates())
        ell = rows[0]
        self.assertEqual(product_terms(ell, ell), {(): 1})
        self.assertIn(
            {((0, 0), (1, 0)): 1}, [product_terms(ell, w) for w in rows if len(w) == 4]
        )
        self.assertIn(
            {((0, 0), (11, 0)): 1}, [product_terms(ell, w) for w in rows if len(w) == 4]
        )

    def test_added_block_matches_integer_expansion(self):
        rows = list(candidates())[:65]
        n = len(rows)
        scale = 2**20
        f = np.random.default_rng(8).integers(-8, 9, (n, n))
        q = f @ f.T
        expected = Counter()
        for i, w in enumerate(rows):
            for j, v in enumerate(rows):
                for k, a in product_terms(w, v).items():
                    expected[k] += int(a) * int(q[i, j])
        with TemporaryDirectory() as temp:
            out = Path(temp)
            (out / "selected.json").write_text(json.dumps(rows))
            (out / "witness.toml").write_text(
                f"L=10\nscale={scale}\n[[groups]]\n[[groups]]\n"
            )
            np.save(
                out / "selected.npy",
                np.array([1j ** (len(w) % 2) for w in rows])[:, None] * f,
            )
            attach(out)
            with self.assertRaises(ValueError):
                attach(out)
            group = tomllib.loads((out / "witness.toml").read_text())["groups"][-1]
            raw = Counter()
            accumulate(group, 10, raw)
            actual = Counter()
            for key, value in raw.items():
                for k in expand(10, key):
                    actual[k] += value
            self.assertEqual(
                actual, Counter({k: v * 100 * scale**4 for k, v in expected.items()})
            )
