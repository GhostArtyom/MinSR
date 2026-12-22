import unittest
from collections import Counter
from itertools import product

import numpy as np

from .operator_links import family, support_links, trace
from .pauli import multiply, representative
from .verify_witness import accumulate


class OperatorLinksTest(unittest.TestCase):
    def test_five_shapes_all_orientations(self):
        seeds = [
            (0, 1, 10, 11),
            (0, 1, 2, 3),
            (0, 1, 2, 11),
            (0, 1, 2, 12),
            (0, 1, 11, 12),
        ]
        words = []
        for seed in seeds:
            for sx, sy, swap in product((1, -1), repeat=3):
                points = [divmod(i, 10)[::swap] for i in seed]
                words.append(
                    [3 * ((sx * x % 10) * 10 + sy * y % 10) for x, y in points]
                )
        links = support_links(dict(L=10, groups=[dict(words=words)]))
        self.assertEqual(len(links), 10)
        for distance, expected in [
            ((0, 1), {"ell+tee", "tee+zigzag"}),
            ((1, 1), {"ell+line", "ell+square", "ell+zigzag"}),
        ]:
            self.assertEqual(
                {k for k, v in links.items() if distance in v["displacements"]},
                expected,
            )

    def test_line_tee(self):
        line = ((0, 2), (1, 2), (2, 1), (3, 0))
        tee = ((0, 2), (1, 0), (2, 2), (11, 1))
        word, phase = multiply(line, tee)
        self.assertEqual(phase, -1)
        self.assertEqual(family(word, 10), "ell")
        self.assertEqual(
            representative(10, word, True), ((0, 0), (1, 0), (2, 1), (12, 1))
        )

    def test_real_space_integer_reference(self):
        rng = np.random.default_rng(125)
        words = [
            [],
            [0],
            [1, 5],
            [0, 3, 6],
            [0, 3, 6, 9],
            [0, 3, 30, 33],
            [0, 3, 6, 33],
        ]
        blocks = [
            {
                k: rng.integers(-5, 6, n).tolist()
                for k, n in (
                    ("wave_re", 100),
                    ("wave_im", 100),
                    ("factor_re", 21),
                    ("factor_im", 21),
                )
            }
            for _ in range(2)
        ]
        group = dict(words=words, blocks=blocks)
        data = dict(groups=[group], L=10, scale=8)
        reference = Counter()
        accumulate(group, 10, reference)
        total = Counter()
        for c in trace(data).values():
            total.update(c)
        for key in reference.keys() | total.keys():
            if len(key) <= 4:
                self.assertAlmostEqual(
                    reference[key] / (100 * 8**4), total[key], places=11
                )
        links = support_links(data)
        self.assertEqual(links["line+tee"]["displacements"], [(1, 2)])
        self.assertEqual(links["line+square"]["max_overlap"], 2)

    def test_wrapped_line(self):
        self.assertEqual(family([(i, 0) for i in [8, 9, 0, 1]], 10), "line")
        with self.assertRaises(ValueError):
            family([(i, 0) for i in [0, 1, 20, 21]], 10)
