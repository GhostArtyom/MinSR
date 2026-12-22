"""Enumerate all two/three-site orbits and test their known graph submatrices."""

import argparse
import json
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

import numpy as np

from .adaptive import entry, labels
from .pauli import parity, representative


def orbits(L, k):
    # Translating any one occupied site to zero covers every support.
    supports = {
        representative(L, ((0, 0),) + tuple((s, 0) for s in sites), True)
        for sites in combinations(range(1, L * L), k - 1)
    }
    return sorted(
        {
            representative(L, tuple((i, a) for (i, _), a in zip(s, axes)), True)
            for s in supports
            for axes in product(range(3), repeat=k)
        }
    )


def scan(source):
    L = json.loads((source / "status.json").read_text())["L"]
    known = {
        representative(L, w, True): x
        for w, x in zip(
            labels(source / "coords"), np.load(source / "moments.npy"), strict=True
        )
    }

    @lru_cache(maxsize=150000)
    def value(a, b):
        key, sign = entry(L, a, b)
        return sign * known[key] if key in known else None

    results = []
    for k in (2, 3):
        for w in orbits(L, k):
            if k == 2 and w[1][0] in (1, L + 1):
                continue
            # Use graph rows touching at least one candidate site. Their
            # mutual products are known. Omit rows with unknown cross terms.
            anchors = {()}
            for i, _ in w:
                x, y = divmod(i, L)
                for a in range(3):
                    anchors.add(((i, a),))
                for dx, dy in product(range(-1, 2), repeat=2):
                    if dx == dy == 0:
                        continue
                    j = (x + dx) % L * L + (y + dy) % L
                    for a, b in product(range(3), repeat=2):
                        anchors.add(tuple(sorted(((i, a), (j, b)))))
            rows = [w] + [
                a
                for a in sorted(anchors)
                if parity(a) ^ parity(w) in (0, 7) and value(a, w) is not None
            ]
            mat = np.array([[value(a, b) for a in rows] for b in rows], float)
            results.append(
                dict(word=w, rows=len(rows), minimum=np.linalg.eigvalsh(mat)[0])
            )
    return sorted(results, key=lambda item: item["minimum"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    print(json.dumps(scan(p.parse_args().source), allow_nan=False))
