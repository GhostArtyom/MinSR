"""Rank Pauli row orbits by diagonal weights of separating Gram matrices."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .screen import labels, margin, patches, representative


def rank(src, sector):
    L = 10
    known = {
        representative(L, w, True): v
        for w, v in zip(
            labels(src / "coords"), np.load(src / "moments.npy"), strict=True
        )
    }
    scores = Counter()
    for rows in patches(L, 48, 42, sector):
        weights = []
        t, _ = margin(L, rows, known, weights)
        if t >= -1e-6:
            continue
        for w, q in zip(rows, weights, strict=True):
            if len(w) < 2:
                continue
            key = representative(L, w, True)
            if len(w) == 2 and key[1][0] in (1, 11):
                continue
            scores[key] += -t * max(0, q)
    return scores.most_common()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("sector")
    args = p.parse_args()
    print(json.dumps(rank(args.source, args.sector)))
