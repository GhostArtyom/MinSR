"""Audit complete four/six-site rotation identities in raw graph moments."""

import argparse
import json
import tomllib
from collections import defaultdict
from pathlib import Path

import numpy as np

from .adaptive import labels
from .direct import embeddings
from .pair_reduce import expand
from .pauli import representative


def audit(source, threshold=1e-5):
    model = tomllib.loads((source / "coords/model.toml").read_text())
    if model.get("coordinates") or model.get("pair_reduced"):
        raise ValueError("Expected original Pauli coordinates")
    L = model["L"]
    words = labels(source / "coords")
    x = np.load(source / "moments.npy", allow_pickle=False)
    values = {representative(L, w, True): v for w, v in zip(words, x, strict=True)}
    if len(values) != len(words) or values.get(()) != 1 or not np.isfinite(x).all():
        raise ValueError("Invalid moment data")
    groups = defaultdict(list)
    for w, v in values.items():
        if len(w) not in (4, 6):
            continue
        terms = expand(L, w)
        if len(terms) == 1 or not all(t in values for t in terms):
            continue
        sites = tuple(i for i, _ in w)
        location = "inside" if embeddings(sites, L, (3, 4)) else "outside"
        # Symmetry-equivalent contractions still count with multiplicity.
        error = abs(v - sum(values[t] for t in terms))
        groups[f"{len(w)}_{location}"].append((error, w))
    result = {"threshold": threshold}
    for name, rows in sorted(groups.items()):
        error, w = max(rows)
        result[name] = dict(
            checked=len(rows),
            above=sum(int(e > threshold) for e, _ in rows),
            maximum=error,
            word=w,
            lhs=values[w],
            rhs_terms=[values[t] for t in expand(L, w)],
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(json.dumps(audit(parser.parse_args().source), indent=2, allow_nan=False))
