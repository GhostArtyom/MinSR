"""Rebuild a rational lower bound without relying on solver status or tolerances."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from .moment import Model

SCALE = 1 << 26


def save(path, config, duals, multipliers):
    # Only the integer factors are trusted, not the precision of eigh.
    factors = {}
    for i, z in enumerate(duals):
        w, v = np.linalg.eigh((z + z.T) / 2)
        root = v * np.sqrt(np.maximum(w, 0))
        factors[f"F{i}"] = np.rint(root * SCALE).astype(np.int64)
    np.savez_compressed(path, config=json.dumps(config),
                        equality=np.rint(np.asarray(multipliers) * SCALE).astype(np.int64), **factors)


def verify(path):
    with np.load(path, allow_pickle=False) as data:
        config = json.loads(str(data["config"]))
        model = Model(**config)
        residual = [Fraction(0)] * len(model.index)
        for col, weight in model.objective.items():
            residual[col] = Fraction(weight, model.denominator)
        for i, (n, matrix, divisor) in enumerate(model.blocks):
            factor = data[f"F{i}"]
            if factor.shape != (n, n) or factor.dtype != np.int64:
                raise ValueError("Invalid certificate factor")
            # Python integers avoid overflow in both products and reductions.
            f = factor.astype(object)
            gram = (f @ f.T).ravel()
            columns = matrix.tocsc()
            for j, (start, end) in enumerate(zip(columns.indptr, columns.indptr[1:])):
                if start != end:
                    value = gram[columns.indices[start:end]] @ columns.data[start:end].astype(object)
                    residual[j] -= Fraction(value, divisor * SCALE**2)
        for row, mu in zip(model.equalities, data["equality"], strict=True):
            for j, coeff in row.items():
                residual[j] += Fraction(int(mu) * coeff, SCALE)
    # Each non-identity Pauli expectation lies in [-1,1], independently
    # of whether that box constraint was explicitly imposed in the SDP.
    penalty = sum(map(abs, residual[1:]), Fraction(0))
    lower = residual[0] - penalty
    return {"config": config, "exact_lower": str(lower), "residual_l1": float(penalty),
            "lower_spin_per_site": float(lower), "lower_pauli_total": float(4 * model.L**2 * lower)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("certificate", type=Path)
    print(json.dumps(verify(parser.parse_args().certificate), indent=2))
