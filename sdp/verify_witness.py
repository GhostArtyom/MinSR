"""Replay a square-lattice J1=1, J2=1/2 SOS with exact real-space arithmetic."""

import argparse
import json
import tomllib
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from .basis import region
from .pauli import multiply, parity, representative


def integers(values):
    if not isinstance(values, list) or not all(type(x) is int for x in values):
        raise ValueError("expected a vector of integers")
    return np.array(values, dtype=object)


def overlaps(block, size, L, pairs):
    # Integer real and imaginary parts of B* B^T (conjugate the first row).
    a, b = (integers(block[f"factor_{part}"]) for part in ("re", "im"))
    if not len(a) or a.shape != b.shape:
        raise ValueError("inconsistent factor lengths")
    a, b = (v.reshape(size, -1, order="F") for v in (a, b))
    cross = a @ b.T
    real = (a @ a.T + b @ b.T)[pairs]
    imag = (cross - cross.T)[pairs]
    u, v = (integers(block[f"wave_{part}"]).reshape(L, L) for part in ("re", "im"))
    for x, y in np.ndindex(L, L):
        s, t = (np.roll(w, (-x, -y), axis=(0, 1)) for w in (u, v))
        wr = (u * s + v * t).sum()
        wi = (u * t - v * s).sum()
        yield real * wr - imag * wi, real * wi + imag * wr


def accumulate(group, L, coefficients, *, observe=None):
    words = []
    for codes in group["words"]:
        word = tuple(divmod(p, 3) for p in integers(codes))
        sites = {i for i, _ in word}
        if len(sites) != len(word) or any(not 0 <= i < L * L for i in sites):
            raise ValueError("invalid Pauli support")
        words.append(word)
    if not words or not group["blocks"]:
        raise ValueError("empty group")
    pairs = np.triu_indices(len(words))
    indices = list(zip(*[p.tolist() for p in pairs]))
    blocks = [overlaps(block, len(words), L, pairs) for block in group["blocks"]]
    for (x, y), parts in zip(np.ndindex(L, L), zip(*blocks, strict=True), strict=True):
        re, im = (sum(vectors) for vectors in zip(*parts))
        translation = [((i // L + x) % L) * L + (i % L + y) % L for i in range(L * L)]
        shifted = [tuple((translation[i], a) for i, a in w) for w in words]
        for (i, j), r, s in zip(indices, re, im):
            if not r and not s:
                continue
            word, phase = multiply(words[i], shifted[j])
            # Time reversal and pi rotations annihilate odd axis counts.
            if parity(word):
                continue
            value = int(phase.real) * r - int(phase.imag) * s
            if value:
                key = representative(L, word, True)
                contribution = value if i == j else 2 * value
                coefficients[key] += contribution
                if observe is not None:
                    observe(words[i], shifted[j], key, contribution)


def accumulate_rdm(blocks, L, scale, coefficients, name):
    """Expand a local positive operator by recursive Pauli traces."""
    if name not in ('2x2','2x3','corner','2x4','notch','disjoint','3x3'):
        raise ValueError('Unknown local region')
    sites = region(L, name)
    dim = 1 << len(sites)
    if len(blocks) != 2:
        raise ValueError("expected even and odd local factors")
    gram = np.zeros((dim, dim), dtype=object)
    for p, values in enumerate(blocks):
        factor = integers(values).reshape(dim//2, dim//2, order="F")
        states = [i for i in range(dim) if i.bit_count() % 2 == p]
        gram[np.ix_(states, states)] = factor @ factor.T

    # The solver uses dim * rho, so the Pauli expansion's 1/dim cancels.
    # The factors have denominator scale, not scale^2 as for Fourier rows.
    def trace(matrix, depth, word, ny):
        if depth == len(sites):
            if not parity(word) and matrix[0, 0]:
                value = (-1)**(ny // 2) * matrix[0, 0] * L**2 * scale**2
                coefficients[representative(L, word, True)] += value
            return
        a, b = matrix[::2, ::2], matrix[::2, 1::2]
        c, d = matrix[1::2, ::2], matrix[1::2, 1::2]
        trace(a + d, depth + 1, word, ny)
        # Tr(Y M) = i (M01 - M10); defer the powers of i to the leaves.
        for axis, reduced in enumerate((b + c, b - c, a - d)):
            trace(reduced, depth + 1, word + ((sites[depth], axis),), ny + (axis == 1))

    trace(gram, 0, (), 0)


def expansion(data):
    L, scale = data["L"], data["scale"]
    if type(L) is not int or L < 3 or type(scale) is not int or scale <= 0:
        raise ValueError("invalid lattice or scale")
    # A_l = sum_{i,t} p_t B_il P_{i+t} / (sqrt(N) scale^2).
    # Work in units of 1/(4 N scale^4) to keep both bond weights integral.
    unit = L * L * scale**4
    coeff = defaultdict(int)
    for group in data["groups"]:
        accumulate(group, L, coeff)
    if "region" in data or "rdm" in data:
        accumulate_rdm(data["rdm"], L, scale, coeff, data["region"])
    elif "corner" in data:
        accumulate_rdm(data["corner"], L, scale, coeff, "corner")
    constant = Fraction(-coeff.pop((), 0), unit)
    residual = {k: -4 * v for k, v in coeff.items()}
    for site, weight in ((1, 6), (L + 1, 3)):
        key = representative(L, ((0, 0), (site, 0)), True)
        residual[key] = residual.get(key, 0) + weight * unit
    return constant, residual, 4*unit


def verify(data):
    constant, residual, denominator = expansion(data)
    if data.get('su2_local') is True:
        from .rotation import rotation_penalty

        penalty = rotation_penalty(data['L'], residual) / denominator
    else:
        penalty = Fraction(sum(map(abs, residual.values())), denominator)
    return constant - penalty, penalty


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("witness", type=Path)
    args = parser.parse_args()
    with args.witness.open("rb") as stream:
        data = tomllib.load(stream)
    bound, penalty = verify(data)
    print(json.dumps({"L": data["L"], "lower_exact": str(bound), "lower_approx": float(bound),
                      "residual_l1_exact": str(penalty), "residual_l1_approx": float(penalty)}, indent=2))
