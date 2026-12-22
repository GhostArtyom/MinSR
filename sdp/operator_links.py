"""Trace low-order Pauli coefficients of a global SOS by input geometry.

Float64 diagnostics only. The integer verification path remains independent.
"""

import argparse
import json
import tomllib
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from .pauli import multiply, parity, representative


def family(word, L):
    if len(word) != 4:
        return str(len(word))
    sites = {divmod(i, L) for i, _ in word}
    dims = sorted(len(set(axis)) for axis in zip(*sites))
    degree = sorted(
        sum(
            ((x + i) % L, (y + j) % L) in sites
            for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1))
        )
        for x, y in sites
    )
    if degree == [1, 1, 1, 3]:
        return "tee"
    if degree == [2, 2, 2, 2]:
        return "square"
    if degree == [1, 1, 2, 2]:
        if dims == [1, 4]:
            return "line"
        straight = max(Counter(axis).most_common(1)[0][1] for axis in zip(*sites))
        return "ell" if straight == 3 else "zigzag"
    raise ValueError(f"Unsupported geometry: {sites}")


def support_links(data):
    """Exhaust translations independently of Gram weights and spin axes."""
    L = data["L"]
    shapes = defaultdict(set)
    for group in data["groups"]:
        for codes in group["words"]:
            if len(codes) != 4:
                continue
            w = tuple(divmod(p, 3) for p in codes)
            shapes[family(w, L)].add(frozenset(i for i, _ in w))
    result = {}
    for a, b in combinations(sorted(shapes), 2):
        shared = 0
        distances = set()
        for left in shapes[a]:
            for right in shapes[b]:
                for x, y in np.ndindex(L, L):
                    shifted = {((i // L + x) % L) * L + (i % L + y) % L for i in right}
                    shared = max(shared, len(left & shifted))
                    if left == shifted:
                        raise ValueError("Distinct shapes should not be translates")
                    if len(left ^ shifted) == 2:
                        i, j = left ^ shifted
                        dx, dy = abs(i // L - j // L), abs(i % L - j % L)
                        distances.add(tuple(sorted((min(dx, L - dx), min(dy, L - dy)))))
        result[a + "+" + b] = dict(max_overlap=shared, displacements=sorted(distances))
    return result


def kernels(group, L, scale):
    """Sum Fourier factors for each relative shift as in verify_witness.overlaps."""
    n = len(group["words"])
    pairs = np.triu_indices(n)
    weights, grams = [], []
    for block in group["blocks"]:

        def complex_array(key):
            return (
                np.asarray(block[key + "_re"], float)
                + 1j * np.asarray(block[key + "_im"], float)
            ) / scale

        a = complex_array("factor").reshape(n, -1, order="F")
        grams.append((a.conj() @ a.T)[pairs])
        wave = complex_array("wave").reshape(L, L)
        weights.append(np.fft.ifft2(abs(np.fft.fft2(wave)) ** 2).ravel() / L**2)
    return pairs, np.asarray(weights).T @ np.asarray(grams)


def trace(data):
    L = data["L"]
    parts = defaultdict(Counter)
    for group in data["groups"]:
        words = [tuple(divmod(p, 3) for p in codes) for codes in group["words"]]
        labels = [family(w, L) for w in words]
        (left, right), values = kernels(group, L, data["scale"])
        # At least the symmetric difference of supports survives multiplication.
        support = np.zeros((len(words), L, L), dtype=np.int8)
        for i, w in enumerate(words):
            for site, _ in w:
                support[i, site // L, site % L] = 1
        flat = support.reshape(len(words), -1)
        sizes = flat.sum(axis=1)
        for t, (x, y) in enumerate(np.ndindex(L, L)):
            moved = np.roll(support, (x, y), axis=(1, 2)).reshape(flat.shape)
            overlap = (flat @ moved.T)[left, right]
            keep = sizes[left] + sizes[right] - 2 * overlap <= 4
            shifted = [
                tuple((((i // L + x) % L) * L + (i % L + y) % L, a) for i, a in w)
                for w in words
            ]
            for k in np.flatnonzero(keep & (values[t] != 0)):
                i, j = left[k], right[k]
                w, phase = multiply(words[i], shifted[j])
                if len(w) > 4 or parity(w):
                    continue
                v = (values[t, k] * phase).real * (1 if i == j else 2)
                if v:
                    pair = "+".join(sorted((labels[i], labels[j])))
                    parts[pair][representative(L, w, True)] += float(v)
    return parts


def report(parts, L):
    nn, nnn = [representative(L, ((0, 0), (j, 0)), True) for j in (1, L + 1)]

    def summary(c):
        return dict(
            constant=c[()],
            nn=c[nn],
            nnn=c[nnn],
            four_l1=sum(abs(v) for k, v in c.items() if len(k) == 4),
        )

    total = Counter()
    for c in parts.values():
        total.update(c)
    result = {}
    for name, c in sorted(parts.items()):
        top = sorted((w for w in c if len(w) == 4), key=lambda w: -abs(c[w]))[:5]
        result[name] = dict(
            **summary(c),
            top=[
                dict(
                    word=[[i // L, i % L, "XYZ"[a]] for i, a in w],
                    contributions={p: d[w] for p, d in parts.items() if d[w]},
                    global_sum=total[w],
                )
                for w in top
            ],
        )
    return dict(global_sos=summary(total), pairs=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    data = tomllib.loads((parser.parse_args().source / "witness.toml").read_text())
    result = report(trace(data), data["L"])
    result["supports"] = support_links(data)
    print(json.dumps(result, indent=2, allow_nan=False))
