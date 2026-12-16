"""Hermitian Pauli strings as sorted (site, axis) pairs; axes X,Y,Z = 0,1,2."""

from functools import lru_cache
from itertools import product


def multiply(left, right):
    axes = dict(left)
    phase = 1
    for i, b in right:
        a = axes.pop(i, None)
        if a is None:
            axes[i] = b
        elif a != b:
            phase *= 1j if (b - a) % 3 == 1 else -1j
            axes[i] = 3 - a - b
    return tuple(sorted(axes.items())), phase


def parity(word):
    mask = 0
    for _, axis in word:
        mask ^= 1 << axis
    return mask


@lru_cache(maxsize=150_000)
def representative(L, word, point_group):
    # Translation puts one occupied site at the origin. Relabel spin axes
    # by first appearance: this is the least of the six permutations.
    if not word:
        return ()
    points = [(*divmod(i, L), a) for i, a in word]
    best = None
    transforms = product((1, -1), (1, -1), (False, True)) if point_group else [(1, 1, False)]
    for sx, sy, swap in transforms:
        for u, v, _ in points:
            coords = []
            for x, y, axis in points:
                dx, dy = sx * (x - u) % L, sy * (y - v) % L
                coords.append((dy * L + dx if swap else dx * L + dy, axis))
            labels = {}
            candidate = tuple((i, labels.setdefault(a, len(labels))) for i, a in sorted(coords))
            if best is None or candidate < best:
                best = candidate
    return best
