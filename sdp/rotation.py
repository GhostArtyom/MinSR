"""Infinitesimal rotations on Pauli words, modulo lattice and axis permutations."""

from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations

from .pauli import representative


def in_patch(L, word):
    for coord in zip(*(divmod(i, L) for i, _ in word)):
        if not any(all((x-base) % L < 3 for x in coord) for base in coord):
            return False
    return True


@lru_cache(maxsize=8192)
def angular_laplacian(L, word):
    """Sum of [S_a,[S_a,P]]: spin-one Casimirs plus twice swap minus contraction."""
    terms = defaultdict(int)
    terms[word] = 2*len(word)
    for i, j in combinations(range(len(word)), 2):
        p, a = word[i]
        q, b = word[j]
        w = list(word)
        w[i], w[j] = (p, b), (q, a)
        terms[representative(L, tuple(w), True)] += 2
        if a == b:
            for c in range(3):
                w[i], w[j] = (p, c), (q, c)
                terms[representative(L, tuple(w), True)] -= 2
    return tuple((w, c) for w, c in terms.items() if c)


def rotation_penalty(L, residual):
    """Exact SU(2) projection before taking the coefficient one-norm.

    Only local terms are averaged. This preserves their expectations on a
    rotationally averaged ground state. No floating-point nullspace is used.
    """
    local = {w: int(v) for w, v in residual.items() if v and in_patch(L, w)}
    other = sum(abs(v) for w, v in residual.items() if w not in local)
    denominator = 1
    for j in range(1, max(map(len, local), default=0)+1):
        eigenvalue = j*(j+1)
        updated = defaultdict(int)
        for w, v in local.items():
            updated[w] += eigenvalue*v
            for key, c in angular_laplacian(L, w):
                updated[key] -= c*v
        local = updated
        denominator *= eigenvalue
    return other + Fraction(sum(map(abs, local.values())), denominator)
