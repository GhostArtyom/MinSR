"""Ground-state identities for finite periodic squares."""

from collections import defaultdict

from .basis import exchange, region
from .lattice import bonds
from .pauli import multiply


def commutator(L, weights, operator):
    result = defaultdict(complex)
    for i, j, shell in bonds(L):
        for a in range(3):
            term = ((i, a), (j, a))
            for word, c in operator.items():
                reduced, phase = multiply(term, word)
                if phase.imag:
                    result[reduced] += 2 * weights[shell] * phase * c
    return {w: c for w, c in result.items() if c}


def ground_blocks(model, stationary, stability):
    L = model.L
    if stationary:
        # XYZ triples survive the spin selection rules after commuting with H.
        for k in range(2, L * L):
            op = {((0, 0), (1, 1), (k, 2)): -1j}
            model.equality(commutator(L, model.weights, op))
    if stability:
        square = region(L, "2x2")
        local = [{((i, 2),): 1} for i in region(L, "3x3")]
        local += [exchange((i, j)) for i, j, shell in bonds(L)
                  if not shell and i in square and j in square]
        # Plaquette totals are already linear combinations of the site rows.
        rhs = [commutator(L, model.weights, a) for a in local]
        model.gram(local, rhs)
