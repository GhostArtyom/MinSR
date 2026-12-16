"""Periodic square lattice and a small-system reference independent of the SDP."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh


def site(L, x, y):
    return (x % L) * L + y % L


def bonds(L):
    if L < 4 or L % 2:
        raise ValueError("Expected an even periodic square of side at least 4")
    for i in range(L * L):
        x, y = divmod(i, L)
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
            yield i, site(L, x + dx, y + dy), int(dx != 0 and dy != 0)


def ed_matrix(L=4, couplings=(1, 0.5), marshall=False):
    # SU(2) and even N ensure that every multiplet contains an Sz=0 state.
    if L != 4:
        raise ValueError("ED is restricted to L=4")
    states = np.array([i for i in range(1 << 16) if i.bit_count() == 8])
    diagonal = np.zeros(len(states))
    rows, cols, values = [], [], []
    for i, j, shell in bonds(L):
        weight = couplings[shell]
        opposite = ((states >> i) ^ (states >> j)) & 1
        diagonal += weight * (1 - 2 * opposite) / 4
        row = np.flatnonzero(opposite)
        rows.append(row)
        cols.append(np.searchsorted(states, states[row] ^ (1 << i) ^ (1 << j)))
        values.append(np.full(len(row), weight / 2 * (-1 if marshall and not shell else 1)))
    matrix = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols)))).tocsr()
    matrix.setdiag(diagonal)
    return matrix, states


def ed_energy(**kwargs):
    matrix, _ = ed_matrix(**kwargs)
    return eigsh(matrix, k=1, which="SA", return_eigenvectors=False, tol=1e-12)[0] / 16
