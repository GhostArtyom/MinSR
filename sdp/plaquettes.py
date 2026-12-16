"""Small-cluster check of the plaquette-square argument, not a global SDP."""

from itertools import combinations

import numpy as np


def plaquette_spectrum(origins):
    """Eigenvalues of the sum of Q_p^2 for squares with given lower left corners."""
    cells = [[(x + a, y + b) for a in (0, 1) for b in (0, 1)] for x, y in origins]
    sites = sorted({p for cell in cells for p in cell})
    if not cells or len(sites) > 9:
        raise ValueError("Expected a nonempty cluster of at most 9 sites")
    states = np.arange(1 << len(sites))
    total = np.eye(len(states)) * (3 * len(cells))
    for cell in cells:
        # Q_p^2 = 3 I + 2 sum_{i<j} S_i.S_j, counting shared edges twice.
        for i, j in combinations(map(sites.index, cell), 2):
            opposite = ((states >> i) ^ (states >> j)) & 1
            total[states, states] += 0.5 - opposite
            rows = states[opposite == 1]
            total[rows, rows ^ (1 << i) ^ (1 << j)] += 1
    return np.linalg.eigvalsh(total)


if __name__ == "__main__":
    for origins in ([(0, 0), (1, 0)], [(0, 0), (1, 1)], [(0, 0), (2, 0)],
                    [(0, 0), (1, 0), (2, 0)], [(0, 0), (1, 0), (0, 1), (1, 1)]):
        spectrum = plaquette_spectrum(origins)
        print(f"{origins}: sites={len(spectrum).bit_length()-1}, "
              f"minimum={spectrum[0]:.12f}, e={spectrum[0]/(4*len(origins))-.75:.12f}")
