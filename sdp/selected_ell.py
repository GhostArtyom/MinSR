"""Real-space L-shaped extension of the 10x10 square + line + T relaxation."""

import argparse
import json
from collections import Counter
from itertools import permutations, product
from pathlib import Path

import numpy as np
from scipy import sparse

from .pair_reduce import expand
from .pauli import multiply, parity, representative
from .solver_log import log


def candidates():
    # The selected orbit is XXYY on D,C,B,F, or YYXX on F,B,C,D.
    # Center B at the origin. All rows have even parity or XYZ parity.
    for a, b in permutations(range(3), 2):
        yield ((0, b), (1, a), (2, a), (10, b))
    yield ()
    for sites in [(0, 1, 2, 3), (0, 1, 10, 11), (0, 1, 2, 11), (0, 1, 2, 9)]:
        for a, b in permutations(range(3), 2):
            yield tuple(sorted(zip(sites, (a, b, b, a))))
    # Adjacent triangles and triples straddling the 3x4 patch boundary.
    for support in [
        (0, 1, 2),
        (0, 1, 10),
        (0, 9, 1),
        (0, 10, 90),
        (1, 2, 3),
        (0, 9, 10),
        (0, 1, 90),
    ]:
        for axes in permutations(range(3)):
            yield tuple(sorted(zip(support, axes)))
    for x, y in sorted(product(range(-3, 4), repeat=2), key=lambda p: sum(map(abs, p))):
        if x == y == 0 or abs(x) + abs(y) > 3:
            continue
        for a in range(3):
            yield ((0, a), (x % 10 * 10 + y % 10, a))
    for i, j in [(x * 10 + y, x * 10 + y + 1) for x in (3, 5, 8) for y in (0, 1)]:
        for a in range(3):
            yield ((i, a), (j, a))


def product_terms(left, right):
    word, phase = multiply(left, right)
    if parity(word):
        return Counter()
    if len(word) > 6:
        return None
    phase *= 1j ** ((len(right) % 2) - (len(left) % 2))
    assert phase.imag == 0
    return Counter(
        {
            w: phase.real * n
            for w, n in Counter(expand(10, representative(10, word, True))).items()
        }
    )


def assemble(words):
    ids = {representative(10, w, True): i for i, w in enumerate(words) if len(w) <= 6}
    rows = []
    entries = []
    for w in candidates():
        if w in rows:
            continue
        products = [product_terms(w, v) for v in rows + [w]]
        if any(c is None or not c.keys() <= ids.keys() for c in products):
            continue
        i = len(rows)
        rows.append(w)
        for j, c in enumerate(products):
            entries.extend((i, j, ids[k], v) for k, v in c.items())
    if len(rows) < 7 or rows[:6] != list(candidates())[:6]:
        raise ValueError("Selected orbit missing")
    n = len(rows)
    i, j, k, v = map(np.asarray, zip(*entries))
    return rows, sparse.csc_matrix((v, (i * n + j, k)), shape=(n * n, len(words)))


def append_block(task, src, words, out):
    rows, b = assemble(words)
    n = len(rows)
    transform = sparse.load_npz(src / "coordinates.npz")
    matrix = (b @ transform).tocsc()
    matrix.eliminate_zeros()
    index = task.getnumbarvar()
    task.appendbarvars([n])
    for col in np.flatnonzero(np.diff(matrix.indptr)):
        sl = slice(matrix.indptr[col], matrix.indptr[col + 1])
        i, j = divmod(matrix.indices[sl], n)
        sym = task.appendsparsesymmat(n, i, j, matrix.data[sl])
        if col:
            task.putbaraij(int(col) - 1, index, [sym], [1.0])
        else:
            task.putbarcj(index, [sym], [1.0])
    (out / "selected.json").write_text(json.dumps(rows))
    log(
        f"L block: rows={n}, degrees={Counter(map(len, rows))}, coordinates={np.count_nonzero(np.diff(matrix.indptr))}"
    )
    return rows


def save_factor(task, sol, rows, out):
    n = len(rows)
    packed = np.empty(n * (n + 1) // 2)
    task.getbarxj(sol, task.getnumbarvar() - 1, packed)
    q = np.zeros((n, n))
    q[np.triu_indices(n)] = packed
    d, u = np.linalg.eigh(q, UPLO="U")
    root = u * np.sqrt(np.maximum(d, 0))
    root = np.asarray([1j ** (len(w) % 2) for w in rows])[:, None] * root
    np.save(out / "selected.npy", root)
    log(
        f"L block: trace={d.sum()}, min_eig={d[0]}, selected_trace={np.trace(q[:6, :6])}"
    )


def attach(out):
    import tomllib

    rows = json.loads((out / "selected.json").read_text())
    root = np.load(out / "selected.npy", allow_pickle=False)
    witness = out / "witness.toml"
    data = tomllib.loads(witness.read_text())
    if (
        data["L"] != 10
        or len(data["groups"]) != 2
        or root.shape != (len(rows), len(rows))
    ):
        raise ValueError("Expected fresh 10x10 Fourier witness")
    scale = data["scale"]
    # One delta wave with amplitude L cancels the exporter's 1/sqrt(N).
    block = {"wave_re": [10 * scale] + [0] * 99, "wave_im": [0] * 100}
    for key, a in [("factor_re", root.real), ("factor_im", root.imag)]:
        if not np.isfinite(a).all() or np.max(abs(a)) * scale >= 2**62:
            raise ValueError("Invalid real-space factor")
        block[key] = np.rint(a.ravel(order="F") * scale).astype(np.int64).tolist()
    with witness.open("a") as f:
        print("\n[[groups]]", file=f)
        print("words =", [[3 * i + a for i, a in w] for w in rows], file=f)
        print("[[groups.blocks]]", file=f)
        for key, value in block.items():
            print(key, "=", value, file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    attach(parser.parse_args().out)
