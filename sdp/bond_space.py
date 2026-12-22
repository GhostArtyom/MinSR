"""Fixed three-site operator spaces on paths of the J1-J2 graph (L=10)."""

import argparse
import json
import subprocess
import tomllib
from itertools import combinations, product
from pathlib import Path

import numpy as np

from . import global_spin, pair_reduce
from .joint import read_matrix, write_matrix
from .pauli import representative
from .solver_log import log


def supports(family):
    # J1-J1, J1-J2, J2-J2, or their union. Count a triangle only once.
    neighbors = [
        (10 * (x % 10) + y % 10, abs(x) + abs(y))
        for x, y in product((-1, 0, 1), repeat=2)
        if x or y
    ]
    return sorted(
        {
            tuple(i for i, _ in representative(10, ((0, 0), (a, 0), (b, 0)), True))
            for (a, p), (b, q) in combinations(neighbors, 2)
            if family == "all" or family == "".join(map(str, sorted((p, q))))
        }
    )


def basis(family):
    # Five set partitions of three axes, completed by all axis permutations in Julia.
    rows = ["interaction"]
    for sites in supports(family):
        for axes in [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, 2)]:
            rows.append(",".join(str(3 * i + a) for i, a in zip(sites, axes)))
    return ":".join(rows)


def prepare(root, family):
    root.mkdir()
    base = root / "base"
    base.mkdir()
    julia = ["julia", "--startup-file=no", "--project=sdp/julia"]
    log(f"Family {family}, support representatives {supports(family)}")
    subprocess.run(
        [
            *julia,
            "sdp/julia/fourier_exchange.jl",
            "build-joint",
            "10",
            "baseline",
            str(base),
            basis(family),
        ],
        check=True,
    )
    reduced = root / "reduced"
    pair_reduce.prepare(base, reduced)
    subprocess.run([*julia, "sdp/julia/spin_project.jl", str(reduced)], check=True)
    global_spin.split(reduced, root / "full")


def spin_labels(root, model):
    labels = []
    with (root / "reduced/spin.bin").open("rb") as stream:
        for b, n in enumerate(model["original_blocks"]):
            for j in range(b // 21, 5, 2):
                m = int(np.fromfile(stream, np.int64, 1).item())
                stream.seek(8 * m * n, 1)
                if m:
                    labels.append((b, j, m))
    if [n for _, _, n in labels] != model["blocks"]:
        raise ValueError("Invalid spin decomposition")
    return labels


def restrict(root, mode):
    # The full SU(2) decomposition of three vectors contains one scalar
    # (chirality), three vectors (S_i B_jk and cyclic permutations), two
    # rank-two tensors and one rank-three tensor. Keep lower degrees intact.
    spins = {
        "graph": (),
        "scalar": (0,),
        "vector": (1,),
        "both": (0, 1),
        "full": (0, 1, 2, 3),
    }[mode]
    src = root / "full"
    dst = root / mode
    text = (src / "model.toml").read_text()
    model = tomllib.loads(text)
    masks = []
    maps = {}
    sizes = []
    count = model["moments"] + 1
    with np.load(src / "lift.npz") as lifts:
        for j, (b, spin, m) in enumerate(spin_labels(root, model)):
            u = lifts[f"{b}_{j}"]
            extended = model['basis'] in ('oit-products', 'oit-comm')
            if extended:
                start = (256 if b == 0 else 255) if b < 21 else 231
            else:
                start = (13 if b == 0 else 12) if b < 21 else 9
            weight = (u[:, start:] ** 2).sum(axis=1)
            if not np.allclose(weight, np.round(weight), rtol=0, atol=1e-8):
                raise ValueError("Mixed degree in projected spin basis")
            keep = np.flatnonzero((weight < 0.5) | (spin in spins))
            if extended and spin in spins:
                # Four zigzag placements x 3 scalars, or 14 path placements x 3 vectors.
                expected = 12 if mode == 'scalar' else 42
                if np.count_nonzero(weight > 0.5) != expected:
                    raise ValueError('Unexpected projected dimension')
            masks.append(keep)
            if len(keep):
                maps[f"{b}_{len(sizes)}"] = u[keep]
                sizes.append(len(keep))
    if mode == "full":
        return
    dst.mkdir()
    active = np.zeros(count, bool)
    active[0] = True

    # Drop only zero columns, not linear combinations; verification lifts
    # the restricted Gram matrices into the full Pauli basis.
    def blocks(stream):
        for n, ix in zip(model["blocks"], masks, strict=True):
            a = read_matrix(stream, n, count)
            if len(ix):
                yield a[(n * ix[:, None] + ix).ravel(), :].tocsc()

    with (
        (src / "coefficients.bin").open("rb") as f,
        (dst / "coefficients.bin").open("xb") as g,
    ):
        rhs = np.fromfile(f, float, count - 1)
        for a in blocks(f):
            active |= np.diff(a.indptr) > 0
        if np.any(rhs[~active[1:]]):
            raise ValueError("Lost energy term")
        rhs[active[1:]].tofile(g)
        f.seek(rhs.nbytes)
        for a in blocks(f):
            write_matrix(g, a[:, active])
    lines = (src / "words.txt").read_text().splitlines()
    (dst / "words.txt").write_text(
        "".join(line + "\n" for line, ok in zip(lines, active, strict=True) if ok)
    )
    np.savez(dst / "lift.npz", **maps)
    model.update(blocks=sizes, moments=int(active.sum() - 1), space=mode)
    (dst / "model.toml").write_text(
        "".join(f"{k} = {json.dumps(v)}\n" for k, v in model.items())
    )
    log(
        f"{mode}: {len(sizes)} blocks, largest {max(sizes)}, moments={active.sum() - 1}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("family", choices=["11", "12", "22", "all"])
    args = parser.parse_args()
    prepare(args.root, args.family)
    for mode in ["graph", "scalar", "vector", "both"]:
        restrict(args.root, mode)
    log("PREPARED")
