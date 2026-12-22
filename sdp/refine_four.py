"""Polish the 4x4 Fourier SOS at fixed 3x4 RDM using tangent corrections."""

import argparse
import json
import shutil
import tomllib
from pathlib import Path

import numpy as np
from scipy import sparse, linalg

from .direct import columns, sectors, bond_blocks
from .joint import read_matrix


def polish(source, out, steps=3, *, src=None):
    src = src or source / "coords"
    text = (src / "model.toml").read_text()
    model = tomllib.loads(text)
    local = json.loads((source / "local.json").read_text())
    if (
        model["L"] != 4
        or local["shape"] != [3, 4]
        or model.get("coordinates")
        or model.get("pair_reduced")
    ):
        raise ValueError("Expected original 4x4 model with 3x4 local block")
    out.mkdir()
    words = [
        tuple(divmod(int(p), 3) for p in line.split())
        for line in (src / "words.txt").read_text().splitlines()
    ]
    links, diffs, terms, t = columns(words, 4, (3, 4))
    x = np.asarray(local["x"])
    if json.loads(json.dumps([[words[i] for i in links], diffs])) != [
        local["words"],
        local["differences"],
    ]:
        raise ValueError("Inconsistent local basis")
    maps, factors = [], []
    with (
        (src / "coefficients.bin").open("rb") as f,
        (source / "gram.bin").open("rb") as g,
    ):
        rhs = np.r_[0.0, np.fromfile(f, float, model["moments"])]
        for n in model["blocks"]:
            block = read_matrix(f, n, len(rhs))
            ij = np.arange(n * n).reshape(n, n)
            maps.append(block[np.minimum(ij, ij.T).ravel()].T.tocsr())
            z = np.zeros((n, n))
            z[np.triu_indices(n)] = np.fromfile(g, float, n * (n + 1) // 2)
            d, u = np.linalg.eigh(z, UPLO="U")
            mask = d > 1e-10
            factors.append(u[:, mask] * np.sqrt(d[mask]))
        if f.read(1) or g.read(1):
            raise ValueError("Trailing model data")
    cones = []
    for _, swaps, bases in sectors((3, 4)):
        for u, b in zip(bases, bond_blocks(swaps, bases, terms, t), strict=True):
            n = u.shape[1]
            i, j = np.triu_indices(n)
            b[i != j] /= np.sqrt(2)
            idx = np.zeros((n, n), int)
            idx[i, j] = np.arange(len(i))
            cones.append(b[(idx + idx.T - np.diag(idx.diagonal())).ravel()])
    for step in range(steps + 1):
        error = -rhs.copy()
        error[links] += x[: len(links)]
        for m, a in zip(maps, factors):
            error += m @ (a @ a.T).ravel()
        print(f"{step=} objective={error[0]} L1={sum(abs(error[1:]))}", flush=True)
        if step == steps:
            break
        # d(FF^T) contracted with symmetric coefficient matrices is 2 dF F^T.
        jac = [
            (2 * m[1:] @ sparse.kron(sparse.eye(len(a)), a)).toarray()
            for m, a in zip(maps, factors)
        ]
        shared = np.zeros((len(rhs) - 1, len(x)))
        shared[np.array(links[1:]) - 1, np.arange(1, len(links))] = 1
        j = np.hstack([shared, *jac])
        constraints = []
        for b in cones:
            n = round(np.sqrt(len(b)))
            d, u = np.linalg.eigh((b @ x).reshape(n, n))
            null = u[:, d < 1e-7]
            if null.size:
                h = np.kron(null.T, null.T)[
                    np.triu_indices(null.shape[1])[0] * null.shape[1]
                    + np.triu_indices(null.shape[1])[1]
                ]
                constraints.append(h @ b)
        c = np.vstack(constraints)
        mat = np.vstack([j, np.pad(c, ((0, 0), (0, j.shape[1] - len(x))))])
        dx = linalg.lstsq(
            mat, -np.r_[error[1:], c @ x], cond=1e-8, lapack_driver="gelsy"
        )[0]
        print(f"correction={np.linalg.norm(dx)}", flush=True)
        x += dx[: len(x)]
        offset = len(x)
        for a in factors:
            a += dx[offset : offset + a.size].reshape(a.shape)
            offset += a.size
    local["x"] = x.tolist()
    (out / "local.json").write_text(json.dumps(local, allow_nan=False))
    shutil.copyfile(src / "model.toml", out / "model.toml")
    with (out / "gram.bin").open("xb") as f:
        for a in factors:
            (a @ a.T)[np.triu_indices(len(a))].tofile(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    polish(args.source, args.out)
