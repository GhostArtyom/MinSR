"""Matrix-free Gram corrections for direct Fourier models with fixed local terms."""

import json
import shutil
import tomllib

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg

from .global_spin import lift
from .joint import read_matrix
from .solver_log import log


def projected(a, null):
    # Damp the null-null component without making the normal equations singular.
    return a - 0.8 * null @ (null.T @ a @ null) @ null.T


def clip(a):
    d, u = np.linalg.eigh(a)
    return (u * np.maximum(d, 0)) @ u.T


def correct(blocks, grams, target, steps=50, iterations=30):
    # Each sparse row is an equality. Off-diagonal coefficients occur twice.
    maps = []
    diag = np.zeros_like(target)
    for block, gram in zip(blocks, grams, strict=True):
        n = len(gram)
        i, j = np.tril_indices(n)
        m = block[j * n + i, :].T.tocsr()
        weight = np.where(i == j, 1.0, 2.0)
        diag += m.multiply(m) @ weight
        maps.append((m, i, j, weight))
    if np.any(diag <= 0):
        raise ValueError("Missing Fourier coordinates")
    scale = 1 / np.sqrt(diag)

    def apply(matrices):
        out = np.zeros_like(target)
        for (m, i, j, w), a in zip(maps, matrices, strict=True):
            out += m @ (w * a[i, j])
        return out

    def loss(gs):
        r = apply(gs) - target
        return r[0] + np.abs(r[1:]).sum()

    for step in range(steps):
        nulls = []
        for a in grams:
            d, u = np.linalg.eigh(a)
            nulls.append(u[:, d < 1e-10])

        def adjoint(z):
            v = scale * np.r_[0.0, z]
            for (m, i, j, _), null in zip(maps, nulls, strict=True):
                a = np.empty((len(null), len(null)))
                a[i, j] = a[j, i] = m.T @ v
                yield projected(a, null)

        def action(z):
            return (scale * apply(adjoint(z)))[1:] + 1e-10 * z

        residual = target - apply(grams)
        log(
            f"Round {step}: objective={-residual[0]:.14g} L1={sum(abs(residual[1:])):.5g}"
        )
        b = (scale * residual)[1:]
        op = LinearOperator((len(b), len(b)), matvec=action, dtype=float)
        z, info = cg(op, b, rtol=1e-5, maxiter=iterations)
        if info < 0 or not np.isfinite(z).all():
            raise ValueError("Invalid correction")
        delta = list(adjoint(z))
        log(
            f"CG status={info}, linear L1={sum(abs((residual - apply(delta))[1:])):.6g}"
        )
        candidates = [grams] + [
            [clip(a + alpha * d) for a, d in zip(grams, delta)]
            for alpha in (1.0, 0.5, 0.25)
        ]
        scores = list(map(loss, candidates))
        log(f"Predicted costs={scores}")
        best = candidates[np.argmin(scores)]
        if best is grams:
            break
        grams = best
    log(f"Final coordinate L1={sum(abs((target - apply(grams))[1:])):.6g}")
    return grams


def polish(source, src, out, steps=50, iterations=30):
    model = tomllib.loads((source / "model.toml").read_text())
    local = json.loads((source / "local.json").read_text())
    if (
        tomllib.loads((src / "model.toml").read_text()) != model
        or model["variant"] != "baseline"
    ):
        raise ValueError("Coordinate model mismatch")
    words = [
        tuple(map(int, line.split()))
        for line in (src / "words.txt").read_text().splitlines()
    ]
    ids = {w: i for i, w in enumerate(words)}
    if len(ids) != model["moments"] + 1 or ids[()] != 0:
        raise ValueError("Invalid moment labels")
    local_coeff = np.zeros(len(words))
    for w, value in zip(local["words"], local["x"][: len(local["words"])], strict=True):
        local_coeff[ids[tuple(3 * i + a for i, a in w)]] = value
    if model.get("coordinates"):
        local_coeff = sparse.load_npz(src / "coordinates.npz").T @ local_coeff
    grams = []
    with (
        (src / "coefficients.bin").open("rb") as f,
        (source / "gram.bin").open("rb") as g,
    ):
        target = np.r_[0.0, np.fromfile(f, float, len(words) - 1)] - local_coeff
        for n in model["blocks"]:
            a = np.zeros((n, n))
            i, j = np.triu_indices(n)
            a[i, j] = a[j, i] = np.fromfile(g, float, len(i))
            grams.append(clip(a))
        if g.read(1):
            raise ValueError("Trailing Gram data")
        blocks = (read_matrix(f, n, len(words)) for n in model["blocks"])
        result = correct(blocks, grams, target, steps, iterations)
        if f.read(1):
            raise ValueError("Trailing coefficients")
    out.mkdir()
    for name in ("local.json", "model.toml"):
        shutil.copyfile(source / name, out / name)
    packed = [a[np.triu_indices(len(a))] for a in result]
    with (out / "gram.bin").open("xb") as stream:
        for a in packed:
            a.tofile(stream)
    if "original_blocks" in model:
        lift(packed, src, model, out)
