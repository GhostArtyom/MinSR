"""Interaction-graph SDP with additional real-space moment blocks."""

import argparse
import json
import resource
import subprocess
import time
import tomllib
from pathlib import Path

import numpy as np
from scipy import sparse

from .direct import solve
from .joint import read_matrix, write_matrix
from .pauli import multiply, parity, representative
from .solver_log import log
from .verify_direct import verify


def labels(src):
    return [
        tuple(divmod(int(p), 3) for p in line.split())
        for line in (src / "words.txt").read_text().splitlines()
    ]


def entry(L, a, b):
    w, p = multiply(a, b)
    if parity(w):
        return (), 0
    p *= 1j ** (len(b) - len(a))
    assert not p.imag
    return representative(L, w, True), int(p.real)


def model_file(folder, L, blocks, count, basis):
    (folder / "model.toml").write_text(
        f'L={L}\nbasis="{basis}"\nvariant="baseline"\nblocks={blocks}\nmoments={count}\n'
    )


def cut_coefficients(L, rows, ids, q):
    # Drop unavailable coordinates only after bounding each by one.
    eig, u = np.linalg.eigh(q)
    q = (u * np.maximum(eig, 0)) @ u.T
    coeff = {}
    for i, a in enumerate(rows):
        for j, b in enumerate(rows[: i + 1]):
            w, s = entry(L, a, b)
            coeff[w] = coeff.get(w, 0.0) + (1 if i == j else 2) * s * q[i, j]
    coeff[()] += sum(abs(v) for w, v in coeff.items() if w not in ids)
    return [(0, ids[w], v) for w, v in coeff.items() if w in ids]


def augment(base, src, model, groups, cuts=None):
    L = model["L"]
    words = labels(base)
    ids = {representative(L, w, True): i for i, w in enumerate(words)}
    if len(ids) != len(words):
        raise ValueError("Duplicate graph moments")
    extras = []
    sizes = list(map(len, groups)) if cuts is None else [1] * len(groups)
    for r, rows in enumerate(groups):
        if cuts is not None:
            extras.append(cut_coefficients(L, rows, ids, cuts[r]))
            continue
        n = len(rows)
        entries = []
        for i, a in enumerate(rows):
            for j, b in enumerate(rows[: i + 1]):
                w, s = entry(L, a, b)
                if s:
                    if w not in ids:
                        ids[w] = len(words)
                        words.append(w)
                    entries.append((i + n * j, ids[w], s))
        extras.append(entries)
    src.mkdir()
    with (
        (base / "coefficients.bin").open("rb") as f,
        (src / "coefficients.bin").open("xb") as g,
    ):
        count = model["moments"]
        np.pad(np.fromfile(f, float, count), (0, len(words) - 1 - count)).tofile(g)
        for n in model["blocks"]:
            mat = read_matrix(f, n, count + 1)
            mat.resize((n * n, len(words)))
            write_matrix(g, mat)
        for n, entries in zip(sizes, extras, strict=True):
            i, j, v = zip(*entries)
            write_matrix(
                g,
                sparse.csc_matrix(
                    (np.array(v, float), (i, j)), shape=(n * n, len(words))
                ),
            )
    model_file(src, L, model["blocks"] + sizes, len(words) - 1, model["basis"])
    (src / "words.txt").write_text(
        "".join(" ".join(str(i * 3 + a) for i, a in w) + "\n" for w in words)
    )


def check(src, out, status):
    x = np.load(out / "moments.npy")
    model = tomllib.loads((src / "model.toml").read_text())
    minimum = np.inf
    with (src / "coefficients.bin").open("rb") as f:
        energy = np.fromfile(f, float, len(x) - 1) @ x[1:]
        for n in model["blocks"]:
            block = (read_matrix(f, n, len(x)) @ x).reshape((n, n), order="F")
            minimum = min(minimum, np.linalg.eigvalsh(block)[0])
    if not (
        np.isfinite(x).all()
        and abs(energy - status["moment"]) < 1e-8
        and minimum >= -1e-5
    ):
        raise ValueError(f"{energy=} {minimum=}")
    return dict(reconstructed=energy, minimum=minimum, moments=len(x) - 1)


def export(out, model, groups, cuts=None):
    L = model["L"]
    d = out / "export"
    d.mkdir()
    model_file(d, L, model["blocks"], model["moments"], model["basis"])
    with (out / "gram.bin").open("rb") as f:
        (d / "gram.bin").write_bytes(
            f.read(sum(n * (n + 1) * 4 for n in model["blocks"]))
        )
        subprocess.run(
            [
                "julia",
                "--startup-file=no",
                "--project=sdp/julia",
                "sdp/julia/fourier_exchange.jl",
                "export",
                str(L),
                "baseline",
                str(d),
                model["basis"],
            ],
            check=True,
        )
        path = out / "witness.toml"
        (d / "witness.toml").rename(path)
        scale = tomllib.loads(path.read_text())["scale"]
        with path.open("a") as h:
            for r, rows in enumerate(groups):
                n = len(rows)
                if cuts is None:
                    q = np.zeros((n, n))
                    q[np.triu_indices(n)] = np.fromfile(f, float, n * (n + 1) // 2)
                else:
                    q = cuts[r] * max(0, np.fromfile(f, float, 1).item())
                eig, u = np.linalg.eigh(q, UPLO="U")
                root = (u * np.sqrt(np.maximum(eig, 0))) * np.array(
                    [1j ** len(w) for w in rows]
                )[:, None]
                if not np.max(abs(root)) * scale < 2**62:
                    raise ValueError("Invalid factor")
                print("\n[[groups]]", file=h)
                print("words =", [[3 * i + a for i, a in w] for w in rows], file=h)
                print("[[groups.blocks]]", file=h)
                for name, a in [("factor_re", root.real), ("factor_im", root.imag)]:
                    print(
                        name,
                        "=",
                        np.rint(a.flatten("F") * scale).astype(np.int64).tolist(),
                        file=h,
                    )
                print("wave_re =", [L * scale] + [0] * (L * L - 1), file=h)
                print("wave_im =", [0] * (L * L), file=h)
        if f.read(1):
            raise ValueError("Trailing Gram data")


def run(base, out, groups, rdm, cut_source=None):
    start = time.monotonic()
    out.mkdir()
    model = tomllib.loads((base / "model.toml").read_text())
    if model["basis"].split(":")[0] != "interaction":
        raise ValueError("Expected graph basis")
    src = out / "coords"
    (out / "groups.json").write_text(json.dumps(groups))
    cuts = None
    if cut_source:
        from .screen import margin

        L = model["L"]
        if labels(cut_source / "coords") != labels(base):
            raise ValueError("Wrong cut source")
        known = {
            representative(L, w, True): v
            for w, v in zip(
                labels(base), np.load(cut_source / "moments.npy"), strict=True
            )
        }
        cuts = []
        for rows in groups:
            q = np.empty((len(rows), len(rows)))
            t, _ = margin(L, rows, known, separator=q)
            if t >= -1e-6:
                raise ValueError("No separating direction")
            cuts.append(q)
        np.savez(out / "cuts.npz", *cuts)
    augment(base, src, model, groups, cuts)
    solve(src, out, (3, 4) if rdm else (), 1)
    status = json.loads((out / "status.json").read_text())
    if status["status"] != "solsta.optimal":
        raise RuntimeError(status)
    checks = check(src, out, status)
    log(f"{checks}")
    export(out, model, groups, cuts)
    result = verify(out, cross_check=True)
    if model["L"] == 4 and result["lower_approx"] > -0.528620209462178 + 1e-11:
        raise ValueError("ED mismatch")
    result.update(
        checks,
        elapsed=time.monotonic() - start,
        worker_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )
    (out / "verified.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    log(f"VERIFIED {result}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--groups", type=Path)
    p.add_argument("--rdm", action="store_true")
    p.add_argument("--orbit", action="append", default=[])
    p.add_argument("--cut-source", type=Path)
    args = p.parse_args()
    if args.orbit:
        args.base.mkdir()
        subprocess.run(
            [
                "julia",
                "--startup-file=no",
                "--project=sdp/julia",
                "sdp/julia/fourier_exchange.jl",
                "build-joint",
                "10",
                "baseline",
                str(args.base),
                ":".join(["interaction", *args.orbit]),
            ],
            check=True,
        )
    run(
        args.base,
        args.out,
        json.loads(args.groups.read_text()) if args.groups else [],
        args.rdm,
        args.cut_source,
    )
