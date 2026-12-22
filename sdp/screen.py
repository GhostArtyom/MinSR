"""Rank sampled interaction patches by their best PSD completion margin."""

import argparse
import json
import random
import time
from itertools import combinations
from pathlib import Path

import mosek as m
import numpy as np

from .adaptive import entry, labels
from .pauli import representative
from .solver_log import log


def patches(L, count, seed, sector="scalar"):
    rng = random.Random(seed)
    seen = set()
    for _ in range(100 * count):
        sites = [0]
        while len(sites) < 6:
            x, y = divmod(rng.choice(sites), L)
            i = (x + rng.randint(-1, 1)) % L * L + (y + rng.randint(-1, 1)) % L
            if i not in sites:
                sites.append(i)
        key = representative(L, tuple((i, 0) for i in sites), True)
        if key in seen:
            continue
        seen.add(key)
        # Even axis counts, or all three counts odd: one real symmetry sector.
        rows = [()]
        for k, axes in [
            (2, (0, 0)),
            (3, (0, 1, 2)),
            (4, (0, 0, 1, 1)),
            (5, (0, 1, 2, 0, 0)),
            (6, (0, 0, 1, 1, 2, 2)),
        ]:
            for subset in combinations(sites, k):
                for shift in range(3 if k in (2, 3) else 1):
                    rows.append(
                        tuple(sorted(zip(subset, ((a + shift) % 3 for a in axes))))
                    )
        if sector in ("vector", "linked"):
            # X parity: include the single-site rows shared by distant patches.
            rows = []
            for axes in [
                "X",
                "YZ",
                "ZY",
                "XXX",
                "XYY",
                "YXY",
                "YYX",
                "XXYZ",
                "XXXYY",
                "XXXXYZ",
            ]:
                for sub in combinations(sites, len(axes)):
                    rows.append(tuple(sorted(zip(sub, map("XYZ".index, axes)))))
        if sector == "linked":
            # Couple the patch to every single-site operator in this sector.
            rows = [((i, 0),) for i in range(L * L)] + [w for w in rows if len(w) > 1]
        yield rows
        if len(seen) == count:
            return
    raise ValueError("Patch pool exhausted")


def margin(L, rows, known, weights=None, separator=None):
    # min <M_known,Q> s.t. Q >= 0, tr(Q)=1, <M_unknown,j,Q>=0.
    # Dual: max t with M_known + sum z_j M_unknown,j >= t I.
    n = len(rows)
    fixed = np.zeros((n, n))
    missing = {}
    for i, a in enumerate(rows):
        for j, b in enumerate(rows[: i + 1]):
            w, s = entry(L, a, b)
            if not s or w in known:
                fixed[i, j] = fixed[j, i] = s * known.get(w, 0.0)
            else:
                missing.setdefault(w, []).append((i, j, float(s)))
    if not missing:
        vals, vecs = np.linalg.eigh(fixed)
        if separator is not None:
            separator[:] = np.outer(vecs[:, 0], vecs[:, 0])
        if weights is not None:
            weights.extend(vecs[:, 0] ** 2)
        return float(vals[0]), 0
    with m.Task() as task:
        task.putintparam(m.iparam.num_threads, 1)
        task.appendbarvars([n])
        task.appendcons(len(missing) + 1)
        task.putconboundsliceconst(0, len(missing) + 1, m.boundkey.fx, 0.0, 0.0)
        task.putconbound(0, m.boundkey.fx, 1.0, 1.0)
        task.putbaraij(
            0,
            0,
            [task.appendsparsesymmat(n, list(range(n)), list(range(n)), [1.0] * n)],
            [1.0],
        )
        for j, items in enumerate(missing.values(), 1):
            task.putbaraij(j, 0, [task.appendsparsesymmat(n, *zip(*items))], [1.0])
        i, j = np.nonzero(np.tril(fixed))
        task.putbarcj(
            0,
            [
                task.appendsparsesymmat(
                    n, i.astype(np.int32), j.astype(np.int32), fixed[i, j]
                )
            ],
            [1.0],
        )
        code = task.optimize()
        sol = m.soltype.itr
        if task.getsolsta(sol) != m.solsta.optimal:
            raise RuntimeError(str(code))
        if weights is not None or separator is not None:
            q = np.empty(n * (n + 1) // 2)
            task.getbarxj(sol, 0, q)
            if weights is not None:
                i = np.arange(n)
                weights.extend(q[i * n - i * (i - 1) // 2])
            if separator is not None:
                i, j = np.triu_indices(n)
                separator[i, j] = separator[j, i] = q
        return task.getprimalobj(sol), len(missing)


def distance(L, rows):
    points = [divmod(i, L) for i, _ in rows[-1]]
    return sum(
        min(abs(x - y), L - abs(x - y))
        for a, b in combinations(points, 2)
        for x, y in zip(a, b)
    )


def screen(src, out, count=48, batch=4, seed=42, sector="scalar"):
    start = time.monotonic()
    out.mkdir()
    L = json.loads((src / "status.json").read_text())["L"]
    previous = json.loads((src / "groups.json").read_text())
    words = labels(src / "coords")
    x = np.load(src / "moments.npy")
    known = {representative(L, w, True): v for w, v in zip(words, x, strict=True)}
    pool = [
        r
        for r in patches(L, count, seed, sector)
        if json.loads(json.dumps(r)) not in previous
    ]
    scores = []
    for i, rows in enumerate(pool):
        t, new = margin(L, rows, known)
        scores.append(dict(index=i, margin=t, new=new, distance=distance(L, rows)))
        log(f"patch={i} margin={t:.8g} new={new}")
    order = sorted(scores, key=lambda r: r["margin"])
    selected = [s for s in order if s["margin"] < -1e-6][:batch]
    if not selected:
        (out / "scores.json").write_text(json.dumps(scores, indent=2))
        log("No significant violation")
        return
    for name, choice in [
        ("adaptive", selected),
        ("distance", sorted(scores, key=lambda s: s["distance"])),
        ("random", random.Random(seed + 1).sample(scores, len(selected))),
    ]:
        groups = previous + [pool[s["index"]] for s in choice[: len(selected)]]
        (out / f"{name}.json").write_text(json.dumps(groups))
    (out / "scores.json").write_text(
        json.dumps(
            dict(scores=order, elapsed=time.monotonic() - start, seed=seed), indent=2
        )
    )
    log(f"Selected {len(selected)} of {len(pool)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--sector", choices=["scalar", "vector", "linked"], default="scalar"
    )
    parser.add_argument("--omit", type=int, choices=range(2, 7))
    args = parser.parse_args()
    if args.omit:
        rows = json.loads(args.src.read_text())
        with args.out.open("x") as out:
            json.dump(
                [[w for w in group if len(w) != args.omit] for group in rows], out
            )
    else:
        screen(args.src, args.out, sector=args.sector)
