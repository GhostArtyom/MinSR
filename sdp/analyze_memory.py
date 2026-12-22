"""Compare saved MOSEK structural statistics with process peak memory."""
import csv
import json
import re
import sys
import tomllib
from pathlib import Path

import numpy as np


def collect(root):
    rows = []
    for path in sorted(root.rglob("status.json")):
        try:
            data = json.loads(path.read_text())
            if data.get("status") != "solsta.optimal":
                continue
            logs = [path.parent / "solver.log", path.parent.with_suffix(".log")]
            log = next(p for p in logs if p.is_file())
            text = log.read_text(errors="replace")
            def number(pattern):
                return float(re.findall(pattern, text)[-1])
            model = next(
                p for p in (path.parent / "model.toml", path.parent / "coords/model.toml")
                if p.is_file()
            )
            meta = tomllib.loads(model.read_text())
            rows.append(dict(
                run=str(path.parent), L=data["L"], threads=data["threads"],
                rdm="x".join(map(str, data["shape"])),
                moments=meta["moments"], max_block=max(meta["blocks"]),
                scalarized=number(r"Semi-definite variables:.*scalarized\s*:\s*(\d+)"),
                constraints=number(r"Optimizer\s+- Constraints\s*:\s*(\d+)"),
                factor_nnz=number(r"after factor\s*:\s*([\deE+.-]+)"),
                dense_dim=number(r"dense dim\.\s*:\s*(\d+)"),
                flops=number(r"flops\s*:\s*([\deE+.-]+)"),
                peak_gib=data["peak_rss_bytes"] / 2**30,
                seconds=data["solve_seconds"],
            ))
        except (KeyError, ValueError, StopIteration, IndexError, OSError):
            continue
    return rows


def main():
    rows = collect(Path(sys.argv[1]))
    output = Path(sys.argv[2])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Exact structural repeats count once in each comparison group.
    for label, subset in (
        ("single-L10-rdm34", [r for r in rows if r["threads"] == 1 and r["L"] == 10 and r["rdm"] == "3x4"]),
        ("single-all", [r for r in rows if r["threads"] == 1]),
        ("all-threads", rows),
    ):
        unique = {}
        for row in subset:
            key = tuple(row[k] for k in ("L", "threads", "rdm", "moments", "scalarized", "constraints", "factor_nnz", "dense_dim"))
            unique.setdefault(key, row)
        subset = list(unique.values())
        print(label, "n=", len(subset))
        for key in ("moments", "scalarized", "constraints", "max_block", "factor_nnz", "dense_dim", "flops"):
            x = np.array([r[key] for r in subset])
            y = np.array([r["peak_gib"] for r in subset])
            rank = lambda v: np.array([np.mean(np.flatnonzero(np.sort(v) == a)) for a in v])
            print(key, "Pearson", round(float(np.corrcoef(x, y)[0, 1]), 4),
                  "Spearman", round(float(np.corrcoef(rank(x), rank(y))[0, 1]), 4))


if __name__ == "__main__":
    main()
