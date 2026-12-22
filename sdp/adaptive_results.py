"""Collect verified graph runs and check normalization against the solver."""

import csv
import json
import sys
from fractions import Fraction
from pathlib import Path


def records(root):
    for path in sorted(root.glob("*/verified.json")):
        v = json.loads(path.read_text())
        s = json.loads((path.parent / "status.json").read_text())
        bound = Fraction(v["lower_exact"])
        if not (
            v["L"] == s["L"]
            and v["shape"] == s["shape"]
            and s["status"] == "solsta.optimal"
            and float(bound) == v["lower_approx"]
            and v["minimum"] >= -1e-5
            and abs(v["reconstructed"] - s["moment"]) < 1e-8
            and v.get("spectrum_error", 0) < 1e-10
        ):
            raise ValueError(path)
        yield dict(
            run=path.parent.name,
            L=v["L"],
            rdm="x".join(map(str, v["shape"])),
            numerical=s["numerical"],
            moment=s["moment"],
            certified=f"{(bound * 10**8 // 1) / 1e8:.8f}",
            gap=s["gap"],
            sos=s["sos_violation"],
            moment_error=s["moment_violation"],
            residual=v["residual_l1"],
            minimum=v["minimum"],
            moments=v["moments"],
            solve_seconds=s["solve_seconds"],
            elapsed=v["elapsed"],
            worker_peak_bytes=v["worker_peak"],
            termination=s["return_code"],
            solution=s["status"],
        )


if __name__ == "__main__":
    rows = list(records(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
