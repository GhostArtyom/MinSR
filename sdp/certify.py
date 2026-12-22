"""Refine and independently verify a direct Fourier + 3x4 RDM solution."""

import argparse
import json
import subprocess
import tomllib
from fractions import Fraction
from math import floor
from pathlib import Path

from .bond_run import julia_command

from . import refine_four, refine_sparse, verify_direct
from .solver_log import log


def select_result(source, out, size):
    paths = [out / "verified.json", source / "verified.json", source / "cross.json"]

    def lower(path):
        record = json.loads(path.read_text())
        if record["L"] != size or record["shape"] != [3, 4]:
            raise ValueError("Verification belongs to a different model")
        return Fraction(record["lower_exact"])

    best = max((p for p in paths if p.is_file()), key=lower)
    value = lower(best)
    record = {
        "verification": str(best.resolve()),
        "lower_exact": str(value),
        "certified_floor_8": f"{floor(value * 10**8) / 10**8:.8f}",
    }
    (out / "certified.json").write_text(json.dumps(record, indent=2) + "\n")
    log(f"Certified: {record['certified_floor_8']} ({best})")
    return best


def certify(source, out, coords=None):
    model = tomllib.loads((source / "model.toml").read_text())
    coords = coords or source / "coords"
    status_path = source / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    size = model["L"]
    basis = model.get("basis", "standard")
    if (
        model != tomllib.loads((coords / "model.toml").read_text())
        or model["variant"] != "baseline"
        or status.get("line_ablation")
        or status.get("stability")
        or json.loads((source / "local.json").read_text())["shape"] != [3, 4]
        or any(
            (source / name).exists()
            for name in ("selected.json", "stability.json", "ablation.json")
        )
    ):
        raise ValueError("Expected an unmodified direct 3x4 RDM model")
    if size == 4:
        refine_four.polish(source, out, src=coords)
    else:
        refine_sparse.polish(source, coords, out)
    log("Exporting Fourier factors")
    subprocess.run(
        [
            julia_command(),
            "--startup-file=no",
            "--project=sdp/julia",
            "sdp/julia/fourier_exchange.jl",
            "export",
            str(size),
            "baseline",
            str(out),
            basis,
        ],
        check=True,
    )
    log("Checking integer coefficients and local spectrum")
    result = verify_direct.verify(out, cross_check=True)
    (out / "verified.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return select_result(source, out, size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--coords", type=Path)
    args = parser.parse_args()
    certify(args.source, args.out, args.coords)
