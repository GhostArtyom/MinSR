"""Single-thread solve and independent integer check of a fixed bond space."""

import argparse
import json
import shutil
import subprocess
import time
import tomllib
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import sparse

from . import coordinates, direct, refine_sparse
from .adaptive import check
from .solver_log import log
from .verify_direct import verify


def julia_command():
    executable = shutil.which("julia")
    if executable:
        return executable
    fallback = Path.home() / ".local/bin/julia"
    if fallback.is_file() and fallback.stat().st_mode & 0o111:
        return str(fallback)
    raise FileNotFoundError("Julia executable unavailable in PATH or ~/.local/bin/julia")


def run(src, out, rdm, verify_only=False):
    executable = julia_command()
    project = Path(__file__).resolve().parent / "julia"
    if not verify_only:
        out.mkdir()
    start = time.monotonic()
    coords = out / "coords"
    if not verify_only:
        coordinates.prepare(src, coords)
    model = tomllib.loads((coords / "model.toml").read_text())
    if not model["pair_reduced"] or model["L"] != 10:
        raise ValueError("Expected a rotation-reduced 10x10 model")
    if not verify_only:
        direct.solve(coords, out, (3, 4) if rdm else (), 1)
    else:
        source = tomllib.loads((src / "model.toml").read_text())
        if source["basis"] != model["basis"] or source["moments"] != model["moments"]:
            raise ValueError("Source model mismatch")
        log(f"Resuming verification of saved solution in {out}")
    status = json.loads((out / "status.json").read_text())
    if status["status"] != "solsta.optimal":
        raise RuntimeError(status)
    checks = check(coords, out, status)
    log(f"Moment check: {checks}")
    np.save(
        out / "pauli.npy",
        sparse.load_npz(coords / "coordinates.npz") @ np.load(out / "moments.npy"),
    )
    # The original Gram blocks are needed for export even in restricted spaces.
    # Use Fourier exchange directly: the Python lift has already restored them.
    def certify(folder):
        log(f"Julia certification export: {executable}")
        subprocess.run(
            [
                executable,
                "--startup-file=no",
                f"--project={project}",
                str(project / "fourier_exchange.jl"),
                "export",
                "10",
                "baseline",
                str(folder),
                model["basis"],
            ],
            check=True,
        )
        result = verify(folder, cross_check=True)
        (folder / "verified.json").write_text(
            json.dumps(result, indent=2, allow_nan=False)
        )
        return result

    raw = certify(out)
    candidates = {"raw": raw}
    log(f"Integer check {raw['lower_approx']}")
    refined = out / "refined"
    if not refined.exists():
        refine_sparse.polish(out, coords, refined)
    candidates["refined"] = certify(refined)
    best = max(candidates, key=lambda k: Fraction(candidates[k]["lower_exact"]))
    result = candidates[best]
    value = Fraction(result["lower_exact"])
    summary = {
        **checks,
        **status,
        **result,
        "peak_rss_bytes": max(status["peak_rss_bytes"], result.get("peak_rss_bytes", 0)),
        "selected": best,
        "certified_floor_8": f"{(value * 10**8 // 1) / 1e8:.8f}",
        "blocks": len(model["blocks"]),
        "largest": max(model["blocks"]),
        "elapsed": time.monotonic() - start,
        "verification_only": verify_only,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    log(f"VERIFIED {summary['certified_floor_8']} elapsed={summary['elapsed']:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rdm", action="store_true")
    parser.add_argument("--verify-only", action="store_true", help="Verify an existing optimal solution without optimizing again")
    args = parser.parse_args()
    run(args.src, args.out, args.rdm, args.verify_only)
