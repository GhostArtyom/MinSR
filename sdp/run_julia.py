"""Run the pinned Julia SDP project from the root uv environment."""

import os
import sys
import tomllib
from pathlib import Path

from juliapkg.compat import Compat
from juliapkg.find_julia import find_julia

SCRIPTS = Path(__file__).resolve().parent / "julia"


def configure_solver_cpu():
    # On the 32-thread workstation keep the last two SMT pairs free for GPU work.
    if not hasattr(os, "sched_getaffinity") or os.cpu_count() != 32:
        return
    allowed = os.sched_getaffinity(0)
    if allowed == set(range(32)):
        os.sched_setaffinity(0, range(28))
    if os.sched_getaffinity(0) == set(range(28)):
        os.environ["MINSR_SDP_THREADS"] = "28"


def main(args):
    legacy = args[:1] == ['--mosek10']
    if legacy:
        args = args[1:]
    project = SCRIPTS / 'mosek10' if legacy else SCRIPTS
    if not args or args[0] in ("-h", "--help"):
        print("Usage: python -m sdp.run_julia [--mosek10] setup | test [--full] | check | license | replay TASK [THREADS [MAX_REFINEMENT_STEPS]] [--dual-unscaled] | L [--fourier ...]")
        return
    setup = args == ["setup"]
    with (project / "Manifest.toml").open("rb") as stream:
        version = tomllib.load(stream)["julia_version"]
    compat = Compat.parse(f"={version}")
    exe, found = find_julia(compat, prefix=Path(sys.prefix) / "share" / "minsr-julia", install=setup)
    if found not in compat:
        raise SystemExit(f"Expected Julia {version}, found {found} at {exe}")

    if setup:
        setup_code = "using Pkg; Pkg.instantiate(); Pkg.status(); using Mosek; println(Mosek.getversion())"
        if not legacy:
            import mosek

            expected = mosek.Env.getversion()
            setup_code += f'; Mosek.getversion() == {expected} || error("Expected MOSEK {expected}; rebuild Mosek.jl with MOSEKBINDIR")'
        command = ["-e", setup_code]
    elif args[0] == "test":
        command = [str(SCRIPTS / "test_fourier.jl"), *args[1:]]
    elif args[0] == "replay":
        configure_solver_cpu()
        command = [str(SCRIPTS / "replay.jl"), *args[1:]]
    else:
        if args[0].isdigit():
            configure_solver_cpu()
        command = [str(SCRIPTS / "reproduce_wang.jl"), *args]
    # Replace the launcher so job managers and memory sampling see the Julia PID.
    os.execv(exe, [exe, "--startup-file=no", f"--project={project}", *command])


if __name__ == "__main__":
    main(sys.argv[1:])
