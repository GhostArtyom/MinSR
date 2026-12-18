"""Solve a reduced moment problem; store a separately replayable dual witness."""

import argparse
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from time import perf_counter

import cvxpy as cp
import numpy as np

from . import certificate
from .moment import Model
from .solver_log import log, objectives


def solve(config, output, tol=1e-7, solver="MOSEK"):
    start = perf_counter()
    model = Model(**config)
    y = cp.Variable(len(model.index))
    objective = sum(c * y[j] for j, c in model.objective.items()) / model.denominator
    psd = []
    for n, matrix, divisor in model.blocks:
        entries = matrix @ y[:matrix.shape[1]] / divisor
        psd.append(cp.reshape(entries, (n, n), order="C") >> 0)
    equations = [sum(c * y[j] for j, c in row.items()) == 0 for row in model.equalities]
    normalization = y[0] == 1
    problem = cp.Problem(cp.Minimize(objective), [normalization, *equations, *psd])
    if solver == "MOSEK":
        import mosek

        params = {f"MSK_DPAR_INTPNT_CO_TOL_{key}": tol for key in ("PFEAS", "DFEAS", "REL_GAP")}
        if "MINSR_SDP_THREADS" in os.environ:
            params["MSK_IPAR_NUM_THREADS"] = int(os.environ["MINSR_SDP_THREADS"])
        options = {"mosek_params": params, "save_file": str(output / "local.task.gz")}
    elif solver == "SCS":
        options = {"eps": tol}
    else:
        options = {"tol_gap_abs": tol, "tol_gap_rel": tol, "tol_feas": tol}
    primal = problem.solve(solver=solver, **options)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or not np.isfinite(primal):
        raise RuntimeError(f"SDP failed: {problem.status}")
    dual = -float(normalization.dual_value)
    path = output / "certificate.npz"
    certificate.save(path, config, [c.dual_value for c in psd], [c.dual_value for c in equations])
    result = certificate.verify(path)
    if solver == "MOSEK":
        result["mosek"] = ".".join(map(str, mosek.Env.getversion()))
    minimum = min(float(np.linalg.eigvalsh(c.args[0].value)[0]) for c in psd)
    residual = max([abs(float(c.violation())) for c in [normalization, *equations]] + [max(0., -minimum)])
    info = (problem.solver_stats.extra_stats or {}).get("info", {})
    result.update(solver=solver, tolerance=tol, status=problem.status, primal=primal, dual=dual,
                  numerical_pauli_total=4 * model.L**2 * dual, gap=primal-dual,
                  min_psd_eigenvalue=minimum, primal_residual=residual,
                  solver_dual_residual=info.get("res_dual"),
                  operator_rows=model.operator_rows, moments=len(model.index)-1,
                  blocks=[n for n, _, _ in model.blocks], equalities=len(equations),
                  solve_seconds=problem.solver_stats.solve_time, seconds=perf_counter()-start,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    result["peak_rss_bytes"] = result["peak_rss_kib"] * 1024
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--L", type=int, default=4)
    p.add_argument("--J1", default="1")
    p.add_argument("--J2", default="0.5")
    p.add_argument("--degree", type=int, default=1)
    p.add_argument("--radius", type=int, default=1)
    p.add_argument("--patch", default="2x2")
    p.add_argument("--basis", choices=("pauli", "exchange", "singlet", "su2"), default="pauli")
    p.add_argument("--no-point-group", dest="point_group", action="store_false")
    p.add_argument("--rdm", dest="rdms", action="append", default=[])
    p.add_argument("--stationary", action="store_true")
    p.add_argument("--stability", action="store_true")
    p.add_argument("--directions", type=Path)
    p.add_argument("--solver", choices=("MOSEK", "SCS", "CLARABEL"), default="MOSEK")
    p.add_argument("--tol", type=float, default=1e-7)
    p.add_argument("--output-root", type=Path, default=Path("runs/diagnostics/sdp"))
    config = vars(p.parse_args())
    root = config.pop("output_root")
    tol, solver = config.pop("tol"), config.pop("solver")
    if solver == "MOSEK":
        from .run_julia import configure_solver_cpu

        configure_solver_cpu()
    directions = config.pop("directions")
    if directions:
        data = json.loads(directions.read_text())
        if data["L"] != config["L"]:
            p.error("Mismatched lattice size in directions")
        config["directions"] = data["directions"]
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=f"local-L{config['L']}-", dir=root))
    log(f"Output: {output.resolve()}")
    # Sample independently even when a native solver holds the interpreter lock.
    monitor = subprocess.Popen([sys.executable, "-m", "sdp.memory", str(os.getpid()), output / "memory.csv"])
    try:
        while not (output / "memory.csv").exists():
            if monitor.poll() is not None:
                raise RuntimeError("Could not start memory sampling")
            time.sleep(0.01)
        result = solve(config, output, tol, solver)
        print(json.dumps(result, indent=2))
        objectives(result['primal'], result['dual'])
    finally:
        monitor.terminate()
        monitor.wait()


if __name__ == "__main__":
    main()
