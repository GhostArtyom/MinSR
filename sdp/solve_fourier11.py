"""Build and solve a fresh MOSEK 11 task from Fourier coefficients."""

import hashlib
import json
import math
import resource
import sys
import time
import tomllib
from pathlib import Path

import mosek as m
import numpy as np


def build(task, stream, model):
    def read(dtype, count):
        data = np.fromfile(stream, dtype=dtype, count=count)
        if data.size != count:
            raise ValueError('Truncated Fourier coefficients')
        return data

    count = model['moments']
    rhs = read(np.float64, count)
    task.appendcons(count)
    task.putconboundslice(0, count, [m.boundkey.fx] * count, rhs, rhs)
    task.appendbarvars(model['blocks'])
    task.putobjsense(m.objsense.minimize)
    for j, n in enumerate(model['blocks']):
        ptr = read(np.int64, count + 2)
        if ptr[0] or np.any(ptr[1:] < ptr[:-1]):
            raise ValueError('Invalid CSC offsets')
        rows = read(np.int32, ptr[-1])
        values = read(np.float64, ptr[-1])
        a, b = rows % n, rows // n
        if np.any(a < b) or np.any(b < 0) or not np.isfinite(values).all():
            raise ValueError('Invalid lower triangle')
        # Column zero is the constant part; the remaining columns multiply moments.
        for col in np.flatnonzero(np.diff(ptr)):
            sl = slice(ptr[col], ptr[col + 1])
            sym = task.appendsparsesymmat(n, a[sl], b[sl], values[sl])
            if col == 0:
                task.putbarcj(j, [sym], [1.0])
            else:
                task.putbaraij(int(col) - 1, j, [sym], [1.0])
    if stream.read(1):
        raise ValueError('Trailing Fourier coefficients')


def solve(out):
    model = tomllib.loads((out / 'model.toml').read_text())
    target = out / 'fourier.task.gz'
    if target.exists() or m.Env.getversion() != (11, 2, 9):
        raise ValueError('Expected a fresh directory and MOSEK 11.2.9')
    with m.Task() as task:
        task.set_Stream(m.streamtype.log, lambda msg: print(msg, end='', flush=True))
        start = time.monotonic()
        with (out / 'coefficients.bin').open('rb') as stream:
            build(task, stream, model)
        model.update(builder='.'.join(map(str, m.Env.getversion())),
                     assembly_seconds=time.monotonic() - start)
        sizes = [task.getdimbarvarj(j) for j in range(task.getnumbarvar())]
        if sizes != model['blocks'] or task.getobjsense() != m.objsense.minimize:
            raise ValueError('Wrong block dimensions or objective sense')
        task.putintparam(m.iparam.num_threads, 28)
        tol = [task.getdouparam(getattr(m.dparam, f'intpnt_co_tol_{k}'))
               for k in ('pfeas', 'dfeas', 'rel_gap', 'near_rel')]
        if tol != [1e-8, 1e-8, 1e-8, 1000.]:
            raise ValueError(f'Unexpected tolerances or MOSEK version: {tol}, {m.Env.getversion()}')
        print(f'MOSEK {m.Env.getversion()}, tolerances={tol}, blocks={sizes}', flush=True)
        tmp = out / 'partial-fourier.task.gz'
        task.writedata(str(tmp))
        tmp.rename(target)
        with target.open('rb') as stream:
            model['task_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
        print(f"Saved {target} sha256={model['task_sha256']}", flush=True)
        start = time.monotonic()
        code = task.optimize()
        sol = m.soltype.itr
        model.update(mosek='11.2.9', threads=28, tolerances=tol, return_code=str(code),
                     seconds=time.monotonic()-start, moments=task.getnumcon(), optimal=False)
        model['solution_defined'] = task.solutiondef(sol)
        if model['solution_defined']:
            info = task.getsolutioninfo(sol)
            status = task.getsolsta(sol)
            model.update(status=str(status), numerical_spin_per_site=-info[0],
                         moment_primal=-info[6], gap=abs(info[0]-info[6]),
                         sos_violation=max(info[1:6]), moment_violation=max(info[7:]),
                         optimal=code == m.rescode.ok and status == m.solsta.optimal
                         and all(map(math.isfinite, info)))
        model['solver_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        (out / 'status.json').write_text(json.dumps(model, indent=2) + '\n')
        if not model['solution_defined']:
            raise RuntimeError(f'No interior-point solution to export: {code}')
        # A finite iterate can supply SOS factors even if convergence stalled.
        print(f"Termination={code}, solution={status}, optimal={model['optimal']}")
        partial = out / 'partial-gram.bin'
        with partial.open('xb') as stream:
            for j, n in enumerate(sizes):
                x = np.full(n*(n+1)//2, np.nan)
                task.getbarxj(sol, j, x)
                if not np.isfinite(x).all():
                    raise ValueError(f'Nonfinite Gram block {j}')
                x.tofile(stream)
        partial.rename(out / 'gram.bin')
        print(f"Numerical = {model['numerical_spin_per_site']}")


if __name__ == '__main__':
    solve(Path(sys.argv[1]))
