"""Replay the archived GSB 8x8 task with an isolated MOSEK runtime."""

import argparse
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import mosek as m

if __package__:
    from .solver_log import objectives, stream
else:
    from solver_log import objectives, stream


def solve(path, out):
    with path.open('rb') as src:
        digest = hashlib.file_digest(src, 'sha256').hexdigest()
    if digest != '92b84bbdd4cdafb80bdbeecc56e012f7d4c8575e4424a6031a097b51f28dccc7':
        raise ValueError('Not the archived unmodified GSB 8x8 task')
    with m.Task() as task:
        task.set_Stream(m.streamtype.log, stream())
        task.readdata(str(path))
        size = (task.getnumcon(), task.getnumbarvar(), task.getnumbarablocktriplets())
        if size != (16186, 32, 140562002) or task.getobjsense() != m.objsense.maximize:
            raise ValueError(f'Unexpected GSB model: {size}')
        task.putintparam(m.iparam.num_threads, 28)
        tolerances = {key: task.getdouparam(getattr(m.dparam, f'intpnt_co_tol_{key}'))
                      for key in ('pfeas', 'dfeas', 'rel_gap', 'near_rel')}
        if list(tolerances.values()) != [1e-8, 1e-8, 1e-8, 1000.0]:
            raise ValueError(f'Unexpected tolerances: {tolerances}')
        data = {'mosek': m.Env.getversion(), 'source': str(path), 'sha256': digest, 'size': size,
                'cpu': sorted(os.sched_getaffinity(0)), 'threads': 28, 'tolerances': tolerances}
        print(json.dumps(data), flush=True)
        start = time.monotonic()
        code = task.optimize()
        data.update(return_code=str(code), seconds=time.monotonic()-start,
                    peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    normal_termination=code == m.rescode.ok, optimal=False, reference=-0.51398956)
        sol = m.soltype.itr
        if task.solutiondef(sol):
            status = task.getsolsta(sol)
            info = task.getsolutioninfo(sol)
            objectives(info[0], info[6])
            data.update(status=str(status), primal=info[0], dual=info[6], gap=abs(info[0]-info[6]),
                        primal_violation=max(info[1:6]), dual_violation=max(info[7:]),
                        numerical_spin_per_site=info[0], numerical_pauli_total=256*info[0],
                        absolute_error=abs(info[0]-data['reference']),
                        optimal=status == m.solsta.optimal and all(map(math.isfinite, info)))
        data['table_xii_match'] = data['optimal'] and data['absolute_error'] <= 1e-5
        result = json.dumps(data, indent=2)
        (out / 'status.json').write_text(result + '\n')
        print(result, flush=True)
        if not data['optimal']:
            raise RuntimeError('Solver did not return a finite optimal solution')
        if not data['table_xii_match']:
            raise RuntimeError('Solved, but outside Table XII tolerance')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if (args.out / 'status.json').exists() or (args.out / 'memory.csv').exists():
        parser.error('Use a fresh output directory')
    args.out.mkdir(parents=True, exist_ok=True)
    watcher = subprocess.Popen([sys.executable, Path(__file__).with_name('memory.py'),
                                str(os.getpid()), args.out / 'memory.csv'])
    try:
        solve(args.task, args.out)
    finally:
        if watcher.poll() is None:
            watcher.terminate()
        watcher.wait()
    print('COMPLETE')
