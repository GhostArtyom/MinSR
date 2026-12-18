"""Numerical separation experiment for a joint Fourier and square SOS.

Finite cuts relax local positivity on the SOS side, so master objectives
must never be reported as certified energy lower bounds.
"""

import argparse
import json
import resource
import time
import tomllib
from pathlib import Path

import mosek as m
import numpy as np

from .solve_fourier11 import build
from .solver_log import log, objectives, stream
from .square_action import SquareAction
from .square_spectrum import Spectrum


def master(task, src, square, radius, threads):
    model = tomllib.loads((src/'model.toml').read_text())
    meta = json.loads((square/'summary.json').read_text())
    cols = json.loads((square/'columns.json').read_text())
    links = cols['links']
    if (model['L'] != meta['L'] or model.get('coordinates') or model['variant'] != 'baseline'
            or not model.get('pair_reduced') or model.get('basis') != 'standard'
            or links[0] != 0 or len(links) != meta['links'] or max(links) > model['moments']):
        raise ValueError('Incompatible square and Fourier coefficients')
    action = SquareAction.load(square)
    count = action.coefficients.shape[1]
    if count != len(links)+meta['spanning_equalities'] or not 0 < radius < np.inf:
        raise ValueError('Invalid square dimensions or search radius')
    task.set_Stream(m.streamtype.log, stream())
    task.putintparam(m.iparam.num_threads, threads)
    with (src/'coefficients.bin').open('rb') as f:
        build(task, f, model)
    # Until sufficiently many eigenvector cuts exist, free multipliers can
    # make the master unbounded. Keep the search box explicit in diagnostics.
    task.appendvars(count)
    task.putvarboundsliceconst(0, count, m.boundkey.ra, -radius, radius)
    # All nonidentity products are traceless: positivity implies x0 >= 0.
    task.putvarbound(0, m.boundkey.lo, 0., 0.)
    task.putcj(0, 1.)
    task.putaijlist(np.asarray(links[1:], dtype=np.int32)-1, np.arange(1, len(links), dtype=np.int32),
                    np.ones(len(links)-1))
    return action, cols['terms']


def add_cut(task, gradient):
    if gradient.shape != (task.getnumvar(),) or not np.isfinite(gradient).all() or abs(gradient[0]-1) > 1e-9:
        raise ValueError('Invalid local separator')
    row = task.getnumcon()
    task.appendcons(1)
    task.putconbound(row, m.boundkey.lo, 0., 0.)
    task.putarow(row, np.arange(len(gradient), dtype=np.int32), gradient)


def solve(src, square, out, rounds, radius, threads, batch=1):
    if rounds < 1 or not 1 <= threads <= 27 or not 1 <= batch <= 32:
        raise ValueError('Invalid rounds or thread count')
    out.mkdir(exist_ok=True)
    with m.Task() as task:
        action, terms = master(task, src, square, radius, threads)
        spec = Spectrum(action, terms, out)
        original_rows = task.getnumcon()
        for step in range(rounds):
            start = time.monotonic()
            folder = out/f'step-{step:03d}'
            folder.mkdir()
            task.writedata(str(folder/'master.task.gz'))
            log(f'Round {step}: saved master with {task.getnumcon()-original_rows} local cuts')
            code = task.optimize()
            sol = m.soltype.itr
            if not task.solutiondef(sol):
                raise RuntimeError(f'No master solution: {code}')
            status = task.getsolsta(sol)
            info = task.getsolutioninfo(sol)
            objectives(info[0], info[6], scale=-1, label='master only')
            report = {'step': step, 'radius': radius, 'threads': threads, 'return_code': str(code),
                      'status': str(status), 'master_primal': -info[0], 'master_dual': -info[6],
                      'gap': abs(info[0]-info[6]), 'primal_violation': max(info[1:6]),
                      'dual_violation': max(info[7:]), 'certified': False}
            if status != m.solsta.optimal or not np.isfinite(info).all():
                (folder/'status.json').write_text(json.dumps(report, indent=2))
                raise RuntimeError(f'Unusable master: {code}, {status}')
            x = np.array(task.getxx(sol))
            directions = spec.directions(x, batch)
            for j, (_, v, gradient, _) in enumerate(directions):
                name = 'direction.npz' if j == 0 else f'direction-{j:02d}.npz'
                np.savez(folder/name, x=x, v=v, gradient=gradient)
            violations = [g for _, _, g, _ in directions if g @ x < -1e-8]
            report.update(local_rayleigh=float(directions[0][2] @ x), eigen_residual=directions[0][3],
                          batch=batch, negative_directions=len(violations), cuts=task.getnumcon()-original_rows,
                          active_bounds=int(np.count_nonzero(abs(x[1:]) >= radius*(1-1e-6))),
                          elapsed_seconds=time.monotonic()-start, peak_rss_bytes=resource.getrusage(0).ru_maxrss*1024)
            (folder/'status.json').write_text(json.dumps(report, indent=2, allow_nan=False))
            log(f'Round {step}: {report}')
            if not violations:
                log('No negative direction detected; independent certification required')
                return
            for gradient in violations:
                add_cut(task, gradient)
        log('Round limit reached; local positivity unresolved')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('src', 'square', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--radius', type=float, default=0.001)
    parser.add_argument('--threads', type=int, default=12)
    parser.add_argument('--batch', type=int, default=1)
    args = parser.parse_args()
    solve(args.src, args.square, args.out, args.rounds, args.radius, args.threads, args.batch)
