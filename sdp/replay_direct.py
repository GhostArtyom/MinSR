"""Reload a native 10x10 Fourier + 3x4 RDM task alongside its coordinate maps."""

import argparse
import time
import tomllib
from pathlib import Path

import mosek as m

from .direct import columns, optimize_and_export, sectors
from .solver_log import log, stream


def replay(source, out, threads=1, selected_ell=False):
    start = time.monotonic()
    src = source/'coords'
    shape = (3, 4)
    metadata = (src/'model.toml').read_text()
    model = tomllib.loads(metadata)
    if (threads < 1 or model['L'] != 10 or not model.get('coordinates')
            or not model.get('pair_reduced') or model['variant'] != 'baseline'
            or metadata != (source/'model.toml').read_text()):
        raise ValueError('Expected matching 10x10 spin-reduced model and coordinates')
    if out.exists() and any((out/key).exists() for key in ('model.toml', 'direct.task.gz', 'status.json')):
        raise FileExistsError(out)
    out.mkdir(exist_ok=True)
    words = [tuple(divmod(int(p), 3) for p in line.split())
             for line in (src/'words.txt').read_text().splitlines()]
    if words[0] or len(words) != model['moments']+1:
        raise ValueError('Unexpected moment labels')
    links, diffs, _, t = columns(words, 10, shape)
    dims = [u.shape[1] for _, _, bases in sectors(shape) for u in bases]
    with m.Task() as task:
        task.set_Stream(m.streamtype.log, stream())
        task.readdata(str(source/'direct.task.gz'))
        task.putintparam(m.iparam.num_threads, threads)
        if (task.getintparam(m.iparam.num_threads) != threads or task.solutiondef(m.soltype.itr)
                or task.getobjsense() != m.objsense.minimize
                or task.getnumvar() != t.shape[1] or task.getnumcon() != model['moments']
                or [task.getdimbarvarj(i) for i in range(task.getnumbarvar())] != model['blocks']
                or [task.getaccn(i) for i in range(task.getnumacc())] != [n*(n+1)//2 for n in dims]):
            raise ValueError('Task does not match native Gram and RDM layout')
        (out/'model.toml').write_text(metadata)
        if selected_ell:
            from .selected_ell import append_block, save_factor
            if model['basis'] != 'oit':
                raise ValueError('Expected square + line + T source')
            rows = append_block(task, src, words, out)
            task.writedata(str(out/'direct.task.gz'))
            log('Saved extended task')
        log(f"Loaded {source}, threads={threads}, MOSEK={m.Env.getversion()}")
        optimize_and_export(task, src, out, model, shape, dims, threads, words, links, diffs,
                            t.shape[1], time.monotonic()-start, replay=True)
        if selected_ell:
            save_factor(task, m.soltype.itr, rows, out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--selected-ell', action='store_true')
    args = parser.parse_args()
    replay(args.source, args.out, args.threads, args.selected_ell)
