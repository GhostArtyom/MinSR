"""SU(2) local extension of a verified Fourier SOS using overlapping patches.

Keep the global SOS fixed. Replace its 3x3 positive term by the mean of
translated copies inside the rectangle, plus exchange differences with
zero expectation by lattice symmetry. Optimize those differences by SDP.
"""

import argparse
import hashlib
import json
import resource
import time
import tomllib
from fractions import Fraction
from pathlib import Path

import mosek as m
import numpy as np
from scipy import sparse
from scipy.linalg import eigvalsh

from .solver_log import log, objectives, stream
from .spin_blocks import (
    adjacent,
    casimir,
    central_slice,
    invariant_term,
    paths,
    placements,
    spin_blocks,
    states,
)
from .verify_witness import verify


def differences(shape):
    """Differences of symmetry-equivalent swap expectations, no fitted data."""
    h, w = shape
    shells = {1: [], 2: []}
    for i in range(h*w):
        for j in range(i+1, h*w):
            r2 = (i//w-j//w)**2 + (i%w-j%w)**2
            if r2 in shells:
                shells[r2].append((i, j))
    return [(edge, edges[0]) for edges in shells.values() for edge in edges[1:]]


def swap(swaps, i, j):
    p = swaps[i]
    for r in range(i+1, j):
        p = swaps[r] @ p @ swaps[r]
    return p


def optimize(term, shape, out):
    """Minimize the positive patch term over trace-normalized spin blocks."""
    k = int(np.prod(shape))
    pairs = differences(shape)
    target = np.zeros(1 + len(pairs))
    target[0] = 1
    scale = 1024
    with m.Task() as task:
        task.set_Stream(m.streamtype.log, stream())
        task.putintparam(m.iparam.num_threads, 28)
        task.putobjsense(m.objsense.minimize)
        task.appendcons(len(target))
        task.putconboundslice(0, len(target), [m.boundkey.fx]*len(target), target, target)
        spectra = []
        for b, (spin, block) in enumerate(spin_blocks(term, shape)):
            n = len(block)
            log(f'2S={spin} dim={n}')
            if k <= 12:
                spectra.extend(eigvalsh(block))
            task.appendbarvars([n])
            i, j = np.tril_indices(n)
            objective = task.appendsparsesymmat(n, i.astype('i'), j.astype('i'), scale*block[i,j])
            task.putbarcj(b, [objective], [1.])
            diag = np.arange(n, dtype='i')
            ident = task.appendsparsesymmat(n, diag, diag, np.ones(n))
            task.putbaraij(0, b, [ident], [1.])
            swaps = [adjacent(paths(k)[spin], r) for r in range(k-1)]
            for row, (edge, ref) in enumerate(pairs, start=1):
                d = sparse.tril(swap(swaps, *edge) - swap(swaps, *ref), format='coo')
                if d.nnz:
                    idx = task.appendsparsesymmat(n, d.row, d.col, d.data)
                    task.putbaraij(row, b, [idx], [1.])
        if spectra:
            ref = eigvalsh(central_slice(term, shape)) / len(placements(shape))
            error = max(abs(np.sort(spectra)-ref))
            log(f'central-slice spectral error={error}')
            if error > 1e-10:
                raise ValueError('Spin reduction mismatch')
        tmp = out/'partial.task.gz'
        task.writedata(str(tmp))
        tmp.rename(out/'overlap.task.gz')
        log('Saved overlap.task.gz')
        code = task.optimize()
        sol = m.soltype.itr
        if not task.solutiondef(sol):
            raise RuntimeError(f'No solution: {code}')
        info = task.getsolutioninfo(sol)
        status = task.getsolsta(sol)
        log(f'Termination={code}, solution={status}')
        objectives(info[0], info[6], scale=1/scale, label='increment (spin/site)')
        y = np.empty(len(target))
        task.gety(sol, y)
        data = {
            'shape': shape, 'mosek': m.Env.getversion(), 'return_code': str(code), 'status': str(status),
            'optimal': bool(status == m.solsta.optimal and np.isfinite(info).all()),
            'primal': info[0]/scale, 'dual': info[6]/scale, 'gap': abs(info[0]-info[6])/scale,
            'primal_violation': max(info[1:6]), 'dual_violation': max(info[7:]),
            'normal_termination': code == m.rescode.ok, 'multipliers': (y/scale).tolist(),
        }
        (out/'status.json').write_text(json.dumps(data, indent=2, allow_nan=False))
        return data


def integer_product(a, b):
    # Binary64 dot products are exact for integer inputs when even the sum
    # of absolute products is < 2^53. Check *before* using the fast path.
    if a.shape[1]*int(np.max(abs(a)))*int(max(b.max(), -b.min())) >= 2**53:
        raise OverflowError('Split limb too large')
    return (a @ b.T).astype(np.int64)


def certified_shift(num, den, shape, multipliers):
    """Check a lower shift without trusting the solver or the coupled basis.

    SU(2) invariance guarantees that the central magnetization slice sees
    every distinct eigenvalue. Quantize a candidate Cholesky factor, compute
    its Gram exactly in limbs, and bound the remainder by max row sum.
    """
    k = int(np.prod(shape))
    basis = states(k, k//2)
    n = len(basis)
    unit = 1 << 60
    count = len(placements(shape))
    scaled = (num * unit) // (den * count)
    if max(abs(scaled.ravel())) * count >= unit:
        raise OverflowError('Local term too large')
    # Each floor loses < 1 unit per entry per translated copy.
    mat = central_slice(scaled.astype(np.int64), shape)
    rows = np.arange(n)
    coefs = [round(x*unit) for x in multipliers]
    if abs(coefs[0])+2*sum(map(abs, coefs[1:])) >= unit:
        raise OverflowError('Multiplier range')
    for c, (edge, ref) in zip(coefs[1:], differences(shape), strict=True):
        for (i,j), sign in ((edge, -1), (ref, 1)):
            swapped = basis ^ ((((basis >> i) ^ (basis >> j)) & 1) * ((1 << i) | (1 << j)))
            mat[rows, np.searchsorted(basis, swapped)] += sign*c
    # The shift and factor are proposals only. The integer test below is decisive.
    for margin in (1e-11, 1e-9, 1e-7, 1e-5):
        shift = coefs[0] - round(margin*unit)
        candidate = mat.astype(float)/unit
        candidate[rows, rows] -= shift/unit
        try:
            f = np.linalg.cholesky(candidate)
            break
        except np.linalg.LinAlgError:
            continue
    else:
        raise ValueError('Could not factor shifted matrix')
    del candidate
    hi = np.rint(f * 2**20)
    lo = np.rint((f * 2**20-hi) * 2**20)
    del f
    # Bound each limb contribution to prevent signed int64 overflow.
    if not (np.isfinite(hi).all() and np.max(abs(hi)) <= 2**19 and np.max(abs(lo)) <= 2**19):
        raise OverflowError('Invalid Cholesky limbs')
    if max(np.einsum('ij,ij->i', hi, hi)) >= 2**40:
        raise OverflowError('Gram too large')
    mat[rows, rows] -= shift
    # The high cross terms are exact multiples of 1/unit. The low-low
    # product is floored, hence one additional unit of error per entry.
    worst = 0
    for start in range(0, n, 1024):
        sl = slice(start, start+1024)
        err = mat[sl]
        err -= integer_product(hi[sl], hi) << 20
        err -= integer_product(hi[sl], lo)
        err -= integer_product(lo[sl], hi)
        err -= integer_product(lo[sl], lo) >> 20
        if np.max(abs(err)) >= 2**62//n:
            raise OverflowError('Excessive residual')
        worst = max(worst, int(np.max(np.sum(abs(err), axis=1))))
    penalty = worst + n*(count+1)
    return Fraction(shift-penalty, unit), Fraction(penalty, unit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('witness', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('shape', choices=['3x3','3x4','4x4'])
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    start = time.monotonic()
    shape = tuple(map(int, args.shape.split('x')))
    source = args.witness.read_bytes()
    data = tomllib.loads(source.decode())
    if max(shape) > data['L'] or data['scale'] < 512 or data['scale'] % 512:
        raise ValueError('Incompatible region or scale')
    log(f"L={data['L']} shape={shape} constructing invariant operator")
    num, den = invariant_term(data)
    if casimir(num, 9).any():
        raise ValueError('Non-invariant local matrix')
    out = args.out
    if args.verify_only:
        status = json.loads((out/'status.json').read_text())
        if tuple(status['shape']) != shape:
            raise ValueError('Shape mismatch')
    else:
        out.mkdir(exist_ok=True, parents=True)
        if (out/'status.json').exists() or (out/'overlap.task.gz').exists():
            raise FileExistsError(out)
        status = optimize(np.asarray(num/den, float), shape, out)
    log('Verifying Fourier factors and local shift')
    base, _ = verify(data)
    gain, penalty = certified_shift(num, den, shape, status['multipliers'])
    bound = base + max(0, gain)
    result = {
        'L': data['L'], 'shape': shape, 'witness_sha256': hashlib.sha256(source).hexdigest(),
        'baseline_exact': str(base), 'shift_exact': str(gain), 'shift': float(gain),
        'penalty': float(penalty), 'lower_exact': str(bound), 'lower_approx': float(bound),
        'seconds': time.monotonic()-start, 'peak_rss_bytes': resource.getrusage(0).ru_maxrss*1024,
    }
    if not args.verify_only:
        (out/'verified.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
