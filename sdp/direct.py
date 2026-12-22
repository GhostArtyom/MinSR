"""Shared Fourier moments coupled directly to spin multiplicity spaces.

For an even support, scalar products of Pauli vectors over perfect matchings
span the real rotation invariants. A product of disjoint bonds is evaluated
as a product of 2*SWAP-I matrices in the Young representation.
"""

import argparse
import json
import resource
import time
import tomllib
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, product
from math import comb
from pathlib import Path

import mosek as m
import numpy as np
from scipy import sparse
from scipy.linalg import qr

from . import packed
from .overlap import swap
from .solve_fourier11 import build
from .solver_log import log, objectives, stream
from .spin_blocks import adjacent, paths


@lru_cache(None)
def matchings(sites):
    if not sites:
        return ((),)
    return tuple(((sites[0], b), *tail) for b in sites[1:]
                 for tail in matchings(tuple(i for i in sites[1:] if i != b)))


def pairing_image(pairs, image):
    return tuple(sorted(tuple(sorted((image[a], image[b]))) for a, b in pairs))


def mirrors(shape):
    grid = np.arange(np.prod(shape)).reshape(shape)
    return [tuple(grid[::a, ::b].ravel().tolist()) for a, b in product((1, -1), repeat=2)]


def estimate(words, L, shape):
    """Count D2 multiplicities without materializing any spin matrices."""
    k = int(np.prod(shape))
    fixed = [sum(i == a for i, a in enumerate(r)) for r in mirrors(shape)]

    def trace(f, down):
        # A fixed bit string is constant on each transposition.
        pairs = (k-f)//2
        return sum(comb(pairs, i)*comb(f, down-2*i) for i in range(pairs+1) if 0 <= down-2*i <= f)

    dims = []
    for down in range(k//2+1):
        a, b, c, d = [trace(f, down)-trace(f, down-1) for f in fixed]
        for x, y in product((1, -1), repeat=2):
            dim = (a+x*b+y*c+x*y*d)//4
            if dim:
                dims.append(dim)
    packed = sum(n*(n+1)//2 for n in dims)
    links = 1 + sum(bool(embeddings(tuple(i for i, _ in word), L, shape)) for word in words[1:])
    return {'shape': shape, 'max_block': max(dims), 'blocks': len(dims), 'entries': packed,
            'links_with_identity': links, 'dense_link_bytes': 8*packed*links}


@lru_cache(None)
def region_group(L, shape):
    ref = mirrors(shape)
    if shape[1] != L:
        return ref
    # A full row of the torus also admits cyclic column shifts.
    return [tuple(i//L*L+(i+d)%L for i in r) for r in ref for d in range(L)]


def embeddings(sites, L, shape):
    """Ordered lattice images modulo symmetries preserving the rectangle."""
    h, w = shape
    points = [divmod(i, L) for i in sites]
    reflections = region_group(L, shape)
    first = points[0]
    ans = set()
    for s, t, turn in product((1, -1), (1, -1), (0, 1)):
        x = [s*(p[turn]-first[turn]) for p in points]
        y = [t*(p[1-turn]-first[1-turn]) for p in points]
        xs = [[(a+i) % L for a in x] for i in range(h)]
        ys = [[(a+i) % L for a in y] for i in range(w)]
        for a, b in product(xs, ys):
            if max(a) < h and max(b) < w:
                image = tuple(i*w+j for i, j in zip(a, b))
                ans.add(min(tuple(r[p] for p in image) for r in reflections))
    return sorted(ans)


@lru_cache(None)
def contractions(n):
    """Rows are invariant tensors in Cartesian Pauli coordinates."""
    pairs = matchings(tuple(range(n)))
    a = np.zeros((len(pairs), 3**n))
    for i, pairing in enumerate(pairs):
        for labels in product(range(3), repeat=n//2):
            col = sum(c*(3**p+3**q) for c, (p, q) in zip(labels, pairing))
            a[i, col] = 1
    return a


@lru_cache(None)
def projector(n):
    a = contractions(n)
    return np.linalg.pinv(a @ a.T, hermitian=True) @ a


def equivalent_bonds(L, shape):
    """A linearly independent set of local equalities, including unshared words.

    Supports of size 10 or 12 fill both dimensions of a 3x4 region,
    so their embeddings differ only by region symmetries.
    """
    h, w = shape
    ref = region_group(L, shape)
    for n in range(2, h*w+1, 2):
        seen = set()
        for support in combinations(range(h*w), n):
            key = min(tuple(sorted(r[i] for i in support)) for r in ref)
            if key in seen:
                continue
            images = embeddings(tuple(i//w*L+i%w for i in support), L, shape)
            keys = sorted({min(tuple(sorted(r[i] for i in im)) for r in ref) for im in images})
            seen.update(keys)
            if len(images) == 1:
                continue
            if n > 8:
                raise ValueError('Unexpected large overlap')
            pairs = matchings(tuple(range(n)))
            ids = {p: i for i, p in enumerate(pairs)}
            # Work separately per support orbit. Stabilizer averaging is
            # needed because the SDP uses mirror-diagonal density matrices.
            offsets = {s: i*len(pairs) for i, s in enumerate(keys)}

            def coords(p, offsets=offsets, ids=ids):
                sites = sorted(i for edge in p for i in edge)
                target = min(tuple(sorted(r[i] for i in sites)) for r in ref)
                maps = [r for r in ref if tuple(sorted(r[i] for i in sites)) == target]
                return [offsets[target]+ids[pairing_image(p, {i: target.index(r[i]) for i in sites})]
                        for r in maps]

            differences = set()
            for p in pairs:
                copies = sorted({min(pairing_image(pairing_image(p, im), r) for r in ref) for im in images})
                differences.update((copies[0], q) for q in copies[1:])
            if not differences:
                continue
            candidates = sorted(differences)
            a = np.zeros((len(keys)*len(pairs), len(candidates)))
            for j, (p, q) in enumerate(candidates):
                for sign, term in ((1, p), (-1, q)):
                    loc = coords(term)
                    np.add.at(a[:, j], loc, sign/len(loc))
            if n == 8:  # 105 matchings but only 91 independent tensors
                x = contractions(n)
                a = np.vstack([x @ x.T @ b for b in np.vsplit(a, len(keys))])
            _, r, pivot = qr(a, pivoting=True, mode='economic')
            for j in pivot[:np.count_nonzero(abs(r.diagonal()) > 1e-8)]:
                yield candidates[j]


def columns(words, L, shape):
    if shape not in ((3, 3), (3, 4)) or (L < 6 and (L, shape) != (4, (3, 4))):
        raise ValueError('Expected L >= 6 or a full-width 3x4 patch at L=4')
    ref = region_group(L, shape)
    rows = defaultdict(dict)
    rows[()][0] = 1.
    links = [0]
    for col, word in enumerate(words[1:], 1):
        sites, axes = zip(*word)
        images = embeddings(sites, L, shape)
        if not images:
            continue
        n = len(word)
        if n not in (2, 4, 6, 8):
            raise ValueError('Unexpected Fourier support')
        c = projector(n)[:, sum(a*3**i for i, a in enumerate(axes))]
        for p, coef in zip(matchings(tuple(range(n))), c):
            if abs(coef) > 1e-12:
                term = min(pairing_image(pairing_image(p, images[0]), r) for r in ref)
                d = rows[term]
                d[len(links)] = d.get(len(links), 0.) + coef
        links.append(col)
    diffs = list(equivalent_bonds(L, shape))
    for col, (a, b) in enumerate(diffs, len(links)):
        rows[a][col] = 1.
        rows[b][col] = -1.
    if L == shape[1]:
        # sectors() handles the mirrors. Average each dual term over the
        # remaining translations before projecting into those mirror blocks.
        averaged = defaultdict(dict)
        for term, weights in rows.items():
            for shift in ref[:L]:
                image = pairing_image(term, shift)
                row = averaged[min(pairing_image(image, r) for r in mirrors(shape))]
                for col, value in weights.items():
                    row[col] = row.get(col, 0.) + value/L
        rows = averaged
    triples = [(i, j, x) for i, d in enumerate(rows.values()) for j, x in d.items()]
    i, j, x = zip(*triples)
    return links, diffs, list(rows), sparse.csr_matrix((x, (i, j)), shape=(len(rows), len(links)+len(diffs)))


def sectors(shape):
    k = int(np.prod(shape))
    for spin, group in sorted(paths(k).items()):
        swaps = [adjacent(group, i) for i in range(k-1)]
        n = len(group)
        bases = [np.eye(n)]
        for perm in mirrors(shape)[1:3]:
            reflection = np.eye(n)
            for i, j in enumerate(perm):
                if i < j:
                    reflection = swap(swaps, i, j) @ reflection
            refined = []
            for u in bases:
                d, v = np.linalg.eigh(u.T @ reflection @ u)
                if np.max(abs(abs(d)-1)) > 1e-10:
                    raise ValueError('Invalid mirror representation')
                for mask in (d < 0, d > 0):
                    if mask.any():
                        refined.append(u @ v[:, mask])
            bases = refined
        yield spin, swaps, bases


def bond_blocks(swaps, bases, terms, transform):
    n = swaps[0].shape[0]
    ident = sparse.eye(n, format='csr')

    @lru_cache(None)
    def bond(edge):
        return 2*swap(swaps, *edge)-ident

    indices = [np.triu_indices(u.shape[1]) for u in bases]
    packed = [np.empty((len(terms), len(i))) for i, _ in indices]
    for row, term in enumerate(terms):
        op = ident
        for edge in term:
            op = op @ bond(edge)
        # Each product is symmetric because the edges are disjoint.
        for mat, u, (i, j) in zip(packed, bases, indices):
            mat[row] = (u.T @ (op @ u))[i, j]
    for mat, (i, j) in zip(packed, indices):
        mat[:, i != j] *= np.sqrt(2)
        yield (transform.T @ mat).T


def add_cone(task, matrix):
    matrix[abs(matrix) < 1e-12] = 0
    f = sparse.csr_matrix(matrix)
    size = matrix.shape[0]
    offset = task.getnumafe()
    task.appendafes(size)
    task.putafefrowlist(np.arange(offset, offset+size, dtype='int64'), np.diff(f.indptr),
                        f.indptr[:-1].astype('int64'), f.indices, f.data)
    task.appendaccseq(task.appendsvecpsdconedomain(size), offset, None)


def task_dimensions(task):
    return {key: getattr(task, f'getnum{key}')()
            for key in ('var', 'con', 'barvar', 'afe', 'acc', 'anz')}


def check_archive(out, expected, shape):
    path = out/'direct.task.gz'
    with m.Task() as saved:
        saved.readdata(str(path))
        if task_dimensions(saved) != expected or saved.solutiondef(m.soltype.itr):
            raise ValueError('Unexpected dimensions or solution in saved task')
    report = dict(shape=shape, dimensions=expected, bytes=path.stat().st_size,
                  mosek=m.Env.getversion())
    (out/'archive.json').write_text(json.dumps(report, indent=2))
    log(f'Checked direct.task.gz: {report}')


def solve(src, out, shape, threads, use_packed=False, save_only=False, no_line_cross=False):
    start = time.monotonic()
    model = tomllib.loads((src/'model.toml').read_text())
    words = [tuple(divmod(int(p), 3) for p in line.split()) for line in (src/'words.txt').read_text().splitlines()]
    if model['variant'] != 'baseline' or len(words) != model['moments']+1 or words[0]:
        raise ValueError('Expected Fourier-only coefficients and moment labels')
    if shape:
        links, diffs, terms, t = columns(words, model['L'], shape)
    else:
        # Matched Fourier-only control: no local cone or shared multipliers.
        links, diffs, terms, t = [], [], [], sparse.csr_matrix((0, 0))
    out.mkdir(exist_ok=True)
    if (out/'direct.task.gz').exists():
        raise FileExistsError(out)
    (out/'model.toml').write_text((src/'model.toml').read_text())
    log(f'links={len(links)} differences={len(diffs)} bonds={len(terms)}')
    with m.Task() as task:
        task.set_Stream(m.streamtype.log, stream())
        task.putintparam(m.iparam.num_threads, threads)
        if shape:
            task.appendvars(t.shape[1])
            task.putvarboundsliceconst(0, t.shape[1], m.boundkey.fr, 0., 0.)
        with (src/'coefficients.bin').open('rb') as f:
            if use_packed:
                offsets = packed.assemble(task, f, model)
                log(f'Packed Fourier coordinates: {offsets[-1]-offsets[0]}')
            else:
                build(task, f, model)
        if shape:
            task.putcj(0, 1.)
        if shape and model.get('coordinates'):
            # Apply the same T^T to the shared local contributions as to the
            # Fourier coefficients. Local multipliers stay in the Pauli basis.
            transform = sparse.load_npz(src/'coordinates.npz').tocsr()
            local = transform[links[1:], 1:].tocoo()
            task.putaijlist(local.col, local.row+1, local.data)
        else:
            for j, col in enumerate(links[1:], 1):
                task.putaij(col-1, j, 1.)
        dims = []
        for spin, swaps, bases in (sectors(shape) if shape else ()):
            dims.extend(u.shape[1] for u in bases)
            for block in bond_blocks(swaps, bases, terms, t):
                add_cone(task, block)
            log(f'2S={spin} sizes={[u.shape[1] for u in bases]} elapsed={time.monotonic()-start:.2f}')
        if no_line_cross:
            from .line_ablation import constrain, cross_indices
            if use_packed:
                raise ValueError('Line ablation requires native Gram blocks')
            indices = cross_indices(src, model, no_line_cross)
            count = constrain(task, indices, model['blocks'])
            log(f'Fixed {count} {no_line_cross} Gram entries to zero')
        task.writedata(str(out/'direct.task.gz'))
        stamp = time.monotonic()
        log('Saved direct.task.gz')
        if save_only:
            # Release the assembled task before loading the archive for comparison.
            return task_dimensions(task)
        optimize_and_export(task, src, out, model, shape, dims, threads, words, links, diffs,
                            t.shape[1], stamp-start, offsets if use_packed else None,
                            no_line_cross, indices if no_line_cross else None)


def optimize_and_export(task, src, out, model, shape, dims, threads, words, links, diffs,
                        local_size, setup_seconds, offsets=None, no_line_cross=False, indices=None,
                        replay=False):
    use_packed = offsets is not None
    stamp = time.monotonic()
    code = task.optimize()
    sol = m.soltype.itr
    if not task.solutiondef(sol):
        raise RuntimeError(f'No solution: {code}')
    info = task.getsolutioninfo(sol)
    x = np.array(task.getxx(sol))
    status = {'shape': shape, 'sizes': dims, 'L': model['L'], 'threads': threads, 'packed': use_packed,
              'mosek': m.Env.getversion(), 'return_code': str(code), 'status': str(task.getsolsta(sol)),
              'primal': info[0], 'dual': info[6], 'numerical': -info[0], 'moment': -info[6],
              'gap': abs(info[0]-info[6]),
              'sos_violation': max(info[1:6]), 'moment_violation': max(info[7:]),
              ('load_seconds' if replay else 'assembly_seconds'): setup_seconds,
              'solve_seconds': time.monotonic()-stamp,
              'peak_rss_bytes': resource.getrusage(0).ru_maxrss*1024}
    (out/'status.json').write_text(json.dumps(status, indent=2, allow_nan=False))
    log(f"Termination={code}, solution={status['status']}, solve_seconds={status['solve_seconds']:.2f}")
    objectives(info[0], info[6], scale=-1)
    basis = model.get('basis', '')
    if basis.split(':')[0] == 'interaction' or basis.startswith('oit-') or basis in (
        'oil', 'otl', 'itl', 'oitl', 'paths7', 'manhattan3', 'manhattan3-paths',
        'square5', 'square5-paths', 'manhattan4', 'manhattan4-paths', 'manhattan5', 'manhattan5-paths', 'axis4', 'axis4-paths',
    ):
        # The solver minimizes -gamma. Equality multipliers are minus the moments.
        np.save(out/'moments.npy', np.r_[1., -np.asarray(task.gety(sol))])
    grams = []
    with (out/'gram.bin').open('xb') as f:
        for j, n in enumerate(model['blocks']):
            if use_packed:
                z = packed.unpack(x, offsets, j, n)
            else:
                z = np.empty(n*(n+1)//2)
                task.getbarxj(sol, j, z)
            z.tofile(f)
            grams.append(z)
    if no_line_cross:
        from .line_ablation import max_cross

        status.update(line_ablation=no_line_cross, line_cross_equalities=sum(len(h)*len(v) for h,v in indices.values()),
                      max_line_cross=max_cross(grams, indices, model['blocks']))
        (out/'status.json').write_text(json.dumps(status, indent=2, allow_nan=False))
    if 'original_blocks' in model:
        from .global_spin import lift

        lift(grams, src, model, out)
    (out/'local.json').write_text(json.dumps({'shape': shape, 'pair_reduced': model.get('pair_reduced', False),
                                             'words': [words[i] for i in links],
                                             'differences': diffs, 'x': x[:local_size].tolist()}, allow_nan=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('shape', choices=['none', '3x3', '3x4', '4x4'])
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--estimate', action='store_true')
    mode.add_argument('--save-only', action='store_true', help='Write and reload the task without optimizing')
    p.add_argument('--packed', action='store_true', help='Represent Fourier Gram matrices by scalar svec coordinates')
    p.add_argument('--threads', type=int, default=27)
    p.add_argument('--no-line-cross', nargs='?', const='hv', choices=['hv', '2x4', '3x4', 'plaquette'],
                   help='Zero one Gram cross-block (plaquette for oi, otherwise line4)')
    args = p.parse_args()
    shape = () if args.shape == 'none' else tuple(map(int, args.shape.split('x')))
    if args.estimate and not shape:
        p.error('--estimate requires a local region')
    if args.estimate:
        model = tomllib.loads((args.source/'model.toml').read_text())
        words = [tuple(divmod(int(p), 3) for p in line.split())
                 for line in (args.source/'words.txt').read_text().splitlines()]
        result = estimate(words, model['L'], shape)
        args.out.mkdir(exist_ok=True)
        (args.out/'estimate.json').write_text(json.dumps(result, indent=2))
        print(result)
    elif shape == (4, 4):
        p.error('4x4 requires --estimate; dense assembly is disabled')
    else:
        dimensions = solve(args.source, args.out, shape, args.threads, args.packed, args.save_only, args.no_line_cross)
        if args.save_only:
            check_archive(args.out, dimensions, shape)
