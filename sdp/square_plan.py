"""Sparse bond-polynomial assembly and memory preflight for the 16-site joint SDP."""

import argparse
import json
import resource
import tomllib
from itertools import combinations
from pathlib import Path

from scipy import sparse

from .direct import matchings, pairing_image, projector
from .invariants import counts, images
from .solver_log import log
from .square_blocks import dimensions, square_group


def canonical(term, group):
    return min(pairing_image(term, g) for g in group)


def differences(L, group):
    """Spanning set, before removing linear dependencies of high-order matchings."""
    for n in range(2, 17, 2):
        seen = set()
        for support in combinations(range(16), n):
            if support in seen:
                continue
            sites = tuple(i//4*L+i%4 for i in support)
            copies = set(images(sites, L, (4, 4)))
            seen.update(tuple(sorted(im)) for im in copies)
            # Mod out the square group before enumerating matchings. In
            # particular, supports of size 14 and 16 need no enumeration.
            reps = {min(tuple(g[i] for i in im) for g in group) for im in copies}
            if len(reps) == 1:
                continue
            done = set()
            for pairs in matchings(tuple(range(n))):
                terms = sorted({canonical(pairing_image(pairs, im), group) for im in reps})
                if terms[0] in done:
                    continue
                done.add(terms[0])
                for term in terms[1:]:
                    yield terms[0], term


def prepare(src, out):
    meta = tomllib.loads((src/'model.toml').read_text())
    L = meta['L']
    if L not in (6, 8, 10) or meta['variant'] != 'baseline':
        raise ValueError('Expected square Fourier coefficients for L=6,8,10')
    out.mkdir()
    group = square_group(4)
    ranks = list(counts(L, (4, 4), group))
    dims = [d for spin in range(0, 17, 2) for d in dimensions(4, spin).values()]
    entries = sum(n*(n+1)//2 for n in dims)
    if entries != 1+sum(n for _, n, _ in ranks):
        raise ValueError('Local invariant count disagrees with D4 decomposition')
    terms, ix, values, ptr = {}, [], [], [0]

    def add(term, value):
        ix.append(terms.setdefault(term, len(terms)))
        values.append(value)

    links = []
    for col, line in enumerate((src/'words.txt').read_text().splitlines()):
        sites = tuple(int(i)//3 for i in line.split())
        if not sites:
            add((), 1)
        else:
            image = next(images(sites, L, (4, 4)), None)
            if image is None:
                continue
            index = sum(int(i)%3*3**j for j, i in enumerate(line.split()))
            c = projector(len(sites))[:, index]
            for pairs, x in zip(matchings(tuple(range(len(sites)))), c, strict=True):
                if abs(x) > 1e-12:
                    add(canonical(pairing_image(pairs, image), group), x)
        links.append(col)
        ptr.append(len(ix))
    log(f'Shared columns including identity: {len(links)}')
    for a, b in differences(L, group):
        add(a, 1)
        add(b, -1)
        ptr.append(len(ix))
    t = sparse.csc_matrix((values, ix, ptr), shape=(len(terms), len(ptr)-1))
    t.sum_duplicates()
    sparse.save_npz(out/'polynomials.npz', t)
    (out/'columns.json').write_text(json.dumps({'links': links, 'terms': list(terms)}))
    equalities = sum(r for _, _, r in ranks)
    result = {'L': L, 'ranks': ranks, 'blocks': dims, 'entries': entries, 'links': len(links),
              'independent_equalities': equalities, 'spanning_equalities': t.shape[1]-len(links),
              'nnz': t.nnz, 'sparse_bytes': t.data.nbytes+t.indices.nbytes+t.indptr.nbytes,
              'dense_bytes': 8*entries*(equalities+len(links)),
              'peak_rss_bytes': resource.getrusage(0).ru_maxrss*1024}
    (out/'summary.json').write_text(json.dumps(result, indent=2))
    log(f'Preflight: {result}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    prepare(args.src, args.out)
