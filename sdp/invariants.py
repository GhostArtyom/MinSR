"""Exact spin-one tensor ranks and sparse eight-site moment relations."""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product


def images(sites, L, shape, origin=False):
    """Ordered images in a rectangle under torus translations and D4."""
    h, w = shape
    pts = [divmod(i, L) for i in sites]
    for t, a, b in product((0, 1), (1, -1), (1, -1)):
        xs = [a*(p[t]-pts[0][t]) for p in pts]
        ys = [b*(p[1-t]-pts[0][1-t]) for p in pts]
        offsets = {(-i % L, -j % L) for i, j in zip(xs, ys)} if origin else product(range(h), range(w))
        for x, y in offsets:
            rows = [(x+i) % L for i in xs]
            if max(rows) >= h:
                continue
            cols = [(y+i) % L for i in ys]
            if max(cols) < w:
                yield tuple(i*w+j for i, j in zip(rows, cols))


@lru_cache(None)
def singlet_trace(perm):
    # A cycle of length d contributes z^-d + 1 + z^d. The weight-zero
    # trace minus the weight-one trace isolates the spin-zero irrep.
    unseen = set(range(len(perm)))
    c = Counter({0: 1})
    while unseen:
        p = min(unseen)
        d = 0
        while p in unseen:
            unseen.remove(p)
            p = perm[p]
            d += 1
        old, c = c, Counter()
        for j, v in old.items():
            for step in (-d, 0, d):
                c[j+step] += v
    return c[0]-c[1]


def dimension(sites, copies):
    stabilizer = {tuple(sites.index(i) for i in im) for im in copies if sorted(im) == list(sites)}
    n, rem = divmod(sum(map(singlet_trace, stabilizer)), len(stabilizer))
    assert not rem
    return n


def counts(L, shape, group):
    """Count invariant coordinates before/after matching translated supports."""
    h, w = shape
    for n in range(2, h*w+1, 2):
        local = shared = 0
        seen, placed = set(), set()
        for sites in combinations(range(h*w), n):
            if sites in seen:
                continue
            copies = {tuple(g[i] for i in sites) for g in group}
            seen.update(tuple(sorted(im)) for im in copies)
            local += dimension(sites, copies)
            if sites not in placed:
                src = tuple(i//w*L+i%w for i in sites)
                all_copies = set(images(src, L, shape))
                placed.update(tuple(sorted(im)) for im in all_copies)
                shared += dimension(sites, all_copies)
        yield n, local, local-shared


def eliminate(rows):
    """Sparse exact row reduction; express dependent rows in original pivots."""
    pivots = {}
    for i, row in rows:
        r, expr = dict(row), {i: 1}
        while r:
            k = min(r)
            if k not in pivots:
                pivots[k] = r, expr
                break
            base, source = pivots[k]
            factor = Fraction(r[k], base[k])
            for v, u in ((r, base), (expr, source)):
                for j, x in u.items():
                    v[j] = v.get(j, 0)-factor*x
                    if not v[j]:
                        del v[j]
        else:
            assert expr.pop(i) == 1
            yield i, {j: -x for j, x in expr.items()}


def eighth(L, words):
    """Group eight-point correlations by support, then average over its stabilizer."""
    from .direct import matchings, pairing_image

    groups = defaultdict(list)
    for i, word in enumerate(words):
        if len(word) != 8:
            continue
        sites, axes = zip(*word)
        # A lexicographically minimal support always contains the origin.
        copies = set(images(sites, L, (L, L), origin=True))
        support = min(tuple(sorted(im)) for im in copies if 0 in im)
        maps = [tuple(support.index(j) for j in im) for im in copies if tuple(sorted(im)) == support]
        row = Counter(pairing_image(p, g) for p in matchings(tuple(range(8)))
                      if all(axes[a] == axes[b] for a, b in p) for g in maps)
        if not row:
            raise ValueError('Expected even axis counts')
        groups[support].append((i, row))
    for rows in groups.values():
        yield from eliminate(sorted(rows, key=lambda item: (len(item[1]), words[item[0]])))
