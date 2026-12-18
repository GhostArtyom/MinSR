"""Local test operators, not the global Wang hierarchy (see julia/)."""

from collections import defaultdict
from itertools import combinations, product

from .lattice import site
from .pauli import parity


def region(L, name):
    if name == "corner":
        points = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (2, 2)]
    elif name == "notch":
        points = [p for p in product(range(3), repeat=2) if p != (0, 2)]
    elif name == "disjoint":
        if L < 4:
            raise ValueError("Disjoint plaquettes require L >= 4")
        points = [(x+d, y+d) for d in (0, 2) for x,y in product(range(2), repeat=2)]
    else:
        h, w = map(int, name.split("x"))
        if not 1 <= h <= L or not 1 <= w <= L:
            raise ValueError("The region must fit inside the square")
        points = product(range(h), range(w))
    return tuple(site(L, x, y) for x, y in points)


def supports(L, sites, degree, radius):
    for order in range(1, degree + 1):
        for group in combinations(sites, order):
            x, y = zip(*(divmod(i, L) for i in group))
            width, height = max(x) - min(x), max(y) - min(y)
            if order == 2 and max(width, height) > radius:
                continue
            if order == 3 and width + height != 2:
                continue
            if order == 4 and (width, height) != (1, 1):
                continue
            yield group


def exchange(pair, singlet=False):
    # Overall scaling is irrelevant to Gram positivity.
    terms = {tuple((i, a) for i in pair): (-1 if singlet else 1) for a in range(3)}
    if singlet:
        terms[()] = 1
    return terms


def local_basis(L, patch, degree, radius, basis, directions):
    blocks = defaultdict(list)
    blocks[0].append({(): 1})
    for group in supports(L, region(L, patch), degree, radius):
        if basis != "pauli":
            if len(group) == 2:
                blocks[0].append(exchange(group, basis == "singlet"))
                if basis == "su2":
                    # One component each of the spin-1 antisymmetric tensor
                    # and spin-2 symmetric traceless tensor (spin-0 above).
                    i, j = group
                    for rank, sign in ((1, -1), (2, 1)):
                        blocks[rank].append({((i, 0), (j, 1)): 1, ((i, 1), (j, 0)): sign})
            elif basis == "su2" and len(group) == 1:
                blocks[1].append({((group[0], 2),): 1j})
            continue
        for axes in product(range(3), repeat=len(group)):
            word = tuple(zip(group, axes))
            p = parity(word)
            # Odd-weight rows multiplied by i make all surviving entries real.
            blocks[min(p, 7 ^ p)].append({word: 1j if len(word) % 2 else 1})
    for terms in directions:
        operator = {}
        for sites, c in terms:
            if (type(c) is not int or not 0 < abs(c) <= 32 or len(sites) not in (0, 2, 4)
                    or sorted(set(sites)) != list(sites)
                    or any(type(i) is not int or not 0 <= i < L**2 for i in sites)):
                raise ValueError("Expected small integer coefficients and distinct ordered sites")
            operator[tuple((i, 2) for i in sites)] = c
        if not 1 <= len(operator) <= 64:
            raise ValueError("Expected 1 to 64 terms per direction")
        blocks[0].append(operator)
    return blocks
