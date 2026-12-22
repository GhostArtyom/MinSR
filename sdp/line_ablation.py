"""Isolate orientation, geometry or degree cross-blocks of the SOS Gram matrix."""

import tomllib
from pathlib import Path

import mosek as m
import numpy as np


def direction(word):
    if len(word) != 4:
        return 0
    xy = [divmod(p//3, 10) for p in word]
    if len({x for x, _ in xy}) == 1:
        return 1
    if len({y for _, y in xy}) == 1:
        return 2
    raise ValueError('Expected axial lines')


def geometry(word):
    if len(word) != 4:
        return 0
    xy = [divmod(p//3, 10) for p in word]
    dims = sorted(len(set(axis)) for axis in zip(*xy))
    if dims == [1, 4]:
        return 1
    if dims == [2, 2]:
        return 2
    raise ValueError('Expected a line or plaquette')


def cross_indices(src, model, mode='hv'):
    if mode not in ('hv', '2x4', '3x4', 'plaquette'):
        raise ValueError('Unknown line ablation')
    basis = 'oi' if mode == 'plaquette' else 'line4'
    if model['L'] != 10 or model['basis'] != basis or not model.get('coordinates'):
        raise ValueError(f'Expected 10x10 {basis} coordinates')
    # Exported orbit order also indexes the real Fourier basis. Inversion
    # preserves direction. Only the identity drops out at nonzero momentum.
    witness = tomllib.loads((Path(src).parent/'witness.toml').read_text())
    result = {}
    with np.load(src/'lift.npz') as lifts:
        for name in lifts.files:
            block, j = map(int, name.split('_'))
            sector, k = divmod(block, 21)
            words = witness['groups'][sector]['words']
            labels = np.array([geometry(w) if mode == 'plaquette' else
                               direction(w) if mode == 'hv' else
                               2 if len(w) == 4 else int(len(w) == int(mode[0]))
                               for w in words if w or not k])
            u = lifts[name]
            if u.shape != (model['blocks'][j], len(labels)):
                raise ValueError('Orbit labels do not match lift')
            present = np.array([np.any(u[:, labels == i] != 0, axis=1) for i in range(3)])
            if not np.all(present.sum(axis=0) == 1):
                raise ValueError('Spin projection mixes directions')
            h, v = map(np.flatnonzero, present[1:])
            if mode == 'hv' and (not len(h) or len(h) != len(v)):
                raise ValueError('Incomplete orientation pair')
            if len(h) and len(v):
                result[j] = (h, v)
    # Spin multiplicities: 24 pairs (1,1,1), 6 triples (1,3,2,1),
    # and two axial lines (3,6,6,3,1) per momentum.
    expected = {'hv': 1911, 'plaquette': 2*1911, '2x4': 21*24*30, '3x4': 21*6*72}
    if sum(len(h)*len(v) for h,v in result.values()) != expected[mode]:
        raise ValueError('Unexpected spin multiplicities')
    return result


def constrain(task, indices, sizes):
    offset = task.getnumcon()
    count = sum(len(h)*len(v) for h,v in indices.values())
    task.appendcons(count)
    task.putconboundsliceconst(offset, offset+count, m.boundkey.fx, 0., 0.)
    for j, (h, v) in indices.items():
        for a in h:
            for b in v:
                i, k = sorted((int(a), int(b)))
                sym = task.appendsparsesymmat(sizes[j], [k], [i], [.5])
                task.putbaraij(offset, j, [sym], [1.])
                offset += 1
    return count


def max_cross(grams, indices, sizes):
    maximum = 0.
    for j, (h, v) in indices.items():
        a = np.zeros((sizes[j],)*2)
        a[np.triu_indices(sizes[j])] = grams[j]
        maximum = max(maximum, float(np.abs((a+a.T)[np.ix_(h,v)]).max()))
    return maximum
