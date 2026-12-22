"""Compress Fourier blocks, keeping a lift for the real-space SOS check."""

import argparse
import shutil
import tomllib
from pathlib import Path

import numpy as np
from scipy import sparse

from .joint import read_matrix, write_matrix
from .solver_log import log


def lift(grams, src, model, out):
    """Undo the congruences before exporting an ordinary Fourier witness."""
    with np.load(src/'lift.npz') as maps, (out/'lifted.bin').open('xb') as f:
        seen = []
        for b, n in enumerate(model['original_blocks']):
            full = np.zeros((n, n))
            for key in maps.files:
                block, j = map(int, key.split('_'))
                if block != b:
                    continue
                seen.append(j)
                u = maps[key]
                m = model['blocks'][j]
                a = np.zeros((m, m))
                a[np.triu_indices(m)] = grams[j]
                full += u.T @ (a + np.triu(a, 1).T) @ u
            full[np.triu_indices(n)].tofile(f)
        if seen != list(range(len(model['blocks']))):
            raise ValueError('Incomplete lift')


def split(src, dst):
    text = (src/'model.toml').read_text()
    meta = tomllib.loads(text)
    if meta['L'] != 10 or not meta['pair_reduced'] or len(meta['blocks']) != 42:
        raise ValueError('Expected two reduced sectors for L=10')
    dst.mkdir()
    shutil.copyfile(src/'words.txt', dst/'words.txt')
    sizes, lifts = [], {}
    spectra = [([], []) for _ in range(21)]
    rng = np.random.default_rng(881)
    y = rng.normal(size=meta['moments']+1)
    with (src/'spin.bin').open('rb') as rotation, (src/'coefficients.bin').open('rb') as f, \
            (dst/'coefficients.bin').open('xb') as g:
        np.fromfile(f, np.float64, meta['moments']).tofile(g)
        for b, n in enumerate(meta['blocks']):
            label, k = divmod(b, 21)
            a = read_matrix(f, n, len(y))
            x = (a @ y).reshape(n, n).T
            orig, reduced = spectra[k]
            orig.extend(np.tile(np.linalg.eigvalsh(x), 1 if label == 0 else 3))
            # Reconstruct both triangles before taking the congruence.
            order = np.arange(n*n).reshape(n, n)
            full = a[np.minimum(order, order.T).ravel(), :]
            for spin in range(label, 5, 2):
                m = int(np.fromfile(rotation, np.int64, 1)[0])
                u = np.fromfile(rotation, np.float64, n*m).reshape(m, n)
                if not m:
                    continue
                u[abs(u) < 1e-12] = 0
                lifts[f'{b}_{len(sizes)}'] = u
                sizes.append(m)
                t = sparse.csr_matrix(u)
                block = sparse.kron(t, t, format='csr') @ full
                i, j = np.triu_indices(m)
                mask = np.zeros(m*m)
                mask[i*m+j] = 1
                block = sparse.diags(mask) @ block
                write_matrix(g, block)
                z = (block @ y).reshape(m, m).T
                reduced.extend(np.tile(np.linalg.eigvalsh(z), 2*spin+1))
            if label:
                momentum = [(i, j) for i in range(6) for j in range(i + 1)][k]
                np.testing.assert_allclose(
                    np.sort(orig), np.sort(reduced), atol=1e-8, rtol=0,
                    err_msg=f'Spin spectrum mismatch at k={momentum}, source blocks {k} and {b}',
                )
        if rotation.read(1) or f.read(1):
            raise ValueError('Trailing data')
    np.savez(dst/'lift.npz', **lifts)
    (dst/'model.toml').write_text(text.replace('blocks = ', 'original_blocks = ') + f'blocks = {sizes}\n')
    log(f'Checked 21 spectra; {len(sizes)} blocks, largest {max(sizes)}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src', type=Path)
    p.add_argument('dst', type=Path)
    args = p.parse_args()
    split(args.src, args.dst)
