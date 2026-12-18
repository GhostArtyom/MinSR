"""Equivalent SOS model using scalar svec coordinates and affine PSD cones."""

import mosek as m
import numpy as np
from scipy import sparse

from .joint import read_matrix


def pack(a, n):
    """Compress column-major lower triangles; maintain the trace inner product."""
    j, i = np.triu_indices(n)
    if a.shape[0] != n*n or np.any(a.indices % n < a.indices // n):
        raise ValueError('Expected lower-triangular Fourier coefficients')
    scale = np.where(i == j, 1., np.sqrt(2.))
    return (sparse.diags(scale) @ a[j*n+i, :]).tocsc()


def assemble(task, stream, model):
    """Append z=svec(Q) after local multipliers. Return offsets for Gram export."""
    count = model['moments']
    rhs = np.fromfile(stream, np.float64, count)
    if rhs.size != count or not np.isfinite(rhs).all():
        raise ValueError('Invalid objective coefficients')
    task.appendcons(count)
    task.putconboundslice(0, count, [m.boundkey.fx]*count, rhs, rhs)
    task.putobjsense(m.objsense.minimize)
    offsets = [task.getnumvar()]
    for n in model['blocks']:
        a = pack(read_matrix(stream, n, count+1), n)
        if not np.isfinite(a.data).all():
            raise ValueError('Nonfinite packed coefficient')
        start, size = offsets[-1], a.shape[0]
        offsets.append(start+size)
        task.appendvars(size)
        task.putvarboundsliceconst(start, start+size, m.boundkey.fr, 0., 0.)
        task.putcslice(start, start+size, a[:, 0].toarray().ravel())
        # Each new column of the linear system is a row of the packed matrix.
        row = a[:, 1:].tocsr()
        ptr = row.indptr.astype(np.int64)
        task.putacolslice(start, start+size, ptr[:-1], ptr[1:], row.indices, row.data)
        offset = task.getnumafe()
        task.appendafes(size)
        task.putafefrowlist(np.arange(offset, offset+size, dtype=np.int64), np.ones(size, dtype=np.int32),
                            np.arange(size, dtype=np.int64), np.arange(start, start+size, dtype=np.int32),
                            np.ones(size))
        task.appendaccseq(task.appendsvecpsdconedomain(size), offset, None)
    if stream.read(1):
        raise ValueError('Trailing Fourier coefficients')
    return offsets


def unpack(x, offsets, j, n):
    i, k = np.triu_indices(n)
    return x[offsets[j]:offsets[j+1]] / np.where(i == k, 1., np.sqrt(2.))
