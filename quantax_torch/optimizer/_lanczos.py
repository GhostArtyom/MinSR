"""Experimental real FP64 MinSR Krylov solve. Never selected by default."""

import math

import numpy as np
import torch
from scipy.linalg import eigh_tridiagonal, solve_banded

from .solver import minsr_pinv_eig


def _projection(alpha, beta):
    # Apply the same x**5 / (x**6 + cutoff**6) as _get_eigs_inv via
    # the three conjugate pairs of roots, without forming powers of T.
    n = len(alpha)
    largest = eigh_tridiagonal(alpha, beta[:-1], eigvals_only=True, select='i',
                               select_range=(n - 1, n - 1))[0]
    cutoff = largest * 1e-12
    if cutoff <= 0:
        raise ValueError('Degenerate projected Gram')
    bands = np.zeros((3, n), dtype=np.complex128)
    bands[0, 1:] = bands[2, :-1] = beta[:-1]
    rhs = np.zeros(n)
    rhs[0] = 1
    coefficients = np.zeros(n)
    residual = 0.0
    for angle in (1, 3, 5):
        bands[1] = alpha - cutoff * np.exp(1j * np.pi * angle / 6)
        y = solve_banded((1, 1), bands, rhs)
        coefficients += y.real / 3
        residual = max(residual, abs(beta[-1] * y[-1]))
    return coefficients, residual, cutoff


def adaptive_lanczos(*, start=1024, interval=256, limit=3072, tolerance=1e-5):
    """Opt-in MinSR solver for a real PSD Gram and one RHS, with diagnostics.

    Check both the projected shifted-system residuals and successive dual
    vectors. These are convergence indicators, not forward-error bounds.
    Preserve the reference solver on small systems, breakdown or timeout
    of the dimension budget. Only the default soft filter is supported.
    """
    if not 2 <= start < limit or interval < 1 or not 0 < tolerance < 1:
        raise ValueError('Invalid Lanczos dimensions or tolerance.')
    reference = minsr_pinv_eig()

    @torch.no_grad()
    def solve(matrix, rhs):
        history = []

        def fallback(reason):
            return reference(matrix, rhs), dict(backend='eigh', reason=reason, checks=history)

        if (matrix.dtype != torch.float64 or rhs.dtype != torch.float64 or rhs.ndim != 1
                or len(rhs) <= limit or matrix.shape != (len(rhs), len(rhs))):
            return fallback('shape or dtype')
        norm = rhs.norm()
        if not bool(torch.isfinite(norm) & (norm > 0) & torch.linalg.vector_norm(matrix, ord=float('inf')).isfinite()):
            return fallback('zero or nonfinite input')
        basis = matrix.new_empty((limit, len(rhs)))
        tri = matrix.new_empty((2, limit))
        basis[0].copy_(rhs / norm)
        previous = None
        for i in range(limit):
            q = basis[i]
            work = matrix.mv(q)
            tri[0, i] = q.dot(work)
            work -= tri[0, i] * q
            if i:
                work -= tri[1, i - 1] * basis[i - 1]
            n = i + 1
            active = basis[:n]
            for _ in range(2):
                work -= active.mT.mv(active.mv(work))
            tri[1, i] = work.norm()
            if n < limit:
                basis[n].copy_(work / tri[1, i].clamp_min(torch.finfo(matrix.dtype).tiny))
            if n < start or ((n - start) % interval and n != limit):
                continue
            alpha, beta = tri[:, :n].cpu().numpy()
            if not np.isfinite(alpha).all() or not np.isfinite(beta).all() or np.any(beta <= 0):
                return fallback('breakdown')
            try:
                coeff, residual, cutoff = _projection(alpha, beta)
            except (ValueError, np.linalg.LinAlgError):
                return fallback('projection failed')
            change = None
            if previous is not None:
                old, old_cutoff = previous
                change = np.linalg.norm(coeff - np.pad(old, (0, n - len(old)))) / max(np.linalg.norm(coeff), 1e-300)
                change = max(float(change), abs(old_cutoff / cutoff - 1))
            history.append(dict(dimension=n, residual=float(residual), change=change))
            if change is not None and math.isfinite(change) and change <= tolerance and residual <= tolerance:
                result = active.mT.mv(torch.as_tensor(coeff, device=matrix.device)) * norm
                if bool(result.isfinite().all()):
                    return result, dict(backend='lanczos', dimension=n, checks=history)
                return fallback('nonfinite solution')
            previous = coeff, cutoff
        return fallback('dimension limit')

    return solve
