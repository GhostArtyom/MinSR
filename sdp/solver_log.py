"""Timestamp human-readable SDP output without altering machine-readable data."""

import sys
from datetime import datetime


def stamp():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S,%f')[:-3] + ' '


def log(message):
    print(f'{stamp()}{message}', flush=True)


def stream():
    """MOSEK can supply several lines or just part of one per callback."""
    start = True

    def write(chunk):
        nonlocal start
        for line in chunk.splitlines(keepends=True):
            if start and line.strip():
                sys.stdout.write(stamp())
            sys.stdout.write(line)
            start = line.endswith(('\r', '\n'))
        sys.stdout.flush()

    return write


def objectives(primal, dual, *, scale=1., label='spin/site'):
    if scale != 1:
        log(f'MOSEK raw: primal={primal:.16g} dual={dual:.16g} abs_gap={abs(primal-dual):.6e}')
    p, d = scale*primal, scale*dual
    log(f'{label}: primal={p:.16g} dual={d:.16g} abs_gap={abs(p-d):.6e}')
