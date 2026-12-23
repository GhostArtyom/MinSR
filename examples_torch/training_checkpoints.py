"""Training weight retention and recovery, independent of sampler state."""

import math
import pickle
import re
import zipfile

import torch

from quantax_torch.state.checkpoint import load_checkpoint


def checkpoint_kind(step, total, symmetric):
    if step == total or step % 100 == 0:
        return "permanent"
    if symmetric and step % 10 == 0:
        return "rolling"
    return None


def _candidates(run, suffix):
    pattern = re.compile(rf"params{suffix}_([1-9]\d*)\.pt")
    return sorted(((int(m[1]), path) for path in run.glob(f"params{suffix}_*.pt")
                   if (m := pattern.fullmatch(path.name)) and not path.is_symlink()), reverse=True)


def _read(path):
    try:
        data = load_checkpoint(path)
    except (OSError, EOFError, ValueError, RuntimeError, AttributeError, IndexError, pickle.UnpicklingError,
            zipfile.BadZipFile):
        return None
    if not isinstance(data.get('metadata'), dict) or not isinstance(data.get('state_dicts'), list):
        return None
    return data


def prune_rolling(run, step):
    # Never infer disposability from the filename: an old final step may be a multiple of ten.
    retained = 0
    for n, path in _candidates(run, '_symm'):
        if n > step or n % 100 == 0 or n % 10:
            continue
        data = _read(path)
        if data is None:
            continue
        meta = data['metadata']
        if meta.get('step') == n and meta.get('checkpoint_kind') == 'rolling':
            retained += 1
            if retained > 3:
                path.unlink()


def latest_checkpoint(run, suffix, state, expected, logged_steps):
    schemas = [net.state_dict() for net in state.ansatz]
    for step, path in _candidates(run, suffix):
        if step > logged_steps:
            continue
        data = _read(path)
        if data is None:
            continue
        meta = data['metadata']
        if meta.get('step') != step or any(meta.get(key) != value for key, value in expected.items()):
            raise ValueError(f'Incompatible training metadata in {path}.')
        weights = data['state_dicts']
        if len(weights) != len(schemas):
            continue
        if all(isinstance(w, dict) and w.keys() == schema.keys() and all(
                isinstance(w[k], torch.Tensor) and w[k].shape == t.shape and w[k].dtype == t.dtype
                and torch.isfinite(w[k]).all() for k, t in schema.items())
               for w, schema in zip(weights, schemas, strict=True)):
            return step, path
    raise ValueError(f'No valid checkpoint with a matching training log in {run}.')


def training_trace(log_file):
    progress = re.compile(r' E=([^,]+), Var=([^,]+), (\d+)/\d+, [^,]+, ([^,]+)$')
    restart = re.compile(r' Resuming from params(?:_symm)?_(\d+)\.pt at step ')
    rows = []
    with log_file.open(encoding='utf-8') as log:
        for line in log:
            if match := restart.search(line):
                del rows[int(match[1]):]
            elif match := progress.search(line):
                energy, variance, step, elapsed = match.groups()
                row = float(energy), float(variance), float(elapsed)
                if int(step) != len(rows) + 1 or not all(map(math.isfinite, row)):
                    raise ValueError(f'Invalid training trace in {log_file} at step {step}.')
                rows.append(row)
    return rows
