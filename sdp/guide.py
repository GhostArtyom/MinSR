"""Use frozen ResNet samples to select diagonal even Pauli directions only."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from .basis import region


def comparison(spins, L, count, seed):
    """Compare independent quartic rows outside a degree-two local basis."""
    def extent(word):
        x, y = zip(*(divmod(i, L) for i in word))
        return max(x)-min(x)+max(y)-min(y)

    words = sorted((w for w in combinations(region(L, '3x3'), 4) if extent(w) <= 3), key=extent)
    if not 1 <= count <= len(words) <= 64:
        raise ValueError('Invalid comparison size')
    z = spins.reshape(-1, L, L).astype(float)
    if not np.all(np.abs(z) == 1):
        raise ValueError('Expected Pauli spins')
    features = np.stack([np.prod([np.roll(z, (-(i//L), -(i%L)), axis=(1, 2))
                                  for i in w], axis=0) for w in words]).reshape(len(words), -1)
    gram = features @ features.T / features.shape[1]
    _, vec = np.linalg.eigh(gram)
    random = np.linalg.qr(np.random.default_rng(seed).normal(size=(len(words), count)))[0]
    result = {}
    for name, rows in [('geometry', np.eye(len(words))), ('random', random.T), ('minsr', vec.T)]:
        weights = np.rint(rows[:count] * 8 / np.max(abs(rows[:count]), axis=1, keepdims=True)).astype(int)
        if np.linalg.matrix_rank(weights) != count:
            raise ValueError('Dependent quantized directions')
        result[name] = {'L': L, 'directions': [[[w, int(c)] for w, c in zip(words, row) if c]
                                              for row in weights],
                        'scores': [float(row @ gram @ row / (row @ row)) for row in weights]}
    return result


def directions(spins, L, count):
    # Z is unchanged by the Marshall rotation. Pool translated patches.
    sites = region(L, "3x3")
    words = [(), *combinations(sites, 2)]
    for x in range(2):
        for y in range(2):
            origin = x * L + y
            words.append((origin, origin + 1, origin + L, origin + L + 1))
    if not 1 <= count <= len(words):
        raise ValueError("Invalid number of directions")
    z = spins.reshape(-1, L, L).astype(float)
    shifted = {i: np.roll(z, (-(i // L), -(i % L)), axis=(1, 2)) for i in sites}
    features = np.stack([np.prod([shifted[i] for i in w], axis=0) if w else np.ones_like(z)
                         for w in words]).reshape(len(words), -1)
    _, vectors = np.linalg.eigh(features @ features.T / features.shape[1])
    result = []
    for vector in vectors.T[:count]:
        weights = np.rint(vector * 4 / np.max(np.abs(vector))).astype(int)
        result.append([[w, int(c)] for w, c in zip(words, weights) if c])
    return result


def main():
    from examples_torch.run_pipeline import Config
    from examples_torch.workflows import _sampler, _system

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--preset", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--thermal", type=int)
    p.add_argument("--sweep", type=int)
    p.add_argument("--count", type=int, default=2)
    p.add_argument('--compare', action='store_true')
    args = p.parse_args()
    config, weights = Config(nsamples=args.samples, device=args.device).network_for_preset(args.preset)
    thermal, sweep = config.sampling(args.thermal, args.sweep, measurement=True)
    _, state = _system(config, True, weights)
    sampler = _sampler(config, state, 2.0, thermal, sweep, None)
    spins = sampler.sweep().spins.cpu().numpy()
    if args.compare:
        args.output.mkdir(parents=True, exist_ok=False)
        np.save(args.output/'spins.npy', spins)
        for name, data in comparison(spins, config.L, args.count, config.seed).items():
            data.update(preset=args.preset, seed=config.seed, samples=args.samples, thermal=thermal, sweep=sweep)
            (args.output/f'{name}.json').write_text(json.dumps(data, indent=2))
            print(name, data['scores'], flush=True)
        return
    selected = directions(spins, config.L, args.count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump({"L": config.L, "preset": args.preset, "seed": config.seed, "samples": args.samples,
                   "thermal": thermal, "sweep": sweep, "directions": selected}, f, indent=2)


if __name__ == "__main__":
    main()
