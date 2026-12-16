"""One-sided, approximate batch-means limits for fixed-weight measurements."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import t


def compare(summary, batch=10, confidence=0.95):
    data = json.loads(summary.read_text())
    match = re.fullmatch(r"j1j2_square_(\d+)x\1_J1-1_J2-0\.5", data["system"])
    if not match:
        raise ValueError("Expected a square J1=1, J2=0.5 measurement")
    L = int(match[1])
    with summary.with_name("measurement.csv").open() as f:
        values = np.array([float(r["energy"]) for r in csv.DictReader(f)]) / (4 * L**2)
    if len(values) != data["steps"] or not np.isclose(values.mean(), data["energy"] / (4 * L**2),
                                                       atol=1e-10, rtol=0):
        raise ValueError("CSV disagrees with measurement summary")
    if batch < 1 or len(values) % batch or len(values) < 2 * batch or not 0.5 < confidence < 1:
        raise ValueError("Need >=2 equal batches and a one-sided confidence in (0.5,1)")
    means = values.reshape(-1, batch).mean(axis=1)
    se = means.std(ddof=1) / np.sqrt(len(means))
    return {"L": L, "mean": values.mean(), "batches": len(means), "batch_size": batch,
            "standard_error": se, "confidence": confidence,
            "statistical_upper": values.mean() + t.ppf(confidence, len(means)-1) * se}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--confidence", type=float, default=0.95)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
