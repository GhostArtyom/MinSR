"""Bounded single-thread lanes for the fixed bond-space comparison on Linux."""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from threading import Lock

from .solver_log import log


def cases(family):
    spaces = ["both", "full", "vector", "scalar"]
    if family == "11":
        spaces.insert(0, "graph")
    for rdm in (False, True):
        for mode in spaces:
            yield f"{family}-{mode}-{'rdm' if rdm else 'none'}", mode, rdm


def result(folder):
    data = json.loads((folder / "summary.json").read_text())
    selected = folder / "refined" if data["selected"] == "refined" else folder
    verified = json.loads((selected / "verified.json").read_text())
    value = Fraction(verified["lower_exact"])
    if not (
        (folder / "direct.task.gz").stat().st_size
        and data["status"] == "solsta.optimal"
        and data["threads"] == 1
        and data["lower_exact"] == verified["lower_exact"]
        and data["certified_floor_8"] == f"{(value * 10**8 // 1) / 1e8:.8f}"
        and abs(data["reconstructed"] - data["moment"]) < 1e-8
        and data["minimum"] >= -1e-5
        and verified.get("spectrum_error", 0) < 1e-10
    ):
        raise ValueError(f"Invalid result in {folder}")
    keys = "numerical certified_floor_8 gap sos_violation moment_violation residual_l1 moments largest solve_seconds elapsed peak_rss_bytes return_code status selected".split()
    return dict(run=folder.name, **{k: data[k] for k in keys})


def queue(root, deadline):
    lock = Lock()
    results = {}
    errors = []

    def record(name):
        row = result(root / name)
        with lock:
            results[name] = row
            tmp = root / "results.tmp"
            with tmp.open("w") as f:
                csvout = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                csvout.writeheader()
                csvout.writerows(results[key] for key in sorted(results))
            tmp.replace(root / "results.csv")
            log(f"VERIFIED {name} Certified={row['certified_floor_8']}")

    def execute(name, cpu, gb, module, args):
        remaining = int(deadline - time.time())
        if remaining < 120 or (root / "STOP").exists():
            raise RuntimeError("Deadline or STOP")
        cmd = [
            "systemd-run",
            "--user",
            "--wait",
            f"--unit={root.name}-{name}",
            f"--working-directory={Path.cwd()}",
            "-p",
            f"MemoryMax={gb}G",
            "-p",
            "MemorySwapMax=0",
            "-p",
            f"RuntimeMaxSec={remaining}",
            "-p",
            f"StandardOutput=file:{root}/{name}.log",
            "-p",
            "StandardError=inherit",
            "-E",
            f"PATH={os.environ['PATH']}",
            "-E",
            "OPENBLAS_NUM_THREADS=1",
            "-E",
            "OMP_NUM_THREADS=1",
            "-E",
            "JULIA_NUM_THREADS=1",
            "taskset",
            "-c",
            str(cpu),
            sys.executable,
            "-u",
            "-m",
            module,
            *map(str, args),
        ]
        log(f"START {name} cpu={cpu} limit={gb}GiB log={root}/{name}.log")
        with (root / f"{name}.service").open("x") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        log(f"EXIT {name} {rc}")
        if rc:
            raise RuntimeError(f"service exit {rc}")

    def lane(family, cpu, gb):
        if family == "all":
            try:
                execute("prepall", cpu, gb, "sdp.bond_space", [root / family, family])
            except Exception as exc:
                log(f"FAILED prepall {exc}")
                errors.append("prepall")
                return
        for name, mode, rdm in cases(family):
            if time.time() + 120 >= deadline or (root / "STOP").exists():
                errors.append(name)
                log(f"STOP before {name}")
                return
            try:
                if not (root / name).exists():
                    execute(
                        name,
                        cpu,
                        gb,
                        "sdp.bond_run",
                        [root / family / mode, root / name]
                        + (["--rdm"] if rdm else []),
                    )
                record(name)
            except Exception as exc:
                errors.append(name)
                log(f"FAILED {name} {exc}")
        log(f"LANE_END {family}")

    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [
            pool.submit(lane, *spec)
            for spec in [("11", 6, 22), ("22", 10, 22), ("12", 8, 36)]
        ]
        for task in tasks[:2]:
            task.result()
        # Two heavy lanes may overlap only after both smaller lanes exited.
        pool.submit(lane, "all", 12, 60).result()
        tasks[2].result()
    log(f"QUEUE_END verified={len(results)} failures={errors}")
    if errors or len(results) != 34:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("deadline", type=int)
    args = p.parse_args()
    queue(args.root.resolve(), args.deadline)
