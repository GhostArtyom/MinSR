"""Sample Linux solver memory externally, including time spent inside native solvers."""

import argparse
import csv
import os
import time
from datetime import datetime
from pathlib import Path


def cgroup_memory(group):
    for name in ("current", "peak", "swap.current", "swap.peak"):
        try:
            yield int((group / f"memory.{name}").read_text())
        except (OSError, ValueError):
            yield None


def monitor(pid, output, interval=60, resume=False):
    proc = Path(f"/proc/{pid}")
    start = (proc / "stat").read_text().rsplit(") ", 1)[1].split()[19]
    t0 = int(start) / os.sysconf("SC_CLK_TCK")
    group = next((Path("/sys/fs/cgroup") / line[3:].lstrip("/")
                  for line in (proc / "cgroup").read_text().splitlines() if line.startswith("0::")), None)
    header = ["timestamp", "pid", "elapsed_s", "rss_bytes", "peak_rss_bytes", "swap_bytes",
              "group_bytes", "group_peak_bytes", "group_swap_bytes", "group_swap_peak_bytes"]
    if resume:
        with output.open(newline="") as f:
            reader = csv.reader(f)
            if next(reader) != header or next(reader)[1] != str(pid):
                raise ValueError("Cannot append samples for a different solver")
    with output.open("a" if resume else "x", newline="", buffering=1) as f:
        writer = csv.writer(f)
        if not resume:
            writer.writerow(header)
        while True:
            try:
                status = (proc / "status").read_text().splitlines()
                fields = (proc / "stat").read_text().rsplit(") ", 1)[1].split()
            except (FileNotFoundError, ProcessLookupError):
                return
            if fields[0] == "Z" or fields[19] != start:
                return
            metrics = {line.split(":")[0]: int(line.split()[1])*1024 for line in status
                       if line.startswith(("VmRSS:", "VmHWM:", "VmSwap:"))}
            elapsed = round(time.clock_gettime(time.CLOCK_BOOTTIME) - t0, 2)
            writer.writerow([datetime.now().astimezone().isoformat(timespec="seconds"), pid, elapsed,
                             metrics.get("VmRSS"), metrics.get("VmHWM"), metrics.get("VmSwap"),
                             *(cgroup_memory(group) if group else (None,) * 4)])
            if interval == 0:
                return
            time.sleep(interval)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pid", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--resume", action="store_true")
    monitor(**vars(p.parse_args()))
