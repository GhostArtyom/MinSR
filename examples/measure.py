"""
Choose the network from
1: 16 layers, 16 channels every layer, 3x3 kernels 34944 parameters in total
2: 16 layers, 32 channels every layer, 3x3 kernels, 139008 parameters in total
3: 30 layers, 64 channels every layer, 3x3 kernels, 1071488 parameters in total

The variational energies of these networks correspond to the results of ResNet2(MinSR) 
in Fig. 2b
"""

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

if __package__:
    from .run_pipeline import add_config_arguments, get_stage_config
else:
    from run_pipeline import add_config_arguments, get_stage_config

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.8")

import jax
import quantax as qtx
from quantax.symmetry import TotalSz, SpinInverse, C4v
from quantax.utils import create_run, close_run, log_devices, log_progress
from quantax.utils.logger import thermalization_progress

ROOT = Path(__file__).resolve().parents[1]
MEASUREMENT_OUTPUT_DIR = ROOT / "runs" / "measurements"
# Each preset specifies depth, channels, and the matching supplied weights.
NETWORKS = {
    1: (16, 16, "square10x10_1616.eqx"),
    2: (16, 32, "square10x10_1632.eqx"),
    3: (30, 64, "square10x10_3064.eqx"),
}
DEFAULT_NETWORK_IDX = 1


def _measure(
    param_file, preset, *, L, J1, J2, DEPTH, CHANNELS, KERNEL_SIZE, USE_SINH,
    NSAMPLES, STEPS, MAX_PARALLEL, THERMAL_STEPS, SWEEP_STEPS, OUTPUT_DIR,
):
    start_time = perf_counter()
    system_name = f"j1j2_square_{L}x{L}_J1-{J1:g}_J2-{J2:g}"
    run_dir, logger, handler = create_run(OUTPUT_DIR, system_name, "minsr.measure", log_file="measurement.log")
    try:
        logger.info(f"Run directory: {run_dir}")
        logger.info(f"System: {system_name}; periodic boundaries; total Sz=0")
        logger.info(f"Steps={STEPS}; samples={NSAMPLES}; max_parallel={MAX_PARALLEL}; reweight=2.0")
        logger.info(f"Sampling: thermal_steps={THERMAL_STEPS}; sweep_steps={SWEEP_STEPS}")
        logger.info(f"Symmetry: TotalSz(0) + SpinInverse() + C4v()")
        if STEPS < 1 or NSAMPLES < 1 or MAX_PARALLEL < 16:
            raise ValueError("Require STEPS >= 1, NSAMPLES >= 1 and MAX_PARALLEL >= 16 for this symmetry.")
        param_file = Path(param_file).expanduser().resolve()
        preset_label = f"index={preset}; " if preset is not None else ""
        logger.info(f"Network: {preset_label}ResSum(depth={DEPTH}, channels={CHANNELS}, kernel_size={KERNEL_SIZE}, use_sinh={USE_SINH})")
        logger.info(f"Input weights: {param_file.resolve()}")
        if not param_file.is_file():
            raise FileNotFoundError(f"Measurement weights do not exist: {param_file}")
        log_devices(logger, jax.devices())
        qtx.sites.Square(L)
        H = qtx.operator.Heisenberg(J=[J1, J2], n_neighbor=[1, 2], msr=True, device_local=True)
        net = qtx.nn.ResSum(DEPTH, CHANNELS, KERNEL_SIZE, use_sinh=USE_SINH)
        state = qtx.state.Variational(
            net, param_file=param_file, symm=TotalSz() + SpinInverse() + C4v(), max_parallel=MAX_PARALLEL,
        )
        sampler = qtx.sampler.NeighborExchange(
            state, NSAMPLES, thermal_steps=THERMAL_STEPS, sweep_steps=SWEEP_STEPS, n_neighbor=[1, 2],
            thermal_progress=thermalization_progress(logger, start_time),
        )
        jax.block_until_ready(sampler.current_wf)
        energy_data = qtx.utils.DataTracer()
        second_moment_data = qtx.utils.DataTracer()
        fields = ["step", "energy", "second_moment", "mean_energy", "mean_variance", "step_seconds", "elapsed_seconds"]
        with (run_dir / "measurement.csv").open("x", newline="", encoding="utf-8") as data_file:
            writer = csv.DictWriter(data_file, fieldnames=fields)
            writer.writeheader()
            data_file.flush()
            for i in range(STEPS):
                step_start = perf_counter()
                samples = sampler.sweep()
                # return_var=True returns the second moment, not the centered variance.
                energy, second_moment = H.expectation(state, samples, return_var=True)
                energy_data.append(energy)
                second_moment_data.append(second_moment)
                mean_energy = float(energy_data.mean())
                mean_variance = float(second_moment_data.mean()) - mean_energy**2
                step_end = perf_counter()
                writer.writerow(dict(zip(fields, [
                    i + 1, energy, second_moment, mean_energy, mean_variance,
                    step_end - step_start, step_end - start_time,
                ])))
                data_file.flush()
                log_progress(
                    logger, mean_energy, mean_variance, i + 1, STEPS,
                    step_end - step_start, step_end - start_time,
                )

        energy_per_site = mean_energy / (L * L)
        summary = {
            "system": system_name, "network_idx": preset,
            "network": {"depth": DEPTH, "channels": CHANNELS, "kernel_size": KERNEL_SIZE, "use_sinh": USE_SINH},
            "param_file": str(param_file.resolve()), "symmetry": "TotalSz(0) + SpinInverse() + C4v()",
            "nsamples": NSAMPLES, "steps": STEPS, "max_parallel": MAX_PARALLEL,
            "thermal_steps": THERMAL_STEPS, "sweep_steps": SWEEP_STEPS,
            "energy": mean_energy, "energy_per_site": energy_per_site,
            "energy_per_site_spin": energy_per_site / 4, "variance": mean_variance,
            "seconds": perf_counter() - start_time,
        }
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
    except (Exception, KeyboardInterrupt):
        logger.exception(f"Measurement stopped after {perf_counter() - start_time:.2f} s")
        raise
    finally:
        close_run(logger, handler)
    return run_dir


def main(param_file=None, *, network_config=None, network_idx=None, **overrides):
    overrides.setdefault("OUTPUT_DIR", MEASUREMENT_OUTPUT_DIR)
    config = get_stage_config("measure", **overrides)
    if network_config is None and ("DEPTH" in overrides or "CHANNELS" in overrides):
        network_config = (config["DEPTH"], config["CHANNELS"])
    preset = None
    if network_config is None:
        preset = DEFAULT_NETWORK_IDX if network_idx is None else network_idx
        if preset not in NETWORKS:
            raise ValueError("Wrong network index.")
        depth, channels, filename = NETWORKS[preset]
        if param_file is None:
            param_file = ROOT / "params" / filename
    else:
        if network_idx is not None:
            raise ValueError("Use either --network-idx or a custom network, not both.")
        depth, channels = network_config
        if param_file is None:
            raise ValueError("A custom network requires --param-file.")
    config.update(DEPTH=depth, CHANNELS=channels)
    return _measure(param_file, preset, **config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--param-file", type=Path, help="Measure this checkpoint instead of the preset weights.")
    parser.add_argument("--network-idx", type=int, choices=NETWORKS, help=f"Default preset: {DEFAULT_NETWORK_IDX}")
    add_config_arguments(parser, "measure", OUTPUT_DIR=MEASUREMENT_OUTPUT_DIR)
    main(**vars(parser.parse_args()))
