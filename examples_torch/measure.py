import argparse
from pathlib import Path

from .run_pipeline import Config, PRESETS, ROOT, add_common_options, add_sampling_options


MEASUREMENT_CONFIG = Config(output_dir=ROOT / "runs" / "measurements")


def main(param_file=None, config=None, *, network_idx=None, steps=100,
         thermal_steps=None, sweep_steps=None, diagnostics_file=None, thermal_checkpoint=None):
    from .workflows import measure

    config = MEASUREMENT_CONFIG if config is None else config
    if config.architecture != "ressum" and (param_file is None or network_idx is not None):
        raise ValueError(f"Use --param-file for {config.architecture}. --network-idx selects a bundled ResSum.")
    if config.ressum_symmetry != "external" and (param_file is None or network_idx is not None):
        raise ValueError("Use --param-file with a matching built-in ResSum checkpoint.")
    if network_idx is not None or param_file is None:
        network_idx = 1 if network_idx is None else network_idx
        config, bundled_weights = config.network_for_preset(network_idx)
        if param_file is None:
            param_file = bundled_weights
    return measure(config, steps=steps, param_file=param_file, preset=network_idx,
                   thermal_steps=thermal_steps, sweep_steps=sweep_steps, diagnostics_file=diagnostics_file,
                   thermal_checkpoint=thermal_checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure energy and variance at fixed weights.")
    add_common_options(parser, MEASUREMENT_CONFIG)
    add_sampling_options(parser)
    parser.add_argument("--param-file", type=Path)
    parser.add_argument("--network-idx", type=int, choices=PRESETS)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--thermal-checkpoint", type=Path,
                        help="Restore saved thermalized chains and RNG state for the same measurement configuration.")
    args = vars(parser.parse_args())
    controls = {key: args.pop(key) for key in ("param_file", "network_idx", "steps", "thermal_steps", "sweep_steps",
                                              "thermal_checkpoint")}
    print(main(config=Config(**args), **controls))
