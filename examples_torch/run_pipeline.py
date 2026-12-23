"""Run the PyTorch training, symmetry-projected training and measurement in separate processes."""

import argparse
import importlib
import math
import multiprocessing
import re
from dataclasses import dataclass, replace
from pathlib import Path

# Edit these settings, then run: python -m examples_torch.run_pipeline
ROOT = Path(__file__).resolve().parents[1]
FROM_CHECKPOINT = None  # Set to a training checkpoint to skip the first stage.
ARCHITECTURES = ("ressum", "conv-transformer", "transformer")
RES_SUM_SYMMETRIES = ("external", "spin", "a1", "both")
TRANSFORMER_INPUTS = ("site", "neighbors", "patch", "orbit", "diamond")
TRANSFORMER_ATTENTION = ("standard", "factored")
# Keep lattice and network settings shared. A stage can override nsamples or
# max_parallel, or set thermal_steps and sweep_steps instead of the defaults.
STAGES = {
    "train": {"steps": 4000},
    "train_symm": {"steps": 2000},
    "measure": {"steps": 100},
}


@dataclass(frozen=True)
class Config:
    # Common settings for all three stages.
    L: int = 10
    J1: float = 1.0
    J2: float = 0.5
    depth: int | None = None
    channels: int | None = None
    kernel_size: int = 3
    use_sinh: bool = True
    nsamples: int = 1000
    training_reweight: float = 1.0
    step_size: float = 1e-3
    max_parallel: int | None = None
    projected_forward_batch: int | None = None  # CUDA ResSum uses 4096 for projected sampling when omitted.
    local_energy_forward_batch: int | None = None
    projected_periodic_conv: bool = True  # IEEE FP32 periodic convolution on supported CUDA GPUs.
    projected_local_energy_graph: bool = True  # Replay full batches of connected configurations.
    projected_exchange_graph: bool = True  # Replay compacted CUDA exchange proposals.
    ordinary_periodic_conv: bool = True  # For supported CUDA shapes; does not change the backward pass.
    jacobian_batch: int | None = None
    host_jacobian_cache: bool = True
    experimental_lanczos: bool = False
    seed: int = 2347
    device: str = "cuda"
    output_dir: Path = ROOT / "runs"
    eigh_backend: str | None = None
    ozaki_cublas: Path | str | None = "auto"  # Use the project's cuBLAS library for supported CUDA ResNet training.
    diagnostics: bool = False
    architecture: str = "ressum"
    ressum_symmetry: str = "external"
    ressum_symmetry_version: int = 2
    attention_heads: int = 4
    attention_blocks: int = 1
    built_in_a1: bool = True
    transformer_input: str = "site"
    transformer_attention: str = "standard"
    transformer_ffn_width: int | None = None
    transformer_pool: bool = False

    def __post_init__(self):
        if self.architecture not in ARCHITECTURES:
            raise ValueError(f"Unknown architecture {self.architecture!r}.")
        if self.ressum_symmetry not in RES_SUM_SYMMETRIES:
            raise ValueError(f"Unknown ResSum symmetry {self.ressum_symmetry!r}.")
        if self.ressum_symmetry_version not in (1, 2):
            raise ValueError("ResNet symmetry version must be 1 or 2.")
        if self.ressum_symmetry != "external" and self.architecture != "ressum":
            raise ValueError("--ressum-symmetry requires --architecture ressum.")
        pure_transformer = self.architecture == "transformer"
        has_attention = self.architecture != "ressum"
        if self.depth is None:
            object.__setattr__(self, "depth", 4 if pure_transformer else 16)
        if self.channels is None:
            object.__setattr__(self, "channels", 32 if pure_transformer else 16)
        cuda = str(self.device).partition(":")[0] == "cuda"
        if self.max_parallel is None:
            cap = 32768
            if has_attention:
                cap = 1024 if cuda and self.L <= 10 and self.channels <= 32 and self.attention_heads <= 4 else 128
            object.__setattr__(self, "max_parallel", cap)
        if has_attention and self.jacobian_batch is None and str(self.device).partition(":")[0] == "cpu":
            object.__setattr__(self, "jacobian_batch", 2)
        if self.L < 2 or self.L % 2:
            raise ValueError("This square-lattice example needs an even L with L >= 2.")
        if self.depth < 1 or (not pure_transformer and self.depth % 2):
            raise ValueError("depth must be positive and the number of convolution layers must be even.")
        if min(self.channels, self.nsamples, self.max_parallel) < 1 or (not pure_transformer and self.kernel_size < 1):
            raise ValueError("Network and batch sizes must be positive.")
        if self.training_reweight not in (1.0, 2.0):
            raise ValueError("training_reweight must be 1.0 or 2.0.")
        if pure_transformer and self.channels < 2:
            raise ValueError("Transformer requires at least two channels.")
        if not self.built_in_a1 and not pure_transformer:
            raise ValueError("Disabling built_in_a1 is only available for Transformer.")
        if self.transformer_input not in TRANSFORMER_INPUTS or self.transformer_attention not in TRANSFORMER_ATTENTION:
            raise ValueError("Unknown Transformer input or attention type.")
        if not pure_transformer and (self.transformer_input != "site" or self.transformer_attention != "standard"
                                     or self.transformer_pool):
            raise ValueError("Custom Transformer input, attention and pooling require --architecture transformer.")
        if self.transformer_ffn_width is not None:
            if not pure_transformer:
                raise ValueError("--transformer-ffn-width requires --architecture transformer.")
            if self.transformer_ffn_width < 1:
                raise ValueError("--transformer-ffn-width must be positive.")
        if has_attention:
            if self.attention_heads < 1:
                raise ValueError(f"--attention-heads must be positive, got {self.attention_heads}.")
            if self.channels % self.attention_heads:
                raise ValueError(f"--channels {self.channels} is not divisible by --attention-heads {self.attention_heads}.")
        if self.architecture == "conv-transformer":
            if not 1 <= self.attention_blocks <= max(1, self.depth // 2 - 1):
                raise ValueError("attention_blocks must fit between the convolution residual blocks.")
        elif self.attention_blocks != 1:
            raise ValueError("attention_blocks is only available for ConvTransformer.")
        if self.jacobian_batch is not None and self.jacobian_batch < 1:
            raise ValueError("jacobian_batch must be positive.")
        if self.experimental_lanczos and (self.diagnostics or self.nsamples not in (1000, 10000)):
            raise ValueError("Experimental Lanczos requires 1000 or 10000 samples and diagnostics off.")
        if self.projected_forward_batch is not None and self.projected_forward_batch < 1:
            raise ValueError("projected_forward_batch must be positive.")
        if self.local_energy_forward_batch is not None and not 1 <= self.local_energy_forward_batch <= self.max_parallel:
            raise ValueError("local_energy_forward_batch must be positive and at most max_parallel.")
        if self.eigh_backend not in (None, "default", "cusolver", "magma"):
            raise ValueError("eigh_backend must be default, cusolver, or magma.")
        if self.ozaki_cublas not in (None, "auto") and not cuda:
            raise ValueError("--ozaki-cublas requires a CUDA device.")
        if not all(math.isfinite(x) for x in (self.J1, self.J2, self.step_size)) or self.step_size <= 0:
            raise ValueError("The couplings must be finite and step_size must be finite and positive.")

    @property
    def system(self):
        return f"j1j2_square_{self.L}x{self.L}_J1-{self.J1:g}_J2-{self.J2:g}"

    @property
    def network(self):
        options = {key: getattr(self, key) for key in ("depth", "channels", "kernel_size", "use_sinh")}
        if self.ressum_symmetry != "external":
            options["ressum_symmetry"] = self.ressum_symmetry
            options["ressum_symmetry_version"] = self.ressum_symmetry_version
        if self.architecture == "transformer":
            del options["kernel_size"]
            if not self.built_in_a1:
                options["built_in_a1"] = False
            if self.transformer_input != "site":
                options["transformer_input"] = self.transformer_input
            if self.transformer_attention != "standard":
                options["transformer_attention"] = self.transformer_attention
            if self.transformer_ffn_width is not None:
                options["transformer_ffn_width"] = self.transformer_ffn_width
            if self.transformer_pool:
                options["transformer_pool"] = True
        if self.architecture != "ressum":
            options.update(architecture=self.architecture, attention_heads=self.attention_heads)
        if self.architecture == "conv-transformer" and self.attention_blocks != 1:
            options["attention_blocks"] = self.attention_blocks
        return options

    def sampling(self, thermal_steps, sweep_steps, *, measurement=False):
        thermal_default = 100 if measurement else 20
        sweep_default = 10 if measurement else 2
        thermal_steps = thermal_default * self.L**2 if thermal_steps is None else thermal_steps
        sweep_steps = sweep_default * self.L**2 if sweep_steps is None else sweep_steps
        if min(thermal_steps, sweep_steps) < 0:
            raise ValueError("Thermalization and sweep steps must be nonnegative.")
        return thermal_steps, sweep_steps

    def network_for_preset(self, index):
        depth, channels, filename = PRESETS[index]
        return replace(self, depth=depth, channels=channels), ROOT / "params" / filename


PIPELINE_CONFIG = Config(depth=30, channels=64, eigh_backend="default")


PRESETS = {
    1: (16, 16, "square10x10_1616.eqx"),
    2: (16, 32, "square10x10_1632.eqx"),
    3: (30, 64, "square10x10_3064.eqx"),
}


def add_common_options(parser, defaults=Config()):
    for name in ("L", "J1", "J2", "kernel_size", "nsamples", "step_size", "seed", "device", "output_dir"):
        value = getattr(defaults, name)
        kind = Path if isinstance(value, Path) else type(value)
        flag = name.lower().replace("_", "-")
        parser.add_argument(f"--{flag}", dest=name, type=kind, default=value)
    parser.add_argument("--architecture", choices=ARCHITECTURES, default=defaults.architecture)
    parser.add_argument("--ressum-symmetry", choices=RES_SUM_SYMMETRIES, default=defaults.ressum_symmetry,
                        help="Select ResNet symmetry handling (default: external projection).")
    parser.add_argument("--ressum-symmetry-version", type=int, choices=(1, 2),
                        default=defaults.ressum_symmetry_version,
                        help="Use 1 for older built-in ResNet checkpoints (default: 2).")
    parser.add_argument("--depth", type=int,
                        help=f"Number of convolution layers or Transformer blocks ({defaults.architecture}: {defaults.depth}).")
    parser.add_argument("--channels", type=int,
                        help=f"Feature width ({defaults.architecture}: {defaults.channels}).")
    parser.add_argument("--attention-heads", type=int, default=defaults.attention_heads,
                        help="Number of attention heads (default: 4).")
    parser.add_argument("--attention-blocks", type=int, default=defaults.attention_blocks,
                        help="Global attention blocks inserted into ConvTransformer (default: 1).")
    parser.add_argument("--built-in-a1", action=argparse.BooleanOptionalAction, default=defaults.built_in_a1,
                        help="Share Transformer biases across C4v. Disable to project in symmetry training and measurement.")
    parser.add_argument("--transformer-input", choices=TRANSFORMER_INPUTS, default=defaults.transformer_input,
                        help="Use spins, neighbors, plaquettes, 3 × 3 patterns or spin-even 13-site diamonds.")
    parser.add_argument("--transformer-pool", action=argparse.BooleanOptionalAction, default=defaults.transformer_pool,
                        help="Pool spatial tokens before applying the amplitude nonlinearity.")
    parser.add_argument("--transformer-attention", choices=TRANSFORMER_ATTENTION, default=defaults.transformer_attention,
                        help="Use standard attention or learned displacement weights shared across configurations.")
    parser.add_argument("--transformer-ffn-width", type=int, default=defaults.transformer_ffn_width,
                        help="Transformer feed-forward hidden width (default: twice the feature width).")
    parser.add_argument("--max-parallel", type=int,
                        help="Maximum forward batch in orbit members (ResSum: 32768, "
                             "small CUDA attention models: 1024, other attention models: 128).")
    parser.add_argument("--projected-forward-batch", type=int, default=defaults.projected_forward_batch,
                        help="Set the projected CUDA sampling batch in orbit members.")
    parser.add_argument("--local-energy-forward-batch", type=int, default=defaults.local_energy_forward_batch,
                        help="Set the local-energy forward batch in orbit members (CUDA default: 4096).")
    parser.add_argument("--jacobian-batch", type=int,
                        help="Samples per MinSR derivative batch (CUDA training default: 1000).")
    parser.add_argument("--eigh-backend", choices=("default", "cusolver", "magma"), default=defaults.eigh_backend,
                        help="Select the CUDA linear algebra backend for the training process.")
    parser.add_argument("--projected-periodic-conv", action=argparse.BooleanOptionalAction,
                        default=defaults.projected_periodic_conv)
    parser.add_argument("--projected-local-energy-graph", action=argparse.BooleanOptionalAction,
                        default=defaults.projected_local_energy_graph,
                        help="Replay local-energy batches in projected training and in ordinary Transformer training.")
    parser.add_argument("--projected-exchange-graph", action=argparse.BooleanOptionalAction,
                        default=defaults.projected_exchange_graph)
    parser.add_argument("--ordinary-periodic-conv", action=argparse.BooleanOptionalAction,
                        default=defaults.ordinary_periodic_conv)
    parser.add_argument("--use-sinh", action=argparse.BooleanOptionalAction, default=defaults.use_sinh)
    parser.add_argument("--diagnostics", action="store_true", default=defaults.diagnostics,
                        help="Record step metrics, rolling training snapshots and numerical events.")


def add_sampling_options(parser):
    parser.add_argument("--thermal-steps", type=int)
    parser.add_argument("--sweep-steps", type=int)


def add_training_options(parser, defaults=Config()):
    parser.add_argument("--experimental-lanczos", action="store_true", default=defaults.experimental_lanczos,
                        help="Benchmark adaptive FP64 Lanczos with fallback to the full eigensolver.")
    parser.add_argument("--host-jacobian-cache", action=argparse.BooleanOptionalAction,
                        default=defaults.host_jacobian_cache, help="Allow CPU Jacobian storage as a last resort.")
    parser.add_argument("--reweight", dest="training_reweight", type=float, choices=(1.0, 2.0),
                        default=defaults.training_reweight, help="Sampling exponent during training.")
    add_gram_options(parser, defaults)


def add_gram_options(parser, defaults):
    gram = parser.add_mutually_exclusive_group()
    gram.add_argument("--ozaki-cublas", default=defaults.ozaki_cublas,
                      help="Explicit cuBLAS 13.10+ library path for blockwise FP64 Ozaki DSYRK.")
    gram.add_argument("--no-ozaki", dest="ozaki_cublas", action="store_const", const=None,
                      help="Use native Gram multiplication.")


def _stage_options(stage, config, steps):
    overrides = STAGES[stage].copy()
    length = overrides.pop("steps")
    steps = length if steps is None else steps
    if steps < 1:
        raise ValueError(f"{stage}: steps must be positive.")
    thermal = overrides.pop("thermal_steps", None)
    sweep = overrides.pop("sweep_steps", None)
    config = replace(config, **overrides) if overrides else config
    thermal, sweep = config.sampling(thermal, sweep, measurement=stage == "measure")
    return config, {"steps": steps, "thermal_steps": thermal, "sweep_steps": sweep}


def _worker(stage, connection, checkpoint, config, options):
    module = importlib.import_module(f"examples_torch.{stage}")
    steps = options["steps"]
    with connection:
        if stage == "train":
            run = module.main(config=config, param_file=checkpoint, **options)
            result = run / f"params_{steps}.pt"
        elif stage == "train_symm":
            run = module.main(checkpoint, config=config, **options)
            result = run / f"params_symm_{steps + options.get('resume_step', 0)}.pt"
        else:
            run = module.main(checkpoint, config=config, **options)
            result = run / "summary.json"
        if not result.is_file():
            raise RuntimeError(f"{stage} did not produce {result}.")
        connection.send(result)


def _run_stage(stage, checkpoint, config, options):
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(stage, sender, checkpoint, config, options))
    with receiver, sender:
        print(f"Starting {stage}...", flush=True)
        process.start()
        sender.close()
        try:
            try:
                result = receiver.recv()
            except EOFError:
                result = None
            process.join()
            if process.exitcode or result is None:
                raise RuntimeError(f"{stage} failed (exit code {process.exitcode}).")
            return result
        finally:
            if process.is_alive():
                process.terminate()
                process.join()
            process.close()


def main(config=None, *, steps=None, symm_steps=None, measure_steps=None, from_checkpoint=FROM_CHECKPOINT,
         initial_weights=None, resume_in_place=False, resume_latest=None):
    if initial_weights is not None and from_checkpoint is not None:
        raise ValueError("Choose either initial weights or a checkpoint for symmetry training.")
    if resume_in_place and (from_checkpoint is None or symm_steps is None):
        raise ValueError("--resume-in-place requires --from-checkpoint and the remaining --symm-steps.")
    config = PIPELINE_CONFIG if config is None else config
    stages = {
        stage: _stage_options(stage, config, length)
        for stage, length in (("train", steps), ("train_symm", symm_steps), ("measure", measure_steps))
    }
    resume_symm = False
    if resume_latest is not None:
        if config.diagnostics:
            raise ValueError("--resume-latest does not support --diagnostics.")
        if initial_weights is not None or from_checkpoint is not None:
            raise ValueError("--resume-latest cannot be combined with explicit weights.")
        directory = Path(resume_latest).expanduser().resolve()
        resume_symm = (directory / "training_symm.log").is_file()
        if resume_symm == (directory / "training.log").is_file():
            raise ValueError("Specify a run directory containing exactly one training log.")
        if (symm_steps if resume_symm else steps) is None:
            raise ValueError("Specify the target total with --symm-steps or --steps for the resumed stage.")
        stages["train_symm" if resume_symm else "train"][1]["resume_latest"] = directory
    if resume_symm:
        checkpoint = None
    elif from_checkpoint is None:
        checkpoint = _run_stage("train", initial_weights, *stages["train"])
        print(f"Training checkpoint: {checkpoint}", flush=True)
    else:
        checkpoint = Path(from_checkpoint).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Training weights do not exist: {checkpoint}")
    symm_config, symm_options = stages["train_symm"]
    if resume_in_place:
        match = re.fullmatch(r"params_symm_([1-9]\d*)\.pt", checkpoint.name)
        if match is None:
            raise ValueError("--resume-in-place requires a params_symm_<step>.pt checkpoint.")
        symm_options["resume_step"] = int(match[1])
    if config.diagnostics and from_checkpoint is None:
        symm_options["diagnostics_file"] = checkpoint.parent / "diagnostics.csv"
    checkpoint = _run_stage("train_symm", checkpoint, symm_config, symm_options)
    print(f"Symmetry checkpoint: {checkpoint}", flush=True)
    measure_config, measure_options = stages["measure"]
    if config.diagnostics:
        measure_options["diagnostics_file"] = symm_options.get(
            "diagnostics_file", checkpoint.parent / "diagnostics.csv",
        )
    summary = _run_stage("measure", checkpoint, measure_config, measure_options)
    print(f"Measurement summary: {summary}", flush=True)
    return summary.parent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_options(parser, PIPELINE_CONFIG)
    add_training_options(parser, PIPELINE_CONFIG)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--symm-steps", type=int)
    parser.add_argument("--measure-steps", type=int)
    parser.add_argument("--resume-in-place", action="store_true",
                        help="Append remaining symmetry steps to the checkpoint's original run.")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--resume-latest", type=Path,
                         help="Resume the newest valid weights in a training directory; steps are target totals.")
    weights.add_argument("--from-checkpoint", type=Path, default=FROM_CHECKPOINT,
                         help="Skip ordinary training and load these weights for symmetry training.")
    weights.add_argument("--initial-weights", type=Path,
                         help="Load these weights before the first ordinary training step.")
    args = vars(parser.parse_args())
    controls = {key: args.pop(key) for key in (
        "steps", "symm_steps", "measure_steps", "from_checkpoint", "initial_weights", "resume_in_place", "resume_latest",
    )}
    if args["architecture"] == PIPELINE_CONFIG.architecture:
        for key in ("depth", "channels", "max_parallel", "jacobian_batch"):
            if args[key] is None:
                args[key] = getattr(PIPELINE_CONFIG, key)
    try:
        config = Config(**args)
    except ValueError as exc:
        parser.error(str(exc))
    main(config, **controls)
