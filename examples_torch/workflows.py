import csv
import json
import os
from dataclasses import replace
from functools import partial
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import quantax_torch as qtx
from quantax_torch.nn._cuda_support import periodic_cuda_issue
from quantax_torch.nn.transformer import _fused_attention_shape
from quantax_torch.sampler.metropolis import _counted_exchange_forward
from quantax_torch.utils import (
    DataTracer, close_run, create_run, log_devices, log_progress, save_training_plots, setup_plot_font,
)
from quantax_torch.utils.logger import thermalization_progress
from .diagnostics import StepDiagnostics
from .training_checkpoints import checkpoint_kind, latest_checkpoint, prune_rolling, training_trace
from .thermal_checkpoint import (
    measurement_signature, read_thermal_checkpoint, restore_thermal_checkpoint, save_thermal_checkpoint,
)


NETWORKS = {
    "ressum": qtx.nn.ResSum,
    "conv-transformer": qtx.nn.ConvTransformer,
    "transformer": qtx.nn.Transformer,
}

_CUDA_JACOBIAN_BATCH = 1000
_CUDA_LOCAL_ENERGY_BATCH = 4096
_CUDA_SAMPLING_BATCH = 4096


def _periodic_forward_issue(config, device, symmetric):
    if config.architecture == "transformer":
        return "requires a convolution trunk"
    if not (config.projected_periodic_conv if symmetric else config.ordinary_periodic_conv):
        return "disabled"
    issue = periodic_cuda_issue(device)
    if issue is not None:
        return issue
    if qtx.get_params_dtype() != torch.float32 or torch.is_autocast_enabled("cuda"):
        return "requires FP32 without autocast"
    if config.architecture == "conv-transformer" and (config.channels > 64 or config.kernel_size > 5):
        return "shape outside tuned range"
    # Leave ordinary shapes outside the tuned channel tiles to channels-last cuDNN.
    plain_shape = ((config.kernel_size == 2 and 8 <= config.channels <= 64)
                   or (config.kernel_size >= 3 and config.channels % 16 == 0))
    if not symmetric and not plain_shape:
        return "shape outside tuned range"
    return None


def _cuda_inference(config, device, symmetric):
    if config.architecture != "ressum":
        if (periodic_cuda_issue(device) is not None or qtx.get_params_dtype() != torch.float32
                or torch.is_autocast_enabled("cuda")):
            return None
        from quantax_torch.nn._attention_cuda import (
            conv_attention_forward, conv_transformer_forward, transformer_forward,
        )

        if config.architecture == "transformer":
            if config.L == 10 or config.transformer_input != "site" or config.transformer_attention != "standard":
                return transformer_forward
            return None
        if _periodic_forward_issue(config, device, symmetric) is None:
            return conv_transformer_forward
        attention_shape = _fused_attention_shape(config.L**2, config.channels // config.attention_heads)
        return conv_attention_forward if attention_shape else None
    if _periodic_forward_issue(config, device, symmetric) is not None:
        return None
    from quantax_torch.nn._periodic_cuda import res_sum_forward

    return res_sum_forward


def _local_energy_graph_issue(config, inference):
    if not config.projected_local_energy_graph:
        return "disabled"
    if inference is None:
        return "no capture-compatible forward"
    return None


def _hamiltonian(config, device, symmetric, inference):
    replay = symmetric or config.architecture != "ressum" or _uses_builtin_a1(config)
    local_energy_graph = replay and _local_energy_graph_issue(config, inference) is None
    tune_local_energy = config.architecture == "ressum" and (
        (not symmetric and device.type == "cuda")
        or (local_energy_graph and config.projected_forward_batch is None)
    )
    return qtx.operator.Heisenberg(
        J=[config.J1, config.J2], n_neighbor=[1, 2], msr=True,
        local_energy_graph=local_energy_graph,
        reuse_local_energy_pool=local_energy_graph,
        tune_local_energy=tune_local_energy,
        local_energy_forward_batch=config.local_energy_forward_batch,
    )


def _ensure_square_lattice(length):
    try:
        lattice = qtx.get_sites()
    except RuntimeError:
        lattice = None
    if (type(lattice) is qtx.sites.Grid and lattice.shape == (length, length, 1)
            and not lattice.is_fermion and lattice.pbc.all()
            and np.array_equal(lattice.basis_vectors, np.eye(2))
            and not lattice.site_offsets.any()
            and np.array_equal(lattice.coord, lattice.xyz_from_index[:, :2])):
        return
    qtx.sites.Square(length)


def _uses_builtin_a1(config):
    return (config.architecture == "transformer" and config.built_in_a1
            or config.ressum_symmetry in ("a1", "both"))


def _uses_builtin_spin(config):
    return config.ressum_symmetry in ("spin", "both") or config.transformer_input == "diamond"


def _system(config, symmetric, checkpoint=None, *, local_energy_default=None, resume_step=0):
    device = torch.device(config.device)
    constructor = NETWORKS[config.architecture]
    has_attention = config.architecture != "ressum"
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Select --device cpu for a CPU run.")
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
    qtx.set_random_seed(config.seed)
    _ensure_square_lattice(config.L)
    inference = _cuda_inference(config, device, symmetric)
    symm = qtx.symmetry.TotalSz()
    if symmetric:
        if not _uses_builtin_spin(config):
            symm += qtx.symmetry.SpinInverse()
        if not _uses_builtin_a1(config):
            symm += qtx.symmetry.C4v()
    if config.local_energy_forward_batch is not None and config.local_energy_forward_batch % symm.nsymm:
        raise ValueError(f"local_energy_forward_batch must be a multiple of the orbit size {symm.nsymm}.")
    if has_attention:
        options = config.network
        options.pop("architecture")
        generator = torch.Generator().manual_seed(config.seed)
        net = constructor(**options, generator=generator)
    elif device.type == "cuda" and checkpoint is None:
        # Keep initialization draws from advancing the sampler's generator.
        generator = torch.Generator(device=device).manual_seed(config.seed)
        net = constructor(**config.network, device=device, generator=generator)
    else:
        net = constructor(**config.network)
    directions = getattr(net, "direction_count", 1)
    if local_energy_default is not None and device.type == "cuda" and config.local_energy_forward_batch is None:
        limit = min(config.max_parallel, local_energy_default // directions)
        if config.architecture == "transformer" and _local_energy_graph_issue(config, inference) is None:
            limit = min(limit, 512)
        batch = limit - limit % symm.nsymm
        if batch < symm.nsymm:
            raise ValueError("max_parallel must fit at least one symmetry orbit.")
        config = replace(config, local_energy_forward_batch=batch)
    hamiltonian = _hamiltonian(config, device, symmetric, inference)
    if device.type == "cuda" and not symmetric and config.architecture != "transformer":
        net.to(memory_format=torch.channels_last)
    if has_attention:
        inference_batch = config.projected_forward_batch if symmetric else None
    elif symmetric and device.type == "cuda":
        inference_batch = config.projected_forward_batch or max(_CUDA_SAMPLING_BATCH // directions, symm.nsymm)
    else:
        inference_batch = _CUDA_SAMPLING_BATCH // directions if inference is not None else None
    state = qtx.state.Variational(
        net, symm=symm, max_parallel=config.max_parallel, device=device, inference_batch=inference_batch,
        inference_fn=inference,
    )
    if checkpoint is not None:
        if checkpoint.suffix == ".eqx":
            if config.ressum_symmetry != "external":
                raise ValueError(f"ResSum mode {config.ressum_symmetry!r} requires a matching PyTorch .pt checkpoint.")
            if has_attention:
                raise ValueError(f"{constructor.__name__} requires a PyTorch .pt checkpoint.")
            qtx.state.load_res_sum_eqx(checkpoint, net)
        else:
            metadata = state.load(checkpoint)
            if resume_step and (metadata.get("step") != resume_step or metadata.get("system") != config.system
                                or metadata.get("symmetry") != _sector(config, symmetric)):
                raise ValueError(f"Checkpoint {checkpoint} does not match the requested training stage and step.")
            network = metadata.get("network")
            if network is not None and network.get("ressum_symmetry", "external") != "external":
                network = {"ressum_symmetry_version": 1} | network
            if (network is not None or has_attention) and network != config.network:
                raise ValueError(f"Checkpoint network {network} does not match {config.network}.")
            if has_attention and metadata.get("L") != config.L:
                raise ValueError(f"Checkpoint lattice size {metadata.get('L')} does not match {config.L}.")
    return hamiltonian, state


@torch.no_grad()
def _retry_local_energy(state, hamiltonian, evaluate, samples, logger):
    batch = getattr(hamiltonian, "_fixed_forward_batch", None)
    if state.device.type != "cuda" or batch is None:
        return evaluate(samples)

    initial = batch
    previous_batch = hamiltonian._local_energy_batch
    maximum = state._maximum.clone()
    try:
        while True:
            try:
                return evaluate(samples)
            except torch.cuda.OutOfMemoryError:
                if batch == state.nsymm:
                    raise
            batch = max(1, batch // state.nsymm // 2) * state.nsymm
            logger.warning(f"CUDA local energy out of memory. Retrying with {batch} inputs/batch.")
            hamiltonian._fixed_forward_batch = batch
            if hamiltonian._local_energy_workspaces is not None:
                hamiltonian._local_energy_workspaces.clear()
            state._maximum.copy_(maximum)
            torch.cuda.empty_cache()
    except BaseException:
        hamiltonian._fixed_forward_batch = initial
        hamiltonian._local_energy_batch = previous_batch
        if hamiltonian._local_energy_workspaces is not None:
            hamiltonian._local_energy_workspaces.clear()
        state._maximum.copy_(maximum)
        raise


def _checkpoint(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Input weights do not exist: {path}")
    return path


def _sector(config, symmetric):
    sector = "TotalSz(0)"
    if _uses_builtin_spin(config):
        sector += " + SpinInverse(even, built-in)"
    elif symmetric:
        sector += " + SpinInverse()"
    if _uses_builtin_a1(config):
        return f"{sector} + C4v(A1, built-in)"
    return f"{sector} + C4v()" if symmetric else sector


def _header(logger, config, state, steps, thermal, sweep, symmetric, reweight, checkpoint=None):
    logger.info(f"System: {config.system} | periodic boundaries | total Sz=0")
    logger.info(
        f"Steps={steps:d} | samples={config.nsamples:d} | max_parallel={config.max_parallel:d} | reweight={reweight:g}"
    )
    logger.info(f"Sampling: thermal_steps={thermal:d} | sweep_steps={sweep:d}")
    has_attention = config.architecture != "ressum"
    if state.device.type == "cuda" and has_attention:
        if state.inference_fn is None or torch.are_deterministic_algorithms_enabled():
            forward = "PyTorch eager"
        elif config.architecture == "transformer":
            if config.transformer_attention == "factored":
                forward = "PyTorch factored attention"
            elif config.L == 10 and config.transformer_input != "patch":
                forward = "IEEE FP32 with PyTorch softmax order"
            else:
                forward = "PyTorch standard attention"
        else:
            attention = _fused_attention_shape(config.L**2, config.channels // config.attention_heads)
            forward = "fused IEEE FP32 attention" if attention else "PyTorch attention"
            if _periodic_forward_issue(config, state.device, symmetric) is None:
                forward += " + periodic IEEE FP32 convolution"
        logger.info(f"CUDA forward: {forward} | cap={state.forward_batch} inputs")
    elif state.device.type == "cuda":
        forward = "periodic IEEE FP32"
        if state.inference_fn is None:
            reason = _periodic_forward_issue(config, state.device, symmetric)
            forward = f"cuDNN ({reason})"
        elif config.ressum_symmetry_version == 1:
            if config.ressum_symmetry == "spin":
                forward = "cuDNN stem and refinement + periodic IEEE FP32 residual blocks"
            elif config.ressum_symmetry in ("a1", "both"):
                forward = "cuDNN square-symmetric convolutions"
        elif config.ressum_symmetry in ("spin", "both"):
            forward = "cuDNN bond-input convolution + periodic IEEE FP32 convolutions"
        batch = f" | cap={state.forward_batch} inputs" if state.inference_batch is not None else ""
        logger.info(f"CUDA forward: {forward}{batch}")
    network = "ResNet" if config.architecture == "ressum" else NETWORKS[config.architecture].__name__
    logger.info(f"Network: {network} {config.network}")
    directions = getattr(state.ansatz[0], "direction_count", 1)
    detail = f" | internal lattice directions={directions}" if directions > 1 else ""
    logger.info(f"Symmetry: {_sector(config, symmetric)} | evaluated orbit size={state.nsymm}{detail}")
    logger.info(f"PyTorch {torch.__version__} | seed={config.seed:d}")
    if checkpoint is not None:
        logger.info(f"Input weights: {checkpoint}")
    elif state.device.type == "cuda" and not has_attention:
        logger.info(f"Initial weights: generated on {state.device}")
    else:
        logger.info("Initial weights: generated on CPU")
    log_devices(logger, [state.device])


def _sampler(config, state, reweight, thermal, sweep, thermal_progress, *, initial_spins=None):
    compact = state.device.type == "cuda" and (
        config.architecture != "ressum" or config.ressum_symmetry != "external"
        or state.nsymm > 1 or _counted_exchange_forward(state) is not None
    )
    graph = config.architecture in ("ressum", "conv-transformer") and (
        config.projected_exchange_graph or (state.nsymm == 1 and not _uses_builtin_a1(config))
    )
    return qtx.sampler.NeighborExchange(
        state, config.nsamples, reweight=reweight, n_neighbor=[1, 2], thermal_steps=thermal, sweep_steps=sweep,
        initial_spins=initial_spins,
        cuda_graph=graph,
        skip_unchanged=compact,
        thermal_progress=thermal_progress,
    )


def _log_cuda_paths(logger, config, state, sampler, hamiltonian, optimizer=None):
    if state.device.type != "cuda":
        return
    if sampler._compact_key is not None:
        capacity = getattr(sampler._cuda_graph, "capacity", None)
        detail = f" | {capacity} chains/group" if capacity is not None else ""
        logger.info(f"CUDA sampling: compacted graph{detail}")
    elif sampler._cuda_graph is not None:
        logger.info("CUDA sampling: graph")
    elif sampler._bounded_replay is not None and sampler._bounded_replay.graph is not None:
        logger.info(f"CUDA sampling: compacted graph | {sampler._bounded_replay.capacity} changed chains/group")
    elif sampler._forward_replay is not None and sampler._forward_replay.graph is not None:
        logger.info(f"CUDA sampling: eager compaction + forward graph | {sampler._forward_replay.capacity} inputs")
    elif config.architecture != "ressum":
        logger.info("CUDA sampling: eager compacted")
    elif state.nsymm > 1:
        if not config.projected_exchange_graph:
            reason = "graph disabled"
        elif state.inference_fn is None:
            reason = "no periodic forward"
        else:
            reason = "no graph"
        logger.info(f"CUDA sampling: eager compacted ({reason})")
    elif config.ressum_symmetry != "external":
        logger.info("CUDA sampling: eager compacted")
    if getattr(hamiltonian, "_local_energy_graph_used", False):
        graph = "cached graph" if hamiltonian._local_energy_workspaces else "graph"
        batch = hamiltonian._local_energy_batch or state.forward_batch // state.nsymm
        if state.nsymm == 1 and hamiltonian._local_energy_batch is None:
            batch = min(batch, 2048)
        logger.info(f"CUDA local energy: {graph} | {batch * state.nsymm} orbit members/batch")
    elif state.nsymm > 1:
        reason = _local_energy_graph_issue(config, state.inference_fn)
        detail = f" ({reason})" if reason is not None else ""
        batch = getattr(hamiltonian, "_local_energy_batch", None)
        if batch is not None:
            batch *= state.nsymm
        size = f" | {batch} orbit members/batch" if batch is not None else ""
        logger.info(f"CUDA local energy: eager{detail}{size}")
    elif (batch := getattr(hamiltonian, "_local_energy_batch", None)) is not None:
        logger.info(f"CUDA local energy: eager | {batch} inputs/batch")
    if optimizer is not None:
        optimizer.log_backends(logger)


def train(config, *, steps, param_file=None, symmetric=False, thermal_steps=None, sweep_steps=None,
          diagnostics_file=None, resume_step=0, resume_latest=None):
    if steps < 1:
        raise ValueError("steps must be positive.")
    if resume_latest is not None and (param_file is not None or resume_step or config.diagnostics):
        raise ValueError("Latest recovery requires a run directory without explicit weights or diagnostics.")
    if symmetric and param_file is None and resume_latest is None:
        raise ValueError("Symmetry-projected training requires --param-file.")
    if resume_step and (resume_step < 0 or not symmetric or Path(param_file).suffix != ".pt"):
        raise ValueError("In-place continuation requires a PyTorch symmetry training checkpoint.")
    checkpoint = None if param_file is None else _checkpoint(param_file)
    thermal, sweep = config.sampling(thermal_steps, sweep_steps)
    suffix = "_symm" if symmetric else ""
    start = perf_counter()
    log_name = f"training{suffix}.log"
    resume_dir = checkpoint.parent if resume_step else resume_latest
    run, logger, handler = create_run(config.output_dir, config.system, f"minsr.torch.train{suffix}",
                                      log_file=log_name, resume_dir=resume_dir)
    print(f"Stage log: {run / log_name}", flush=True)
    previous_backend = None
    stage_started = resume_dir is None
    try:
        energies, variances = DataTracer(), DataTracer()
        elapsed_before_resume = 0.0
        total_steps = steps + resume_step
        if symmetric and "MINSR_SYMM_MEMORY_FRACTION" in os.environ:
            fraction = float(os.environ["MINSR_SYMM_MEMORY_FRACTION"])
            torch.cuda.set_per_process_memory_fraction(fraction, torch.device(config.device))
            logger.info(f"Symmetry CUDA allocator fraction: {fraction}")
        hamiltonian, state = _system(config, symmetric, checkpoint, local_energy_default=_CUDA_LOCAL_ENERGY_BATCH,
                                     resume_step=resume_step)
        if resume_dir is not None:
            rows = training_trace(run / log_name)
            if resume_latest is not None:
                expected = dict(network=config.network, L=config.L, system=config.system,
                                symmetry=_sector(config, symmetric), reweight=config.training_reweight)
                resume_step, checkpoint = latest_checkpoint(run, suffix, state, expected, len(rows))
                if total_steps <= resume_step:
                    raise ValueError(f"Target {total_steps} must exceed checkpoint step {resume_step}.")
                state.load(checkpoint)
            elif len(rows) != resume_step:
                raise ValueError(f"Training log does not end at checkpoint step {resume_step}.")
            for energy, variance, elapsed_before_resume in rows[:resume_step]:
                energies.append(energy)
                variances.append(variance)
        cuda = state.device.type == "cuda"
        ozaki_cublas = config.ozaki_cublas
        if ozaki_cublas == "auto" and config.architecture != "ressum":
            ozaki_cublas = None
        if cuda:
            previous_backend = torch.backends.cuda.preferred_linalg_library()
            torch.backends.cuda.preferred_linalg_library(config.eigh_backend or "default")
        reweight = config.training_reweight
        jacobian_batch = config.jacobian_batch
        if jacobian_batch is None and cuda:
            jacobian_batch = _CUDA_JACOBIAN_BATCH
        if resume_step:
            if resume_latest is not None and len(rows) > resume_step:
                logger.info(f"Keeping original log; discarding steps {resume_step + 1}–{len(rows)} from active trace.")
            logger.info(f"Resuming from {checkpoint.name} at step {resume_step + 1}/{total_steps} "
                        f"| thermal_steps={thermal:d} | sweep_steps={sweep:d}")
            stage_started = True
        else:
            _header(logger, config, state, steps, thermal, sweep, symmetric, reweight, checkpoint)
            if cuda:
                logger.info(f"CUDA eigensolver: {torch.backends.cuda.preferred_linalg_library().name}")
            logger.info(f"Step size: {config.step_size:g} | Jacobian batch={jacobian_batch or 'full'}")
        diagnostics = None
        if config.diagnostics:
            diagnostics = StepDiagnostics(config, state, hamiltonian, run, f"train{suffix}", logger, diagnostics_file)
        solver = None if diagnostics is None else diagnostics.solve
        if config.experimental_lanczos:
            from quantax_torch.optimizer._lanczos import adaptive_lanczos

            solver = (adaptive_lanczos(start=256, interval=32, limit=999) if config.nsamples == 1000
                      else adaptive_lanczos())
            logger.info("Experimental adaptive FP64 Lanczos enabled; fallback: FP64 eigh.")
        optimizer = qtx.optimizer.MinSR(
            state, hamiltonian, jacobian_batch=jacobian_batch, logger=logger, tune_cuda_backends=False,
            solver=solver,
            local_energy_observer=None if diagnostics is None else diagnostics.record_energy,
            energy_spike_guard=True, ozaki_cublas=ozaki_cublas,
            host_jacobian_cache=config.host_jacobian_cache,
        )
        if symmetric and "MINSR_SYMM_GRAM_COLUMNS" in os.environ:
            columns = int(os.environ["MINSR_SYMM_GRAM_COLUMNS"])
            if columns <= 0 or optimizer._ozaki_gram is None:
                raise ValueError("A positive column limit and Ozaki are required.")
            optimizer._ozaki_gram.max_columns = columns
            logger.info(f"Ozaki Gram column limit: {columns}")
        setup_plot_font()
        thermal_progress = thermalization_progress(logger, start)
        sampler = _sampler(config, state, reweight, thermal, sweep, thermal_progress)
        title = f"J1-J2 Heisenberg, square {config.L}x{config.L}, J1={config.J1:g}, J2={config.J2:g}"
        baseline = -199.0859 if (config.L, config.J1, config.J2) == (10, 1.0, 0.5) else None
        if symmetric:
            title += " (symm)"
        for n in range(resume_step + 1, total_steps + 1):
            step_start = perf_counter()
            if diagnostics is not None:
                diagnostics.begin(n)
            try:
                samples = sampler.sweep()
                if diagnostics is not None:
                    diagnostics.record_samples(samples)
                energy_rhs = _retry_local_energy(state, hamiltonian, optimizer.get_Ebar, samples, logger)
                if cuda and n == resume_step + 1:
                    optimizer.plan_jacobian_cache(samples)
                update = optimizer._step_with_retry(samples, energy_rhs)
                if config.experimental_lanczos:
                    info = optimizer._solver_info
                    logger.info(f"Solve step={n} backend={info['backend']} dimension={info.get('dimension', 0)} "
                                f"reason={info.get('reason', 'converged')}")
                scaled_step = update * config.step_size
                if diagnostics is not None:
                    diagnostics.record_update(scaled_step)
                if not bool(update.isfinite().all()):
                    raise FloatingPointError(f"Non-finite update at step {n}.")
                state.update(scaled_step)
            except Exception as error:
                if diagnostics is not None:
                    diagnostics.finish(error=error, update_applied=False, optimizer=optimizer)
                raise
            if diagnostics is not None:
                diagnostics.finish(update_applied=bool(diagnostics.scaled_step.isfinite().all()), optimizer=optimizer)
            if n == resume_step + 1:
                _log_cuda_paths(logger, config, state, sampler, hamiltonian, optimizer)
            energy, variance = optimizer.energy.item(), optimizer.VarE.item()
            energies.append(energy)
            variances.append(variance)
            plot_every = 10 if n <= 100 else 100
            if n % plot_every == 0 or n == total_steps:
                save_training_plots(energies, variances, run, title, n, baseline=baseline, suffix=suffix)
            kind = checkpoint_kind(n, total_steps, symmetric)
            if kind:
                state.save(run / f"params{suffix}_{n}.pt", metadata={
                    "checkpoint_kind": kind,
                    "network": config.network, "L": config.L, "system": config.system,
                    "symmetry": _sector(config, symmetric), "step": n, "seed": config.seed,
                    **({"solver": "experimental_lanczos"} if config.experimental_lanczos else {}),
                    "reweight": reweight, **({"gram": "Ozaki FP64 DSYRK"} if optimizer.ozaki_cublas else {}),
                })
                if symmetric and kind == "rolling":
                    prune_rolling(run, n)
            end = perf_counter()
            log_progress(logger, energy, variance, n, total_steps, end - step_start, elapsed_before_resume + end - start)
    except (Exception, KeyboardInterrupt):
        if stage_started:
            logger.exception(f"Training stopped after {perf_counter() - start:.2f} s")
        raise
    finally:
        if previous_backend is not None:
            torch.backends.cuda.preferred_linalg_library(previous_backend)
        close_run(logger, handler)
        plt.close("all")
    return run


def measure(config, *, steps, param_file, preset=None, thermal_steps=None, sweep_steps=None, diagnostics_file=None,
            thermal_checkpoint=None):
    if steps < 1:
        raise ValueError("steps must be positive.")
    checkpoint = _checkpoint(param_file)
    thermal, sweep = config.sampling(thermal_steps, sweep_steps, measurement=True)
    start = perf_counter()
    run, logger, handler = create_run(config.output_dir, config.system, "minsr.torch.measure", "measurement.log")
    print(f"Stage log: {run / 'measurement.log'}", flush=True)
    try:
        hamiltonian, state = _system(config, True, checkpoint, local_energy_default=_CUDA_LOCAL_ENERGY_BATCH)
        _header(logger, config, state, steps, thermal, sweep, True, 2.0, checkpoint)
        diagnostics = None
        expectation_options = {}
        if config.diagnostics:
            diagnostics = StepDiagnostics(config, state, hamiltonian, run, "measure", logger, diagnostics_file)
            expectation_options["local_energy_observer"] = diagnostics.record_energy

        signature = measurement_signature(config, state, checkpoint, _sector(config, True), thermal, sweep)
        thermal_file = run / "thermalized.pt"
        source = None if thermal_checkpoint is None else Path(thermal_checkpoint).expanduser().resolve(strict=True)
        payload = None if source is None else read_thermal_checkpoint(source, signature, state)
        progress = thermalization_progress(logger, start)
        sampler = _sampler(config, state, 2.0, thermal if payload is None else 0, sweep,
                           progress if payload is None else None,
                           initial_spins=None if payload is None else payload["spins"])
        if payload is not None:
            restore_thermal_checkpoint(sampler, payload)
            logger.info(f"Thermalization restored from: {source}")
        save_thermal_checkpoint(thermal_file, sampler, signature)
        logger.info(f"Thermalization checkpoint: {thermal_file}")
        evaluate = partial(hamiltonian.expectation, state, return_var=True, **expectation_options)
        fields = ["step", "energy", "second_moment", "mean_energy", "mean_variance", "step_seconds", "elapsed_seconds"]
        sum_energy = 0.0
        sum_second = 0.0
        with (run / "measurement.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            stream.flush()
            for i in range(1, steps + 1):
                step_start = perf_counter()
                if diagnostics is not None:
                    diagnostics.begin(i)
                try:
                    samples = sampler.sweep()
                    if diagnostics is not None:
                        diagnostics.record_samples(samples)
                    energy, second = _retry_local_energy(state, hamiltonian, evaluate, samples, logger)
                except Exception as error:
                    if diagnostics is not None:
                        diagnostics.finish(error=error)
                    raise
                if diagnostics is not None:
                    diagnostics.finish()
                if i == 1:
                    _log_cuda_paths(logger, config, state, sampler, hamiltonian)
                sum_energy += energy
                sum_second += second
                mean_energy = sum_energy / i
                mean_variance = sum_second / i - mean_energy**2
                end = perf_counter()
                writer.writerow([i, energy, second, mean_energy, mean_variance, end - step_start, end - start])
                stream.flush()
                log_progress(logger, mean_energy, mean_variance, i, steps, end - step_start, end - start)
        energy_per_site = mean_energy / config.L**2
        summary = {
            "system": config.system, "network_idx": preset, "network": config.network,
            "param_file": str(checkpoint), "symmetry": _sector(config, True),
            "weights_sha256": signature["weights_sha256"],
            "nsamples": config.nsamples, "steps": steps, "max_parallel": config.max_parallel,
            "inference_batch": state.forward_batch,
            "local_energy_batch": (getattr(hamiltonian, "_local_energy_batch", None) or 0) * state.nsymm
                                  or state.forward_batch,
            "projected_periodic_conv": (state.inference_fn is not None
                                        and (config.ressum_symmetry_version == 2
                                             or config.ressum_symmetry not in ("a1", "both"))
                                        and _periodic_forward_issue(config, state.device, True) is None
                                        and (config.architecture == "ressum"
                                             or not torch.are_deterministic_algorithms_enabled())),
            "projected_exchange_graph": (sampler._cuda_graph is not None or
                                         (sampler._bounded_replay is not None and sampler._bounded_replay.graph is not None) or
                                         (sampler._forward_replay is not None and sampler._forward_replay.graph is not None)),
            "projected_local_energy_graph": getattr(hamiltonian, "_local_energy_graph_used", False),
            "thermal_steps": thermal, "sweep_steps": sweep,
            "thermal_checkpoint": str(thermal_file), "thermal_checkpoint_source": None if source is None else str(source),
            "energy": mean_energy, "energy_per_site": energy_per_site,
            "energy_per_site_spin": energy_per_site / 4, "variance": mean_variance,
            "seconds": perf_counter() - start, "seed": config.seed, "device": str(state.device),
        }
        (run / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (Exception, KeyboardInterrupt):
        logger.exception(f"Measurement stopped after {perf_counter() - start:.2f} s")
        raise
    finally:
        close_run(logger, handler)
    return run
