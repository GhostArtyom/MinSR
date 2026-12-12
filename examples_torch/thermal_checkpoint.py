"""Persist the sampler at the end of fixed-weight thermalization."""

import hashlib
from pathlib import Path

import torch

from quantax_torch.sampler import SamplerStatus


def measurement_signature(config, state, checkpoint, symmetry, thermal, sweep):
    with checkpoint.open("rb") as stream:
        weight_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    device = state.device
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        device_name = properties.name
        device_id = str(getattr(properties, "uuid", ""))
    else:
        device_name, device_id = device.type, ""
    return {
        "weights_sha256": weight_digest,
        "system": config.system,
        "network": config.network,
        "symmetry": symmetry,
        "nsamples": config.nsamples,
        "seed": config.seed,
        "reweight": 2.0,
        "thermal_steps": thermal,
        "sweep_steps": sweep,
        "max_parallel": config.max_parallel,
        "forward_batch": state.forward_batch,
        "local_energy_forward_batch": config.local_energy_forward_batch,
        "periodic_conv": config.projected_periodic_conv,
        "exchange_graph": config.projected_exchange_graph,
        "local_energy_graph": config.projected_local_energy_graph,
        "state_dtype": str(state.dtype),
        "device": device_name,
        "device_id": device_id,
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
    }


def save_thermal_checkpoint(path, sampler, signature):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    status = sampler._status
    payload = {
        "version": 1,
        "signature": signature,
        "spins": status.spins.detach().cpu(),
        "wave_function": status.wave_function.detach().cpu(),
        "prob": status.prob.detach().cpu(),
        "propose_prob": status.propose_prob.detach().cpu(),
        "generator_state": sampler.generator.get_state().cpu(),
        "maximum": sampler.state._maximum.detach().cpu(),
    }
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_thermal_checkpoint(path, signature, state):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("version") != 1:
        raise ValueError("Unsupported thermal checkpoint version.")
    recorded = payload.get("signature", {})
    if recorded.get("replica_exchange") is not None or recorded.get("ensemble_interval") is not None:
        raise ValueError("This checkpoint uses an experimental sampler.")
    if recorded.get("measurement_round") != signature.get("measurement_round"):
        raise ValueError("Thermal checkpoint configuration differs: measurement_round.")
    if recorded.get("extra_thermal_rounds", 0) != 0:
        raise ValueError("Thermal checkpoint configuration differs: extra_thermal_rounds.")
    differences = [key for key, value in signature.items() if recorded.get(key) != value]
    if differences:
        raise ValueError(f"Thermal checkpoint configuration differs: {', '.join(differences)}.")

    spins = payload["spins"]
    count = signature["nsamples"]
    if (spins.shape != (count, state.nsites) or spins.dtype != torch.int8
            or not bool(((spins == 1) | (spins == -1)).all())
            or not bool((spins.sum(dim=1) == state.total_sz).all())):
        raise ValueError("Invalid spin configurations in thermal checkpoint.")
    for name in ("wave_function", "prob", "propose_prob"):
        tensor = payload[name]
        if tensor.shape != (count,) or not bool(tensor.isfinite().all()):
            raise ValueError(f"Invalid {name} in thermal checkpoint.")
    if not bool((payload["prob"] >= 0).all() and (payload["propose_prob"] > 0).all()):
        raise ValueError("Invalid probabilities in thermal checkpoint.")
    maximum = payload["maximum"]
    if maximum.ndim != 0 or not bool(maximum.isfinite() and maximum >= 0):
        raise ValueError("Invalid amplitude scale in thermal checkpoint.")
    return payload


def restore_thermal_checkpoint(sampler, payload):
    device = sampler.state.device
    sampler._status = SamplerStatus(*(payload[name].to(device) for name in
                                     ("spins", "wave_function", "prob", "propose_prob")))
    sampler.generator.set_state(payload["generator_state"])
    sampler.state._maximum.copy_(payload["maximum"].to(device))
