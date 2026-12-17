"""Check PyTorch MinSR against a small reference or exercise the CUDA fast paths."""

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np


def configurations():
    rng = np.random.default_rng(42)
    positions = rng.random((8, 16)).argsort(axis=1)
    return (1 - 2 * (positions < 8)).astype(np.int8)


def export_jax(folder):
    import jax.numpy as jnp
    import quantax as qtx

    folder.mkdir(parents=True, exist_ok=True)
    qtx.set_random_seed(42)
    qtx.sites.Square(4)
    symm = qtx.symmetry.TotalSz() + qtx.symmetry.SpinInverse() + qtx.symmetry.C4v()
    net = qtx.nn.ResSum(4, 4, 3, use_sinh=True)
    state = qtx.state.Variational(net, symm=symm, max_parallel=64)
    hamiltonian = qtx.operator.Heisenberg(J=[1, 0.5], n_neighbor=[1, 2], msr=True)
    spins = jnp.asarray(configurations())
    wf = state(spins)
    samples = qtx.sampler.Samples(spins, wf, reweight=1.0)
    optimizer = qtx.optimizer.MinSR(state, hamiltonian)
    state.save(folder / "reference.eqx")
    np.savez(
        folder / "reference.npz",
        spins=spins, wave_function=wf,
        orbits=symm.get_symm_spins(spins), weights=samples.reweight_factor,
        local_energy=hamiltonian.Oloc(state, samples), jacobian=state.jacobian(spins),
        T=optimizer.get_Tmat(samples), step=optimizer.get_step(samples),
    )


def check(reference):
    import sys

    import torch
    import quantax_torch as qtx

    qtx.set_random_seed(42)
    qtx.sites.Square(4)
    symm = qtx.symmetry.TotalSz() + qtx.symmetry.SpinInverse() + qtx.symmetry.C4v()
    net = qtx.nn.ResSum(4, 4, 3, use_sinh=True)
    if reference is not None:
        qtx.state.load_res_sum_eqx(reference / "reference.eqx", net)
    state = qtx.state.Variational(net, symm=symm, max_parallel=64)
    hamiltonian = qtx.operator.Heisenberg(J=[1, 0.5], n_neighbor=[1, 2], msr=True)
    spins = torch.as_tensor(configurations())
    samples = qtx.sampler.Samples(spins, state(spins), reweight=1.0)
    optimizer = qtx.optimizer.MinSR(state, hamiltonian, jacobian_batch=2)
    generic = qtx.operator.Operator(hamiltonian.op_list)
    torch.testing.assert_close(hamiltonian.Oloc(state, samples), generic.Oloc(state, samples), rtol=1e-11, atol=1e-11)
    jacobian = state.jacobian(spins, chunk_size=2)
    blocks = sorted(optimizer.jacobian_blocks(spins))
    block_jacobian = torch.cat([jac for _, jac in blocks], dim=1)
    torch.testing.assert_close(block_jacobian, jacobian, rtol=1e-5, atol=2e-6)
    T = optimizer.get_Tmat(samples)
    step = optimizer.get_step(samples)
    assert step.isfinite().all()
    batched = qtx.optimizer.MinSR(state, hamiltonian, jacobian_batch=3)
    batched_jacobian = torch.cat([jac for _, jac in sorted(batched.jacobian_blocks(spins))], dim=1)
    torch.testing.assert_close(batched_jacobian, block_jacobian, rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(batched.get_Tmat(samples), T, rtol=1e-5, atol=1e-6)
    # The nearly singular Gram matrix amplifies small FP32 convolution differences.
    update_error = torch.linalg.vector_norm(batched.get_step(samples) - step)
    assert update_error <= 1e-5 * torch.linalg.vector_norm(step), update_error
    if reference is not None:
        got = {
            "orbits": symm.get_symm_spins(spins),
            "wave_function": samples.wave_function,
            "weights": samples.reweight_factor,
            "local_energy": hamiltonian.Oloc(state, samples),
            "jacobian": jacobian,
            "T": T,
            "step": step,
        }
        with np.load(reference / "reference.npz", allow_pickle=False) as expected:
            for name, value in got.items():
                actual = value.detach().numpy()
                atol = 2e-6 if name == "step" else 1e-6
                rtol = 2e-5 if name == "step" else 1e-5
                np.testing.assert_allclose(actual, expected[name], rtol=rtol, atol=atol, err_msg=name)
                print(f"{name}: max absolute difference {np.max(np.abs(actual - expected[name])):.3g}")
    check_energy_centering(state, hamiltonian, samples)
    state.update(1e-3 * step)
    # JAX rounds the update to the parameter dtype before applying it.
    params = next(state.parameters())
    with torch.no_grad():
        params.view(-1)[0] = 1.0
    rounding_step = torch.zeros_like(step)
    rounding_step[1] = 0.50000003
    state.update(rounding_step, rescale=False)
    assert params.view(-1)[0] == 1.0 - rounding_step[1].to(params.dtype)
    sampler = qtx.sampler.NeighborExchange(state, 8, n_neighbor=[1, 2], thermal_steps=1, sweep_steps=2)
    sampled = sampler.sweep()
    assert (sampled.spins.sum(dim=1) == 0).all()
    assert hamiltonian.Oloc(state, sampled).isfinite().all()
    assert "quspin" not in sys.modules
    print("CPU MinSR, exchange sampling and local energies passed without QuSpin.")
    check_gram_precision("cpu")
    check_adaptive_lanczos()
    check_streamed_jacobian()
    check_builtin_ressum_symmetry("cpu")


def check_builtin_ressum_symmetry(device):
    import torch
    import quantax_torch as qtx
    from examples_torch.run_pipeline import Config
    from examples_torch.workflows import _system

    spins = torch.as_tensor(configurations(), device=device)
    translated = spins.reshape(-1, 4, 4).roll((1, -1), dims=(-2, -1)).flatten(1)
    for mode, orbit in (("external", 16), ("spin", 8), ("a1", 2), ("both", 1)):
        config = Config(L=4, depth=4, channels=4, device=device, max_parallel=128,
                        projected_forward_batch=128, local_energy_forward_batch=2 * orbit,
                        ressum_symmetry=mode)
        hamiltonian, state = _system(config, True)
        assert state.nsymm == orbit
        net = state.ansatz[0]
        c4v = qtx.symmetry.C4v()
        point_group = c4v.get_symm_spins(spins)
        full_sector = qtx.symmetry.TotalSz() + qtx.symmetry.SpinInverse() + c4v
        reference = qtx.state.Variational(net, symm=full_sector, max_parallel=128, device=device)
        generic = qtx.operator.Operator(hamiltonian.op_list)
        with torch.no_grad():
            raw = net(spins)
            tol = dict(rtol=2e-5, atol=2e-7)
            torch.testing.assert_close(net(translated), raw, **tol)
            if mode in ("spin", "both"):
                torch.testing.assert_close(net(-spins), raw, **tol)
            if mode in ("a1", "both"):
                images = net(point_group.flatten(0, 1)).reshape(point_group.shape[:-1])
                torch.testing.assert_close(images, raw[:, None].expand_as(images), **tol)
            psi = state(spins)
            torch.testing.assert_close(psi, reference(spins), **tol)
            expected = generic.Oloc(reference, spins)
            energy = hamiltonian.Oloc(state, spins)
            torch.testing.assert_close(energy, expected, rtol=3e-5, atol=2e-5)
            if state.inference_fn is not None:
                assert hamiltonian._local_energy_graph_used
        jacobian = state.jacobian(spins, chunk_size=2)
        expected_jacobian = reference.jacobian(spins, chunk_size=2)
        torch.testing.assert_close(jacobian, expected_jacobian, rtol=4e-5, atol=3e-6)
        samples = qtx.sampler.Samples(spins, psi, reweight=1.0)
        optimizer = qtx.optimizer.MinSR(state, hamiltonian, jacobian_batch=2)
        blocks = sorted(optimizer.jacobian_blocks(spins))
        torch.testing.assert_close(torch.cat([block for _, block in blocks], dim=1), jacobian,
                                   rtol=4e-5, atol=3e-6)
        if mode == "a1":
            original = qtx.nn.ResSum(config.depth, config.channels, config.kernel_size, use_sinh=config.use_sinh,
                                     device=device)
            original.load_state_dict(net.state_dict())
            projected = qtx.state.Variational(original, symm=full_sector, max_parallel=128, device=device)
            torch.testing.assert_close(state(spins), projected(spins), **tol)
        update = optimizer.get_step(samples)
        assert update.isfinite().all()
        state.update(1e-3 * update)
        torch.testing.assert_close(state(spins), reference(spins), **tol)
        torch.testing.assert_close(hamiltonian.Oloc(state, spins), generic.Oloc(reference, spins),
                                   rtol=3e-5, atol=2e-5)
    print(f"ResNet built-in symmetries, local energies, Jacobians and updates passed on {device}.")


def check_energy_centering(state, hamiltonian, samples):
    import torch
    import quantax_torch as qtx

    local = torch.tensor([-4.0, -2.0, -1e8], dtype=state.dtype)
    weights = torch.tensor([1.0, 2.0, 1e-13], dtype=state.dtype)
    weighted = qtx.sampler.Samples(samples.spins[:3], samples.wave_function[:3], weights / weights.mean())
    uniform = qtx.sampler.Samples(weighted.spins, weighted.wave_function, reweight=2.0)
    reference = qtx.optimizer.MinSR(state, hamiltonian)
    fixed = qtx.optimizer.MinSR(state, hamiltonian, energy_spike_guard=True)
    with patch.object(hamiltonian, "Oloc", return_value=local):
        original_rhs = reference.get_Ebar(weighted)
        fixed_rhs = fixed.get_Ebar(weighted)
        torch.testing.assert_close(fixed.energy, reference.energy, rtol=0, atol=0)
        torch.testing.assert_close(fixed.VarE, reference.VarE, rtol=0, atol=0)
        assert original_rhs[:2].abs().min() > 1e7
        assert fixed_rhs[:2].abs().max() < 1
        limit = 3 * fixed.VarE.sqrt() * weighted.nsamples**0.5
        torch.testing.assert_close(fixed_rhs[2], -limit * (weighted.reweight_factor[2] / weighted.nsamples).sqrt())
        torch.testing.assert_close(fixed.get_Ebar(uniform), reference.get_Ebar(uniform), rtol=0, atol=0)
    with patch.object(hamiltonian, "Oloc", return_value=local.new_tensor([-4.0, -2.0, -5.0])):
        torch.testing.assert_close(fixed.get_Ebar(weighted), reference.get_Ebar(weighted), rtol=0, atol=0)
    print("MinSR energy spike guard isolates a small-weight outlier and preserves ordinary updates.")


def check_adaptive_lanczos():
    import torch
    from quantax_torch.optimizer._lanczos import adaptive_lanczos, _projection
    from quantax_torch.optimizer.solver import minsr_pinv_eig

    reference = minsr_pinv_eig()
    values = torch.linspace(1, 2, 64, dtype=torch.float64)
    gram, rhs = values.diag(), values.sqrt()
    expected = reference(gram, rhs)
    solve = adaptive_lanczos(start=8, interval=4, limit=48, tolerance=1e-9)
    actual, info = solve(gram, rhs)
    assert info["backend"] == "lanczos" and len(info["checks"]) >= 2
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-12)
    limited = adaptive_lanczos(start=2, interval=1, limit=3, tolerance=1e-12)
    actual, info = limited(gram, rhs)
    assert info["reason"] == "dimension limit"
    torch.testing.assert_close(actual, expected)
    for matrix, vector in ((gram[:8, :8], rhs[:8]), (gram, rhs * 0), (gram * 0, rhs)):
        actual, info = solve(matrix, vector)
        assert info["backend"] == "eigh"
        torch.testing.assert_close(actual, reference(matrix, vector))
    # At the soft cutoff the inverse is half the unfiltered value.
    diagonal = torch.tensor([1e-12, 1.0], dtype=torch.float64)
    coeff, _, _ = _projection(diagonal.numpy(), (diagonal * 0).numpy())
    torch.testing.assert_close(torch.from_numpy(coeff), torch.tensor([5e11, 0.], dtype=torch.float64),
                               rtol=1e-13, atol=0.)
    print("Experimental Lanczos convergence, soft cutoff and FP64 fallback checks passed.")


def check_gram_precision(device):
    import torch
    import quantax_torch as qtx
    from quantax_torch.optimizer.solver import minsr_pinv_eig

    qtx.sites.Square(4)
    default_dtype = qtx.get_default_dtype()
    solver = minsr_pinv_eig()

    def solve(gram, rhs):
        assert gram.dtype == rhs.dtype == torch.float64
        return solver(gram, rhs)

    try:
        for dtype, expected_rows in ((torch.float32, 8), (torch.complex64, 16)):
            qtx.set_default_dtype(dtype)
            qtx.set_random_seed(42)
            hamiltonian = qtx.operator.Heisenberg(J=[1, 0.5], n_neighbor=[1, 2], msr=True)
            net = qtx.nn.ResSum(2, 4, 3, use_sinh=True)
            state = qtx.state.Variational(net, symm=qtx.symmetry.TotalSz(), device=device)
            spins = torch.as_tensor(configurations(), device=device)
            weights = torch.linspace(0.5, 1.5, len(spins), dtype=torch.float32, device=device)
            samples = qtx.sampler.Samples(spins, state(spins).to(dtype), reweight=weights)
            optimizer = qtx.optimizer.MinSR(state, hamiltonian, solver=solve, jacobian_batch=3)
            gram = optimizer.get_Tmat(samples)
            assert gram.dtype == torch.float64 and gram.shape == (expected_rows, expected_rows)
            assert optimizer.get_step(samples).isfinite().all()
    finally:
        qtx.set_default_dtype(default_dtype)
    print(f"{device} MinSR promotes Gram and solver inputs for FP32 and complex64 states.")


def check_transformer(architecture="conv-transformer"):
    import torch
    import quantax_torch as qtx
    from examples_torch.run_pipeline import Config
    from examples_torch.workflows import _system

    pure = architecture == "transformer"
    config = Config(L=4, depth=2 if pure else 6, channels=8 if pure else 4, architecture=architecture, attention_heads=2,
                    attention_blocks=1 if pure else 2, device="cpu", seed=42, max_parallel=64)
    assert Config(architecture=architecture).max_parallel == 1024
    assert Config(architecture=architecture, device="cpu").max_parallel == 128
    assert config.jacobian_batch == 2
    hamiltonian, ordinary = _system(config, False)
    spins = torch.as_tensor(configurations())
    grid = spins.reshape(-1, config.L, config.L)
    if pure:
        assert not any(isinstance(layer, qtx.nn.Conv) for layer in ordinary.ansatz[0].modules())
        assert (ordinary(spins).amax() - ordinary(spins).amin()) > 1e-6
    else:
        assert ordinary.ansatz[0].config == config.network
    with torch.no_grad():
        # Exercise translation symmetry with learned biases as well as zero initialization.
        bias = ordinary.ansatz[0][2].relative_bias
        bias.copy_(torch.linspace(-0.3, 0.3, bias.numel()).reshape_as(bias))
    for direction in (1, 2):
        translated = grid.roll(1, dims=direction).flatten(1)
        torch.testing.assert_close(ordinary(translated), ordinary(spins), rtol=1e-6, atol=1e-7)

    with TemporaryDirectory() as folder:
        checkpoint = Path(folder) / "ordinary.pt"
        ordinary.save(checkpoint, metadata={"network": config.network, "L": config.L})
        _, loaded = _system(config, False, checkpoint)
        torch.testing.assert_close(loaded(spins), ordinary(spins), rtol=0, atol=0)
        _, projected = _system(config, True, checkpoint)

    wf = projected(spins)
    rotated = grid.rot90(1, dims=(1, 2)).flatten(1)
    reflected = grid.flip(1).flatten(1)
    if pure:
        assert ordinary.nsymm == 1 and projected.nsymm == 2
        for transformed in (rotated, reflected):
            torch.testing.assert_close(ordinary(transformed), ordinary(spins), rtol=1e-6, atol=1e-7)
        explicit = qtx.state.Variational(
            projected.ansatz[0], symm=projected.symm + qtx.symmetry.C4v(), max_parallel=config.max_parallel,
        )
        assert explicit.nsymm == 16
        torch.testing.assert_close(explicit(spins), wf, rtol=1e-6, atol=1e-7)
    for transformed in (-spins, rotated, reflected):
        torch.testing.assert_close(projected(transformed), wf, rtol=1e-6, atol=1e-7)

    generic = qtx.operator.Operator(hamiltonian.op_list)
    for state in (ordinary, projected):
        samples = qtx.sampler.Samples(spins, state(spins), reweight=1.0)
        torch.testing.assert_close(hamiltonian.Oloc(state, samples), generic.Oloc(state, samples),
                                   rtol=1e-6, atol=1e-6)
        optimizer = qtx.optimizer.MinSR(state, hamiltonian, jacobian_batch=config.jacobian_batch)
        blocks = sorted(optimizer.jacobian_blocks(spins))
        jacobian = torch.cat([jac for _, jac in blocks], dim=1)
        torch.testing.assert_close(jacobian, state.jacobian(spins, chunk_size=2), rtol=1e-5, atol=2e-6)
        step = optimizer.get_step(samples)
        assert bool(step.isfinite().all())
        weights = state.get_params_flatten()
        state.update(config.step_size * step)
        assert not torch.equal(weights, state.get_params_flatten())
    print(f"CPU {architecture} symmetry, checkpoint, local energy, Jacobian and MinSR checks passed.")
    if pure:
        check_transformer_initial_update()
        check_transformer_variants()


def check_transformer_variants():
    import torch
    import quantax_torch as qtx
    from examples_torch.run_pipeline import Config
    from examples_torch.workflows import _system

    for length, depth, channels, heads in ((4, 2, 8, 2), (6, 3, 12, 3), (8, 4, 64, 8), (10, 4, 32, 4),
                                         (10, 8, 128, 16), (12, 8, 24, 3)):
        config = Config(L=length, architecture="transformer", depth=depth, channels=channels, attention_heads=heads,
                        nsamples=8, device="cpu")
        generator = torch.Generator().manual_seed(42)
        order = torch.rand((config.nsamples, length**2), generator=generator).argsort(dim=-1)
        spins = 1 - 2 * (order < length**2 // 2).to(torch.int8)
        grid = spins.reshape(-1, length, length)
        _, baseline = _system(config, False)
        for tokenization, attention in (("neighbors", "standard"), ("neighbors", "factored"),
                                         ("patch", "standard"), ("patch", "factored"), ("orbit", "standard"),
                                         ("diamond", "standard")):
            diamond = tokenization == "diamond"
            options = replace(config, transformer_input=tokenization, transformer_attention=attention,
                              transformer_pool=diamond)
            hamiltonian, state = _system(options, False)
            net = state.ansatz[0]
            assert net.config == options.network
            amplitudes = state(spins)
            if tokenization == "orbit":
                assert net[0].vocab_size == 102
                assert state.nparams == baseline.nparams + 100 * channels
                assert torch.all(net[0](spins) != net[0](-spins))
                # Two up spins at right angles vs. opposite on the same shell.
                patterns = -torch.ones(2, length**2, dtype=spins.dtype)
                patterns[:, 1] = 1
                patterns[0, length] = patterns[1, length - 1] = 1
                ids = net[0](patterns)
                assert ids[0, 0] != ids[1, 0]
            if diamond:
                assert net[0].vocab_size == 618
                torch.testing.assert_close(net[0](spins), net[0](-spins))
                with torch.no_grad():
                    pooled = net[:2 + depth](spins).sum(-2) / (5 * length * depth**0.5)
                    expected = net[-2](pooled).mean(-1)
                torch.testing.assert_close(amplitudes, expected, rtol=1e-5, atol=2e-6)
            if tokenization == "neighbors" and attention == "standard":
                assert state.nparams == baseline.nparams + 3 * channels
                torch.testing.assert_close(amplitudes, baseline(spins), rtol=0, atol=0)
                with torch.no_grad():
                    net[1].weight[:, 1:].fill_(0.1)
                amplitudes = state(spins)
            if tokenization == "patch":
                features = net[0](spins)
                assert features.shape == (len(spins), 4, (length // 2)**2, 3)
                with torch.no_grad():
                    origin_amplitudes = [net[1:-1](origin).mean((-2, -1)) for origin in features.unbind(1)]
                torch.testing.assert_close(amplitudes, torch.stack(origin_amplitudes).mean(0), rtol=3e-6, atol=5e-7)
            for moved in (grid.roll(1, 1), grid.roll(1, 2), grid.rot90(1, (1, 2)), grid.flip(1)):
                torch.testing.assert_close(state(moved.flatten(1)), amplitudes, rtol=3e-6, atol=5e-7)
            if length != 4:
                continue
            if attention == "factored":
                _, standard = _system(replace(options, transformer_attention="standard"), False)
                with torch.no_grad():
                    for block in standard.ansatz[0][2:2 + depth]:
                        block.qkv.weight[:2 * channels].zero_()
                        block.qkv.bias[:2 * channels].zero_()
                torch.testing.assert_close(amplitudes, standard(spins), rtol=3e-6, atol=5e-7)
            with TemporaryDirectory() as folder:
                checkpoint = Path(folder) / "variant.pt"
                state.save(checkpoint, metadata={"network": options.network, "L": length})
                hamiltonian, projected = _system(options, True, checkpoint)
            wf = projected(spins)
            assert projected.nsymm == (1 if diamond else 2)
            torch.testing.assert_close(projected(-spins), wf, rtol=1e-6, atol=1e-7)
            samples = qtx.sampler.Samples(spins, wf, reweight=1.0)
            optimizer = qtx.optimizer.MinSR(projected, hamiltonian, jacobian_batch=2)
            blocks = sorted(optimizer.jacobian_blocks(spins))
            jacobian = torch.cat([jac for _, jac in blocks], dim=1)
            torch.testing.assert_close(jacobian, projected.jacobian(spins, chunk_size=2), rtol=1e-5, atol=2e-6)
            assert bool(optimizer.get_step(samples).isfinite().all())
    print("CPU Transformer variants passed initialization, symmetry, checkpoint and MinSR checks.")


def check_transformer_initial_update():
    import torch
    import quantax_torch as qtx
    from examples_torch.run_pipeline import Config
    from examples_torch.workflows import _system

    config = Config(L=4, architecture="transformer", device="cpu", nsamples=64, jacobian_batch=16)
    hamiltonian, state = _system(config, False)
    generator = torch.Generator().manual_seed(config.seed)
    order = torch.rand((config.nsamples, state.nsites), generator=generator).argsort(dim=1)
    spins = 2 * (order < state.nsites // 2).to(torch.int8) - 1
    optimizer = qtx.optimizer.MinSR(state, hamiltonian, jacobian_batch=config.jacobian_batch,
                                   energy_spike_guard=True)
    samples = qtx.sampler.Samples(spins, state(spins), reweight=1.0)
    step = config.step_size * optimizer.get_step(samples)
    # The old near-uniform position bias produces a step norm above 0.6
    # on these inputs. Allow room for numerical variation around 0.04.
    assert step[1:].norm().item() < 0.15
    state.update(step)
    samples = qtx.sampler.Samples(spins, state(spins), reweight=1.0)
    assert bool(optimizer.get_step(samples).isfinite().all())
    print("CPU pure Transformer default-step initialization check passed.")


def _exchange_pair(state, spins, *, compact=False, reweight=1.0):
    import torch
    from quantax_torch.sampler import NeighborExchange

    return tuple(
        NeighborExchange(
            state, len(spins), reweight=reweight, n_neighbor=[1, 2], thermal_steps=3, sweep_steps=4,
            initial_spins=spins, generator=torch.Generator(device=state.device).manual_seed(123),
            cuda_graph=graph, skip_unchanged=compact,
        )
        for graph in (False, True)
    )


def _check_exchange_sweep(eager, captured, *, rtol=1e-10, atol=1e-13):
    import torch

    maximum = captured.state._maximum
    maximum.zero_()
    expected = eager.sweep()
    expected_max = maximum.clone()
    maximum.zero_()
    actual = captured.sweep()
    torch.testing.assert_close(actual.spins, expected.spins, rtol=0, atol=0)
    torch.testing.assert_close(actual.wave_function, expected.wave_function, rtol=rtol, atol=atol)
    torch.testing.assert_close(maximum, expected_max, rtol=rtol, atol=atol)
    assert torch.equal(captured.generator.get_state(), eager.generator.get_state())
    return actual


def check_builtin_resnet_replay():
    import torch
    import quantax_torch as qtx
    from examples_torch.run_pipeline import Config
    from examples_torch.workflows import _system

    for mode in ("a1", "both"):
        for symmetric in (False, True):
            config = Config(L=4, depth=4, channels=16, ressum_symmetry=mode,
                            max_parallel=256, projected_forward_batch=64, local_energy_forward_batch=64)
            hamiltonian, state = _system(config, symmetric)
            if state.inference_fn is None:
                continue
            generator = torch.Generator(device=state.device).manual_seed(123)
            spins = qtx.utils.rand_spins(768, 0, device=state.device, generator=generator)
            if not symmetric:
                # The ordinary inference batch is capped by max_parallel.
                assert state.forward_batch == 256
            eager, replay = _exchange_pair(state, spins, compact=True, reweight=2.0 if symmetric else 1.0)
            samples = _check_exchange_sweep(eager, replay, rtol=0, atol=0)
            assert replay._forward_replay is not None and replay._forward_replay.graph is not None
            with torch.no_grad():
                hamiltonian.local_energy_graph = False
                expected = hamiltonian.Oloc(state, samples)
                hamiltonian.local_energy_graph = True
                actual = hamiltonian.Oloc(state, samples)
                assert hamiltonian._local_energy_graph_used
                torch.testing.assert_close(actual, expected, rtol=3e-5, atol=2e-5)
            graph = replay._forward_replay.graph
            update = torch.linspace(-1e-4, 1e-4, state.nparams + 1, device=state.device, dtype=state.dtype)
            state.update(update, rescale=False)
            _check_exchange_sweep(eager, replay, rtol=0, atol=0)
            assert replay._forward_replay.graph is graph
    print("Built-in ResNet replay preserves exchange samples and agrees on local energies.")


def check_cuda_fast_paths():
    import torch
    import quantax_torch as qtx
    from examples_torch.run_pipeline import Config
    from examples_torch.workflows import _periodic_forward_issue, _system

    device = torch.device("cuda")
    check_builtin_ressum_symmetry("cuda")
    check_builtin_resnet_replay()
    config = Config(L=4, depth=4, channels=19, kernel_size=2, max_parallel=64)
    hamiltonian, state = _system(config, False)
    # Even padding, the broadcast skip in the first block and a frozen weight.
    state.ansatz[0][1].conv1.weight.requires_grad_(False)
    spins = torch.as_tensor(configurations(), device=device)
    samples = qtx.sampler.Samples(spins, state(spins), reweight=1.0)
    generic = qtx.operator.Operator(hamiltonian.op_list)
    torch.testing.assert_close(hamiltonian.Oloc(state, samples), generic.Oloc(state, samples), rtol=1e-7, atol=1e-7)
    opt = qtx.optimizer.MinSR(state, hamiltonian, jacobian_batch=2)
    actual = torch.cat([jac for _, jac in sorted(opt.jacobian_blocks(spins))], dim=1)
    torch.testing.assert_close(actual, state.jacobian(spins, chunk_size=2), rtol=2e-5, atol=2e-6)

    if _periodic_forward_issue(config, device, False) is None:
        assert state.inference_fn is not None
        _, reference = _system(replace(config, ordinary_periodic_conv=False), False)
        torch.testing.assert_close(state(spins), reference(spins), rtol=2e-5, atol=1e-7)
        torch.testing.assert_close(hamiltonian.Oloc(state, spins), hamiltonian.Oloc(reference, spins),
                                   rtol=3e-5, atol=2e-5)
    eager, captured = _exchange_pair(state, spins)
    assert captured._cuda_graph is not None
    _check_exchange_sweep(eager, captured)
    state.update(opt.get_step(samples) * 1e-3)
    _check_exchange_sweep(eager, captured)
    if state.inference_fn is not None:
        eager, _ = _exchange_pair(state, spins)
        _, compacted = _exchange_pair(state, spins, compact=True)
        assert compacted._compact_key is not None
        torch.testing.assert_close(compacted.current_spins, eager.current_spins, rtol=0, atol=0)
        torch.testing.assert_close(compacted.current_wf, eager.current_wf, rtol=1e-10, atol=1e-13)
        _check_exchange_sweep(eager, compacted)
    print("CUDA local energy, ordinary Jacobian and exchange replay agree with their references.")

    check_cuda_transformer_inference()
    # The cache check compares independent FP32 backward passes exactly.
    deterministic = torch.backends.cudnn.deterministic
    torch.backends.cudnn.deterministic = True
    try:
        check_derivative_cache()
    finally:
        torch.backends.cudnn.deterministic = deterministic
    check_cuda_gram_syrk()
    check_ozaki_gram()
    check_cuda_gram_dispatch()
    check_gram_precision("cuda")
    check_cuda_eigh_cache()
    check_cuda_derivative_batches()
    issue = _periodic_forward_issue(Config(), device, True)
    if issue is not None:
        print(f"Periodic inference checks skipped: {issue}.")
        return
    check_cuda_center_jacobian()
    check_periodic_dispatch()
    check_periodic_forward()
    check_wide_conv()
    check_projected_local_energy_replay()
    check_projected_exchange_replay()
    check_projected_vjp()


def check_cuda_transformer_inference():
    import torch
    import quantax_torch as qtx
    from examples_torch.run_pipeline import Config
    from examples_torch.workflows import _sampler, _system
    from quantax_torch.nn._cuda_support import periodic_cuda_issue

    if periodic_cuda_issue(torch.device("cuda")) is not None:
        return
    import triton
    from quantax_torch.nn import _attention_cuda
    from quantax_torch.nn._attention_cuda import _bias_softmax, _exact_attention, _norm_qkv

    generator = torch.Generator(device="cuda").manual_seed(74)
    logits = torch.randn((7, 4, 100, 100), device="cuda", generator=generator)
    bias = torch.randn(logits.shape[1:], device=logits.device, generator=generator)
    scale = 8**-0.5
    rows = logits.numel() // logits.shape[-1]
    result = torch.empty_like(logits)
    for spread in (0.1, 10, 500):
        inputs = logits * spread
        _bias_softmax[(triton.cdiv(rows, 4),)](inputs, bias, result, rows, 100, 4, scale, 4,
                                              num_warps=4, enable_fp_fusion=False, enable_reflect_ftz=False)
        torch.testing.assert_close(result, (inputs * scale + bias).softmax(-1), rtol=0, atol=0)

    narrow = Config(architecture="transformer", depth=8, channels=24, built_in_a1=False)
    odd_heads = replace(narrow, depth=2, channels=35, attention_heads=7)
    wide_heads = replace(narrow, depth=2, channels=48, attention_heads=2)
    cases = (
        (narrow, (1, 53, 128, 512, 1024, 1537), True),
        (odd_heads, (1, 127, 1537), True),
        (wide_heads, (53, 512), True),
        (Config(architecture="transformer", channels=24, attention_heads=6), (53,), True),
        (Config(architecture="transformer", channels=64, attention_heads=8), (53,), True),
        (Config(architecture="transformer", channels=128, attention_heads=16), (53,), True),
        (Config(architecture="transformer", channels=12, attention_heads=1), (1,), False),
        (Config(architecture="transformer", channels=12, attention_heads=1), (2, 53), True),
        (Config(architecture="transformer", channels=3, attention_heads=3), (53,), False),
        (Config(architecture="transformer", channels=96, attention_heads=2), (255,), False),
        (Config(architecture="transformer", channels=96, attention_heads=2), (256, 512), True),
        (Config(architecture="transformer", channels=192, attention_heads=2), (512,), True),
        (Config(architecture="transformer", channels=256, attention_heads=2), (128,), False),
    )
    with torch.no_grad():
        for model, batches, expect_fusion in cases:
            _, state = _system(model, False)
            block = state.ansatz[0][2]
            expect_fusion = expect_fusion and _attention_cuda._exact_attention_device(state.device)
            for batch in batches:
                values = torch.randn((batch, 100, 3 * model.channels), device="cuda", generator=generator)
                for spread in (1e-18, 1.0, 50.0):
                    qkv = values * spread
                    expected = block._torch_attention(qkv)
                    with patch.object(block, "_torch_attention", wraps=block._torch_attention) as fallback:
                        actual = _exact_attention(block, qkv)
                    if expect_fusion:
                        fallback.assert_not_called()
                    else:
                        fallback.assert_called_once()
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    for channels in (16, 32):
        tokens = torch.randn(53, channels, device="cuda", dtype=torch.float32) + 1024
        norm_weight = torch.linspace(0.8, 1.2, channels, device=tokens.device, dtype=tokens.dtype)
        norm_bias = torch.linspace(-0.2, 0.2, channels, device=tokens.device, dtype=tokens.dtype)
        projection = torch.eye(channels, device=tokens.device, dtype=tokens.dtype).repeat(3, 1)
        projection_bias = tokens.new_zeros((3 * channels,))
        out = tokens.new_empty((len(tokens), 3 * channels))
        _norm_qkv[(triton.cdiv(len(tokens), 32),)](
            tokens, norm_weight, norm_bias, projection, projection_bias, out, len(tokens), channels,
            1e-5, 32, triton.next_power_of_2(3 * channels), num_warps=4, enable_fp_fusion=False,
        )
        expected = torch.nn.functional.layer_norm(tokens, (channels,), norm_weight, norm_bias).repeat(1, 3)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
    positions = np.random.default_rng(42).random((16, 100)).argsort(axis=1)
    spins = torch.as_tensor(1 - 2 * (positions < 50), device="cuda", dtype=torch.int8)
    for model in (Config(architecture="transformer"), narrow, odd_heads, wide_heads,
                  Config(architecture="transformer", transformer_input="orbit", depth=3, transformer_ffn_width=96),
                  Config(architecture="transformer", transformer_input="diamond", transformer_pool=True,
                         depth=1, attention_heads=2, transformer_ffn_width=160),
                  Config(architecture="conv-transformer")):
        architecture = model.architecture
        config = replace(model, nsamples=len(spins), max_parallel=128, jacobian_batch=4)
        for symmetric in (False, True):
            # Replay needs 32 full batches. Spin-even tokens have just one
            # orbit member even in the projected stage, unlike site tokens.
            stage_config = replace(config, local_energy_forward_batch=64) if symmetric else replace(config, max_parallel=64)
            hamiltonian, state = _system(stage_config, symmetric)
            inference = state.inference_fn
            assert inference is not None
            if architecture == "transformer" and config.channels == 32 and not symmetric:
                block = state.ansatz[0][2]
                qkv = torch.randn((53, 100, 96), dtype=torch.float32, device="cuda", generator=generator)
                with torch.no_grad():
                    for spread in (1e-18, 1.0, 50.0):
                        values = qkv * spread
                        torch.testing.assert_close(_exact_attention(block, values), block._torch_attention(values),
                                                   rtol=0, atol=0)
            optimizer = qtx.optimizer.MinSR(state, hamiltonian, jacobian_batch=config.jacobian_batch)
            jacobian = torch.cat([jac for _, jac in sorted(optimizer.jacobian_blocks(spins))], dim=1)
            torch.testing.assert_close(jacobian, state.jacobian(spins, chunk_size=2), rtol=3e-5, atol=4e-6)
            prior = None
            for _ in range(2):
                actual = state(spins)
                samples = qtx.sampler.Samples(spins, actual, reweight=1.0)
                oloc = hamiltonian.Oloc(state, samples)
                assert hamiltonian._local_energy_graph_used
                _, workspace = hamiltonian._local_energy_workspaces[torch.cuda.current_stream(spins.device)]
                assert prior is None or workspace is prior
                prior = workspace
                if not symmetric:
                    with patch.object(hamiltonian, "local_energy_graph", False):
                        torch.testing.assert_close(oloc, hamiltonian.Oloc(state, samples), rtol=1e-12, atol=1e-11)
                step = optimizer.get_step(samples)
                assert bool(step.isfinite().all())

                state.inference_fn = None
                expected = state(spins)
                reference = qtx.sampler.Samples(spins, expected, reweight=1.0)
                if architecture == "transformer":
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                else:
                    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-7)
                torch.testing.assert_close(oloc, hamiltonian.Oloc(state, reference), rtol=3e-5, atol=2e-5)
                torch.testing.assert_close(step, optimizer.get_step(reference), rtol=3e-4, atol=1e-5)
                state.inference_fn = inference
                state.update(config.step_size * step)
            sampler = _sampler(config, state, 1.0, 0, 2, None)
            assert sampler._skip_unchanged
            assert bool(sampler.sweep().wave_function.isfinite().all())
    print("CUDA Transformer amplitudes, local energies and MinSR updates agree with eager PyTorch.")

    positions = np.random.default_rng(42).random((1000, 100)).argsort(axis=1)
    spins = torch.as_tensor(1 - 2 * (positions < 50), device="cuda", dtype=torch.int8)
    for symmetric in (False, True):
        _, state = _system(Config(architecture="conv-transformer"), symmetric)
        eager, captured = _exchange_pair(state, spins, compact=True, reweight=2.0 if symmetric else 1.0)
        bounded = captured._bounded_replay
        workspace = captured._forward_replay if symmetric else bounded
        replay = workspace.graph
        assert replay is not None
        _check_exchange_sweep(eager, captured, rtol=2e-6, atol=1e-7)
        update = torch.full((state.nparams + 1,), 1e-4, device=state.device, dtype=state.dtype)
        state.update(update, rescale=False)
        _check_exchange_sweep(eager, captured, rtol=2e-6, atol=1e-7)
        current = captured._forward_replay if symmetric else captured._bounded_replay
        assert current.graph is replay
        if symmetric:
            assert bounded is None
            continue

        # Force a retry on almost every proposal, including an initial capture
        # at the new capacity, and compare the sequence with an eager sweep.
        bounded.capacity = 16
        bounded.graph = None
        _check_exchange_sweep(eager, captured, rtol=2e-6, atol=1e-7)
        assert bounded.consecutive_overflows == 1
        _check_exchange_sweep(eager, captured, rtol=2e-6, atol=1e-7)
        assert bounded.disabled and bounded.graph is None
        assert captured._forward_replay.graph is not None
    if torch.cuda.get_device_capability() == (8, 9):
        for depth in (14, 16):
            config = Config(architecture="conv-transformer", depth=depth, channels=32, attention_blocks=2)
            _, state = _system(config, False)
            eager, captured = _exchange_pair(state, spins, compact=True)
            assert captured._bounded_replay.graph is not None
            _check_exchange_sweep(eager, captured, rtol=2e-6, atol=1e-7)
    print("CUDA ConvTransformer sampling replay preserves configurations, amplitudes, scale and RNG after updates and retries.")


def check_cuda_center_jacobian():
    import torch
    from examples_torch.run_pipeline import Config
    from examples_torch.workflows import _system
    from quantax_torch.optimizer import minsr
    from quantax_torch.optimizer._cuda_center import center_jacobian

    hamiltonian, state = _system(Config(L=4), False)
    optimizer = minsr.MinSR(state, hamiltonian)
    jac = torch.randn(513, 4101, device=state.device)
    weight = torch.linspace(0.0, 2.0, len(jac), device=state.device, dtype=torch.float64)
    for raw in (jac, jac.double()):
        with patch.object(minsr, "periodic_cuda_issue", return_value="disabled for comparison"):
            reference = optimizer._normalized_block(raw, weight, with_mean=True)
        with patch("quantax_torch.optimizer._cuda_center.center_jacobian", wraps=center_jacobian) as launch:
            actual = optimizer._normalized_block(raw, weight, with_mean=True)
            adjoint_block = optimizer._normalized_block(raw, weight)
            assert launch.call_count == 2
        torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-14)
        torch.testing.assert_close(adjoint_block, actual[0], rtol=0, atol=0)
        assert actual[0].dtype == actual[1].dtype == torch.float64
    print("Fused CUDA centering agrees with FP64 PyTorch for weighted and unweighted reductions.")


def check_periodic_dispatch():
    import torch
    from examples_torch.run_pipeline import Config
    from examples_torch import workflows
    from quantax_torch.nn import _cuda_support
    from quantax_torch.nn._periodic_cuda import res_sum_forward

    device = torch.device("cuda")
    config = Config(projected_forward_batch=2048, max_parallel=4096)
    for sm in ((8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)):
        with patch.object(_cuda_support, "cuda_capability", return_value=sm):
            for nsamples in (1, 1000, 10000, 20000):
                current = replace(config, nsamples=nsamples)
                assert workflows._cuda_inference(current, device, False) is res_sum_forward
                inference = workflows._cuda_inference(current, device, True)
                assert inference is res_sum_forward
                assert workflows._local_energy_graph_issue(current, inference) is None
    with patch.object(_cuda_support, "cuda_capability", return_value=(7, 5)):
        assert workflows._cuda_inference(config, device, True) is None
    with patch.object(_cuda_support, "triton_runtime_issue", return_value="Triton is unavailable"):
        assert workflows._cuda_inference(config, device, True) is None
    print("Periodic forward and local energy replay dispatch independently of sample count on supported CUDA targets.")


def check_cuda_gram_dispatch():
    import torch
    import quantax_torch as qtx
    from examples_torch.run_pipeline import Config
    from examples_torch.workflows import _system
    from quantax_torch.optimizer import minsr

    config = Config(nsamples=512)
    device = torch.device("cuda")
    hamiltonian, state = _system(config, False)
    spins = qtx.utils.rand_spins(config.nsamples, 0, device=device)
    samples = qtx.sampler.Samples(spins, state(spins), reweight=1.0)
    opt = minsr.MinSR(state, hamiltonian, jacobian_batch=config.jacobian_batch)
    with patch.object(minsr, "tune_gram", wraps=minsr.tune_gram) as tune:
        gram = opt.get_Tmat(samples)
        (key,) = opt._gram_backend_choices
        opt._gram_backend_choices[key] = "full GEMM"
        torch.testing.assert_close(opt.get_Tmat(samples), gram, rtol=1e-12, atol=1e-14)
        tune.assert_called_once()
        opt._gram_backend_choices[key] = "tiled GEMM"
        torch.testing.assert_close(opt.get_Tmat(samples), gram, rtol=1e-12, atol=1e-14)
    print("CUDA Gram dispatch tunes once and agrees with dense FP64 GEMM.")


def check_wide_conv():
    import torch
    from examples_torch.run_pipeline import Config
    from examples_torch.workflows import _system
    from quantax_torch.nn import _periodic_cuda as pc

    with torch.no_grad():
        for channels in (16, 32, 64):
            _, state = _system(Config(L=10, depth=4, channels=channels), True)
            net = state.ansatz[0]
            spins = torch.randint(0, 2, (7 * state.nsymm, 100), device=state.device, dtype=torch.int8) * 2 - 1
            count = torch.tensor(5, device=state.device, dtype=torch.int32)
            with patch.object(pc, "_WIDE_64", False), patch.object(pc, "_LUT_CONV", "0"):
                expected = pc.res_sum_forward(net, spins, local_energy=True)
                counted = pc.res_sum_forward(net, spins)
                tail = pc.res_sum_forward(net, spins[:13])
            for wide, mode in ((True, "0"), (False, "auto"), (False, "1")):
                with (patch.object(pc, "_WIDE_64", wide), patch.object(pc, "_LUT_CONV", mode),
                      patch.object(pc, "_periodic_offsets", wraps=pc._periodic_offsets) as lookup):
                    _check_periodic_variant(pc, net, spins, count, state.nsymm, expected, counted, tail)
                    assert lookup.called == (mode == "1" or (mode == "auto" and channels == 64))


def _check_periodic_variant(pc, net, spins, count, orbit, expected, counted, tail):
    import torch

    actual = pc.res_sum_forward(net, spins, local_energy=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(pc.res_sum_forward(net, spins[:13]), tail, rtol=0, atol=0)
    for start in (0, 2, 5):
        active = (5 - start) * orbit
        actual = pc.counted_res_sum_forward(net, spins, count, start, orbit)
        torch.testing.assert_close(actual[:active], counted[:active], rtol=0, atol=0)
        assert torch.count_nonzero(actual[active:]) == 0


def check_periodic_forward():
    import torch
    import quantax_torch as qtx
    from examples_torch.run_pipeline import Config
    from examples_torch.workflows import _system
    from quantax_torch.nn._periodic_cuda import _finish_res_sum, counted_res_sum_forward, res_sum_forward

    # Baseline, even padding with a channel tail, wide channels, and a kernel
    # that wraps a small lattice more than once. Exercise both output activations.
    for channels, kernel, use_sinh in ((16, 3, True), (19, 2, True), (64, 3, True), (67, 1, True), (1, 11, False)):
        config = Config(L=4, depth=4, channels=channels, kernel_size=kernel, use_sinh=use_sinh,
                        projected_forward_batch=64)
        hamiltonian, state = _system(config, True)
        _, reference = _system(replace(config, projected_periodic_conv=False, projected_forward_batch=128), True)
        assert state.inference_fn is not None
        spins = qtx.utils.rand_spins(7, 0, device=state.device)  # One full batch and a tail.
        update = torch.full((state.nparams + 1,), 1e-3, device=state.device, dtype=state.dtype)
        for iteration in range(2):
            wf = state(spins)
            expected = reference(spins)
            torch.testing.assert_close(wf, expected, rtol=2e-5, atol=1e-7)
            actual_samples = qtx.sampler.Samples(spins, wf, reweight=1.0)
            ref_samples = qtx.sampler.Samples(spins, expected, reweight=1.0)
            torch.testing.assert_close(hamiltonian.Oloc(state, actual_samples), hamiltonian.Oloc(reference, ref_samples),
                                       rtol=2e-4, atol=5e-5)
            if iteration == 0:
                state.update(update, rescale=False)
                reference.update(update, rescale=False)
        if channels == 64:
            (orbits,) = state._inputs(spins)
            inputs = orbits.flatten(0, 1)
            count = torch.tensor(5, dtype=torch.int32, device=state.device)
            net = state.ansatz[0]
            active = 3 * state.nsymm
            with torch.no_grad():
                actual = counted_res_sum_forward(net, inputs, count, 2, state.nsymm)
                expected = res_sum_forward(net, inputs[:active])
            torch.testing.assert_close(actual[:active], expected, rtol=0, atol=0)
            assert torch.count_nonzero(actual[active:]) == 0

    # Nonuniform site weights detect an incorrect traversal of channels-last features.
    _, state = _system(Config(L=4, depth=4, channels=16), True)
    scale, activation, reduction = state.ansatz[0].layers[-3:]
    reduction.eigval.copy_(torch.linspace(-0.5, 1.0, reduction.eigval.numel(), device=state.device))
    features = torch.randn(3, 16, 4, 4, device=state.device).contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        torch.testing.assert_close(_finish_res_sum(features, (scale, activation, reduction)),
                                   reduction(activation(scale(features))), rtol=1e-12, atol=1e-14)

        _, state = _system(Config(L=10, depth=4, channels=16), True)
        layers = state.ansatz[0].layers[-3:]
        scale, activation, reduction = layers
        features = torch.linspace(-2, 3, 4 * 16 * 100, device=state.device).reshape(4, 16, 10, 10)
        features = features.contiguous(memory_format=torch.channels_last)
        activation.theta0.fill_(-70.0)
        assert bool((reduction.eigval == 1.0).all())
        torch.testing.assert_close(_finish_res_sum(features, layers, local_energy=True),
                                   _finish_res_sum(features, layers), rtol=1e-12, atol=0)

        wide_features = features.clone()
        wide_features[:, 0, 0, 0] = 500.0 / float(scale.scale)
        for values, shift, weight in ((features, -500.0, 1.0),
                                      (wide_features, -70.0, 1.0),
                                      (features, -70.0, 0.5)):
            activation.theta0.fill_(shift)
            reduction.eigval[0] = weight
            expected = _finish_res_sum(values, layers)
            assert bool(expected.isfinite().all())
            torch.testing.assert_close(_finish_res_sum(values, layers, local_energy=True),
                                       expected, rtol=0, atol=0)
    print("Periodic inference agrees with cuDNN for wave functions and local energies.")


def check_projected_exchange_replay():
    import torch
    from examples_torch.run_pipeline import Config
    from examples_torch.workflows import _system
    from quantax_torch.sampler import metropolis

    config = Config(L=4, depth=6, channels=19, kernel_size=2, projected_forward_batch=64)
    _, state = _system(config, True)
    # Nineteen samples give a partial final chunk. Test both training and measurement weighting.
    spins = torch.as_tensor(configurations(), device=state.device).repeat(3, 1)[:19]
    advance = metropolis.NeighborExchange._advance_compact

    def fail_single_capture(sampler, status, uniform, positions, forward, batch):
        result = advance(sampler, status, uniform, positions, forward, batch)
        if len(uniform) == len(spins) and torch.cuda.is_current_stream_capturing():
            raise torch.cuda.OutOfMemoryError("Simulated single-graph allocation failure")
        return result

    for weight, advance_impl, graph_type in (
        (1.0, advance, metropolis._ExchangeGraph),
        (2.0, fail_single_capture, metropolis._ChunkedExchangeGraph),
    ):
        with patch.object(metropolis.NeighborExchange, "_advance_compact", advance_impl):
            eager, captured = _exchange_pair(state, spins, compact=True, reweight=weight)
            assert captured._compact_key is not None
            assert isinstance(captured._cuda_graph, graph_type)
            if weight == 2.0:
                assert set(captured._cuda_graph.graphs) == {9, 1}
            samples = _check_exchange_sweep(eager, captured)
            saved = samples.spins.clone(), samples.wave_function.clone()
            update = torch.linspace(-1e-4, 1e-4, state.nparams + 1, device=state.device, dtype=state.dtype)
            state.update(update, rescale=False)
            _check_exchange_sweep(eager, captured)
            torch.testing.assert_close((samples.spins, samples.wave_function), saved, rtol=0, atol=0)

    status = captured._status
    left, right = captured.neighbors.unbind(1)
    unchanged = status.spins[:, left] == status.spins[:, right]
    uniform = torch.ones_like(status.prob)
    # Zero old probabilities make the acceptance rule take the proposal even when uniform=1.
    status = replace(status, prob=torch.zeros_like(status.prob), propose_prob=torch.full_like(status.propose_prob, 0.5))
    forward, batch = captured._compact_backend()
    for mask in (unchanged, ~unchanged):
        assert mask.any(dim=1).all()
        positions = mask.long().argmax(dim=1)
        with torch.no_grad():
            state._maximum.zero_()
            expected = eager._advance(status, uniform, positions)
            expected_max = state._maximum.clone()
            state._maximum.zero_()
            actual = captured._advance_compact(status, uniform, positions, forward, batch)
        for field in ("spins", "wave_function", "prob", "propose_prob"):
            torch.testing.assert_close(getattr(actual, field), getattr(expected, field), rtol=1e-10, atol=1e-13)
        torch.testing.assert_close(state._maximum, expected_max, rtol=1e-10, atol=1e-13)

    conv = state.ansatz[0][1].conv1
    conv.weight = torch.nn.Parameter(conv.weight.detach() + 1e-3)
    _check_exchange_sweep(eager, captured)
    for inputs in (96, 4096):
        graph = captured._cuda_graph
        state.inference_batch = inputs
        _check_exchange_sweep(eager, captured)
        assert captured._cuda_graph is not graph
        assert captured._compact_key[0] * state.nsymm == inputs
    state.inference_fn = None
    _check_exchange_sweep(eager, captured)
    assert captured._cuda_graph is None
    print("Compacted exchange replay preserves samples, RNG and amplitude scale with single-graph and fallback paths.")


def check_projected_local_energy_replay():
    import torch
    import quantax_torch as qtx
    from examples_torch.run_pipeline import Config
    from examples_torch.workflows import _system
    from quantax_torch.operator import common_operators

    # Batches of 3 connected configurations exercise replay and the short
    # eager tail, even though the test only uses a small lattice and state.
    config = Config(L=4, depth=4, channels=16, nsamples=9, projected_forward_batch=48)
    fast, state = _system(config, True)
    reference, _ = _system(replace(config, projected_local_energy_graph=False), True)
    spins = qtx.utils.rand_spins(config.nsamples, 0, device=state.device)
    mask_limit = 4 * len(fast.op_list[0][1])
    prior = None
    for n in range(3):
        if n:
            spins = spins.roll(1, dims=1)
            update = torch.linspace(-0.003, 0.003, state.nparams + 1, device=state.device, dtype=state.dtype)
            state.update(update, rescale=False)
        if n == 2:
            conv = state.ansatz[0][1].conv1
            conv.weight = torch.nn.Parameter(conv.weight.detach().clone())
        samples = qtx.sampler.Samples(spins, state(spins), reweight=1.0)
        state._maximum.zero_()
        expected = reference.Oloc(state, samples)
        max_expected = state._maximum.clone()
        state._maximum.zero_()
        with (patch.object(common_operators, "_MAX_EXCHANGE_MASK_ELEMENTS", mask_limit),
              patch.object(common_operators, "_replay_exchange", wraps=common_operators._replay_exchange) as replay):
            actual = fast.Oloc(state, samples)
            assert replay.call_count == 2 and fast._local_energy_graph_used
        _, workspace = fast._local_energy_workspaces[torch.cuda.current_stream(spins.device)]
        if n == 1:
            assert workspace is prior
        if n == 2:
            assert workspace is not prior and workspace.graph.pool() == prior.graph.pool()
        prior = workspace
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-11)
        torch.testing.assert_close(state._maximum, max_expected, rtol=0, atol=0)
    # Fully polarized spins have no exchanges and need no graph capture.
    polarized = torch.ones_like(spins[:1])
    torch.testing.assert_close(fast.Oloc(state, polarized), reference.Oloc(state, polarized), rtol=0, atol=0)
    print("Local energy reuses its graph after weight updates and recaptures after replacing parameter storage.")


def check_projected_vjp():
    import torch
    from triton.errors import TritonError

    import quantax_torch as qtx
    from examples_torch.run_pipeline import Config
    from examples_torch.workflows import _system
    from quantax_torch.optimizer import minsr
    from quantax_torch.optimizer import _res_sum_cuda

    batched = minsr.batched_res_sum_vjp

    def require_batched(*args, **kwargs):
        result = batched(*args, **kwargs)
        assert result is not None and result[2]
        return result

    # Both cases split complete orbits, with a short tail. The wide case
    # crosses the reverse chunk limit without depending on the exact limit.
    for size, channels, kernel, n, cap in ((4, 19, 2, 8, 48), (6, 64, 3, 37, 1024)):
        config = Config(L=size, depth=4, channels=channels, kernel_size=kernel, max_parallel=cap)
        hamiltonian, state = _system(config, True)
        spins = qtx.utils.rand_spins(n, 0, device=state.device)
        opt = qtx.optimizer.MinSR(state, hamiltonian, jacobian_batch=2)
        samples = qtx.sampler.Samples(spins, state(spins), reweight=1.0)
        with patch.object(minsr, "batched_res_sum_vjp", return_value=None):
            reference = sorted(opt.jacobian_blocks(spins))
            if size == 4:
                reference_step = opt.get_step(samples)
        with patch.object(minsr, "batched_res_sum_vjp", require_batched):
            actual = sorted(opt.jacobian_blocks(spins))
            if size == 4:
                torch.testing.assert_close(opt.get_step(samples), reference_step, rtol=3e-4, atol=4e-6)
        for (_, got), (_, expected) in zip(actual, reference, strict=True):
            torch.testing.assert_close(got, expected, rtol=3e-5, atol=4e-6)
        if size == 4:
            with patch.object(_res_sum_cuda, "periodic_weight_grad", side_effect=TritonError) as unsupported:
                fallback = sorted(opt.jacobian_blocks(spins))
                attempts = unsupported.call_count
                assert attempts > 0
                torch.testing.assert_close(sorted(opt.jacobian_blocks(spins)), fallback)
                assert unsupported.call_count == attempts
            torch.testing.assert_close(fallback, reference)
    print("Projected periodic VJP agrees with generic autodiff and the MinSR update.")


def check_streamed_jacobian():
    import torch
    from examples_torch.run_pipeline import Config
    from examples_torch.workflows import _system
    from quantax_torch.optimizer import minsr
    from quantax_torch.sampler import Samples

    hamiltonian, state = _system(Config(L=4, depth=6, channels=8, device="cpu", max_parallel=64), True)
    spins = torch.as_tensor(configurations())
    samples = Samples(spins, state(spins), torch.linspace(0.1, 1.9, len(spins)))
    opt = minsr.MinSR(state, hamiltonian, jacobian_batch=3, host_jacobian_cache=False)
    widths = tuple(sum(p.numel() for p in group.parameters() if p.requires_grad)
                   for group in opt._layers[0][1])
    plan = minsr.DeviceJacobianPlan(3, widths, 509, 509, (), stream=True)
    with torch.no_grad():
        rhs = opt.get_Ebar(samples)
        reference = opt._step_with_retry(samples, rhs)
        gram = opt.get_Tmat(samples)
        opt._planned_cache = minsr._JacobianCachePlan(len(spins), "device-blocked", 0, plan)
        torch.testing.assert_close(opt.get_Tmat(samples, _device_plan=plan), gram, rtol=1e-11, atol=1e-11)
        torch.testing.assert_close(opt._step_with_retry(samples, rhs), reference, rtol=1e-8, atol=1e-9)
    # Exercise CUDA retry policy on CPU without allocating device memory.
    initial = replace(opt._planned_cache, retain_before=1, device_plan=replace(
        plan, raw_columns=max(widths), saved_inputs=(0,), stream=False))
    opt._planned_cache = initial
    seen = []

    def simulate(batch, energy):
        assert batch is samples and energy is rhs
        cache = opt._planned_cache
        if cache.cache == "host":
            return reference
        seen.append((cache.retain_before, cache.device_plan.raw_columns,
                     cache.device_plan.stream, cache.device_plan.batch))
        opt._solve_oom = cache.retain_before == 1
        raise torch.cuda.OutOfMemoryError("Simulated CUDA OOM")

    with (patch.object(state, "device", torch.device("cuda")), patch.object(torch.cuda, "empty_cache"),
          patch.object(opt, "_step_from_energy", side_effect=simulate), patch.object(opt._logger, "warning")):
        with np.testing.assert_raises(torch.cuda.OutOfMemoryError):
            opt._step_with_retry(samples, rhs)
        assert opt._planned_cache is initial
        assert seen == [(1, max(widths), False, 3), (0, max(widths), False, 3), (0, 1018, False, 3),
                        (0, 509, False, 3), (0, 509, True, 3), (0, 509, True, 1)]
        opt.host_jacobian_cache = True
        assert opt._step_with_retry(samples, rhs) is reference and opt._planned_cache.cache == "host"
    print("Streaming Jacobian tiles agree with a weighted two-pass update.")


def check_derivative_cache():
    import torch
    import quantax_torch as qtx
    from examples_torch.run_pipeline import Config
    from examples_torch.workflows import _system
    from quantax_torch.optimizer import minsr
    from quantax_torch.optimizer._device_jacobian import DeviceJacobianPlan, plan_device_jacobian

    hamiltonian, state = _system(Config(L=4, depth=6, channels=19), True)
    spins = torch.as_tensor(configurations(), device=state.device)
    weights = torch.linspace(0.1, 1.9, len(spins), device=state.device, dtype=state.dtype)
    samples = qtx.sampler.Samples(spins, state(spins), weights)
    opt = qtx.optimizer.MinSR(state, hamiltonian, jacobian_batch=2)
    blocks = []
    gram = opt.get_Tmat(samples, _blocks=blocks, _native_cache=True)
    torch.testing.assert_close(gram, opt.get_Tmat(samples), rtol=0, atol=0)
    native_bytes = sum(block.numel() * block.element_size() for block in blocks)
    # Keep the local-energy right-hand side fixed across cache strategies.
    with patch.object(opt, "get_Ebar", return_value=opt.get_Ebar(samples)):
        with patch.object(opt, "_cache_budget", return_value=0):
            reference = opt.get_step(samples)
        for budget, plan in ((2 * native_bytes, ("normalized", None)),
                             (native_bytes, ("native", None)),
                             (blocks[-1].numel() * blocks[-1].element_size(), ("native", 1))):
            with patch.object(opt, "_cache_budget", return_value=budget):
                assert opt._cache_plan(samples, 8) == plan
                torch.testing.assert_close(opt.get_step(samples), reference, rtol=1e-11, atol=1e-11)
        opt.jacobian_batch = 3
        with patch.object(opt, "_cache_budget", return_value=0):
            batched_reference = opt.get_step(samples)
        with (patch.object(opt, "_cache_budget", return_value=0),
              patch.object(minsr, "_DERIVATIVE_CACHE_BYTES", native_bytes // 2)):
            actual = opt.get_step(samples)
            assert opt._last_cache_plan == ("host", None)
            torch.testing.assert_close(actual, batched_reference, rtol=1e-11, atol=1e-11)
        split_blocks = []
        split_gram = opt.get_Tmat(samples, _blocks=split_blocks, _native_cache=True, _host_cache=True)
        assert all(block.device.type == "cpu" and block.dtype == torch.float32 for block in split_blocks)
        torch.testing.assert_close(split_gram, opt.get_Tmat(samples), rtol=0, atol=0)
        for dtype in (torch.float32, torch.float64):
            weight = samples.reweight_factor.to(dtype)
            raw = split_blocks[0]
            expected = opt._normalized_block(raw.to(state.device), weight, with_mean=True)
            torch.testing.assert_close(opt._normalized_block(raw, weight, with_mean=True), expected, rtol=0, atol=0)
        with (patch.object(opt, "_cache_plan", return_value=("host", None)),
              patch.object(minsr, "_HOST_JACOBIAN_BLOCK_BYTES", len(spins) * 8 * 1024)):
            tiles = []
            tiled_gram = opt.get_Tmat(samples, _blocks=tiles, _native_cache=True, _host_cache=True)
            assert len(tiles) > len(split_blocks)
            assert all(tile.shape[0] == len(spins) and tile.shape[1] <= 1024 for tile in tiles)
            torch.testing.assert_close(tiled_gram, split_gram, rtol=1e-12, atol=1e-14)
            # Column tiling changes the order of FP64 sums before the pseudoinverse.
            torch.testing.assert_close(opt.get_step(samples), batched_reference, rtol=1e-9, atol=1e-10)
        with (patch.object(opt, "_cache_budget", return_value=blocks[-1].numel() * blocks[-1].element_size()),
              patch.object(opt, "_block_vjp", wraps=opt._block_vjp) as backward):
            actual = opt.get_step(samples)
            assert opt._last_cache_plan == ("native", 1)
            nbatches = (len(spins) + opt.jacobian_batch - 1) // opt.jacobian_batch
            assert backward.call_count == nbatches * (2 * len(blocks) - 1)
            torch.testing.assert_close(actual, batched_reference, rtol=1e-11, atol=1e-11)
        get_Tmat = opt.get_Tmat

        with patch.object(minsr, "_cuda_memory", return_value=(2**30, 8 * 2**30)):
            opt.plan_jacobian_cache(samples)
        assert opt._planned_cache.cache == "normalized"

        def fail_with_planned_cache(batch, **kwargs):
            assert batch is samples
            if opt._planned_cache.cache == "normalized":
                raise torch.cuda.OutOfMemoryError("Simulated allocation failure with a planned GPU cache")
            assert opt._planned_cache.cache is None
            return get_Tmat(batch, **kwargs)

        with patch.object(opt, "get_Tmat", side_effect=fail_with_planned_cache) as attempts:
            torch.testing.assert_close(opt.get_step(samples), batched_reference, rtol=1e-11, atol=1e-11)
            assert attempts.call_count == 2
            torch.testing.assert_close(opt.get_step(samples), batched_reference, rtol=1e-11, atol=1e-11)
            assert attempts.call_count == 3
        opt._planned_cache = None

        def fail_with_expanded_cache(*args, **kwargs):
            if opt._cache_limit is None:
                assert opt._last_cache_plan == ("native", None)
                raise torch.cuda.OutOfMemoryError("Simulated allocation failure with full derivative cache")
            return get_Tmat(*args, **kwargs)

        with (patch.object(minsr, "_DERIVATIVE_CACHE_BYTES", 1),
              patch.object(opt, "_cache_budget", return_value=native_bytes),
              patch.object(opt, "get_Tmat", side_effect=fail_with_expanded_cache) as attempts):
            actual = opt.get_step(samples)
            assert attempts.call_count == 2
            assert opt.jacobian_batch == 3 and opt._last_cache_plan == (None, None)
            torch.testing.assert_close(actual, batched_reference, rtol=1e-11, atol=1e-11)
    print("Normalized, native, partial and host caches agree with a two-pass weighted MinSR update.")

    # The all-sample buffer can stop in the middle of a convolution's
    # gradient and at a short tail, while keeping the host Gram tile order.
    widths = tuple(sum(p.numel() for p in group.parameters() if p.requires_grad)
                   for group in opt._layers[0][1])
    columns = 1009
    sliced = DeviceJacobianPlan(batch=3, widths=widths, columns=columns, raw_columns=2 * columns,
                                saved_inputs=(0, len(widths) - 1))
    assert sliced.sliced
    with patch.object(minsr, "_HOST_JACOBIAN_BLOCK_BYTES", len(spins) * 8 * columns):
        rhs = opt.get_Ebar(samples)
        opt._planned_cache = minsr._JacobianCachePlan(len(spins), "host")
        expected = opt._step_with_retry(samples, rhs)
        expected_gram = opt.get_Tmat(samples, _host_cache=True)
        opt._planned_cache = minsr._JacobianCachePlan(len(spins), "device-blocked", 0, sliced)
        actual_gram = opt.get_Tmat(samples, _device_plan=sliced)
        actual = opt._step_with_retry(samples, rhs)
        torch.testing.assert_close(actual_gram, expected_gram, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)

        streamed = replace(sliced, raw_columns=columns, saved_inputs=(), stream=True)
        torch.testing.assert_close(opt.get_Tmat(samples, _device_plan=streamed), expected_gram, rtol=0, atol=0)
        # Force both column reduction and streaming before allowing the VJP.
        def require_streaming(batch, **kwargs):
            assert batch is samples and not kwargs.get("_host_cache")
            if not kwargs["_device_plan"].stream:
                raise torch.cuda.OutOfMemoryError("Simulated GPU tile allocation failure")
            return get_Tmat(batch, **kwargs)

        with (patch.object(opt, "host_jacobian_cache", False),
              patch.object(opt, "get_Tmat", side_effect=require_streaming) as attempts):
            actual = opt._step_with_retry(samples, rhs)
            assert attempts.call_count == 3 and opt._planned_cache.device_plan == streamed
            torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)

    estimate = dict(samples=10000, batch=1000, widths=(185280, 221568, 221568, 221568, 221504),
                    columns=26843, host_columns=26843, feature_bytes=np.int32(16 * 100 * 64 * 4),
                    save_features=False)
    assert plan_device_jacobian(**estimate, budget=20 * 2**30).raw_columns == 53686
    assert plan_device_jacobian(**estimate, budget=19 * 2**30).raw_columns == 26843
    assert plan_device_jacobian(**estimate, budget=16 * 2**30).stream
    assert plan_device_jacobian(**estimate, budget=6 * 2**30) is None
    print("GPU column slicing preserves the host Gram tile order and fits the planned budget.")


def check_ozaki_gram():
    """Check the optional packaged library without requiring it on all hosts."""
    import torch
    from examples_torch.run_pipeline import Config
    from examples_torch.workflows import _system
    from quantax_torch.optimizer import MinSR

    hamiltonian, state = _system(Config(depth=4, channels=16), False)
    opt = MinSR(state, hamiltonian, ozaki_cublas="auto")
    if opt.ozaki_cublas is None:
        print("Ozaki Gram check skipped: packaged cuBLAS unavailable.")
        return
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        block = torch.randn(512, 4096, device="cuda", dtype=torch.float64)
        original = torch.randn(512, 512, device="cuda", dtype=torch.float64)
        result = original.clone()
        opt._ozaki_gram.add_lower_(result, block)
        expected = original + (block @ block.mT).tril()
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(result, expected, rtol=2e-13, atol=1e-11)
    print(f"Ozaki Gram agrees with FP64 GEMM on a non-default stream: {opt.ozaki_cublas}")


def check_cuda_gram_syrk():
    import torch
    from quantax_torch.optimizer import _cuda_gram
    from quantax_torch.optimizer._cuda_gram import add_gram_lower_, add_gram_tiled_, mirror_gram_, tune_gram

    # A non-default stream detects dispatch on the wrong cuBLAS stream.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        block = torch.randn(71, 4133, device="cuda", dtype=torch.float64)
        original = torch.randn(71, 71, device="cuda", dtype=torch.float64)
        result = original.clone()
        dense = block @ block.mT
        tiled = torch.zeros_like(result)
        add_gram_tiled_(tiled, block, 24)
        mirror_gram_(tiled, 24, False)
        torch.testing.assert_close(tiled, dense, rtol=2e-13, atol=1e-11)
        with patch.object(_cuda_gram, "add_gram_lower_", return_value=False):
            assert tune_gram(tiled, block, 24) in ("full GEMM", "tiled GEMM")
        assert not torch.count_nonzero(tiled)
        assert not add_gram_lower_(result, block[:, ::2])
        if not add_gram_lower_(result, block):
            print("Native CUDA triangular Gram check skipped: cuBLAS path unavailable.")
            return
        expected = original + dense.tril()
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(result, expected, rtol=2e-13, atol=1e-11)
    print("Native CUDA triangular Gram agrees with FP64 GEMM on a non-default stream.")


def check_cuda_eigh_cache():
    from types import SimpleNamespace

    import torch
    from quantax_torch.optimizer.solver import _release_eigh_cache

    if torch.version.cuda is None:
        return
    matrix = torch.empty((4, 4), device="cuda", dtype=torch.float64)
    size = matrix.numel() * matrix.element_size()
    with (patch.object(torch.cuda, "mem_get_info", return_value=(size, 20 * size)) as memory,
          patch.object(torch.cuda, "memory_stats", return_value={
              "reserved_bytes.all.current": 12 * size,
              "allocated_bytes.all.current": 2 * size,
          }) as stats,
          patch.object(torch.cuda, "empty_cache") as release,
          patch.object(torch.backends.cuda, "preferred_linalg_library",
                       return_value=SimpleNamespace(name="Cusolver")) as backend):
        _release_eigh_cache(matrix)
        release.assert_called_once()
        memory.return_value = (10 * size, 20 * size)
        _release_eigh_cache(matrix)
        memory.return_value = (size, 20 * size)
        stats.return_value["inactive_split_bytes.all.current"] = 10 * size
        _release_eigh_cache(matrix)
        backend.return_value = SimpleNamespace(name="Magma")
        stats.return_value["inactive_split_bytes.all.current"] = 0
        _release_eigh_cache(matrix)
        release.assert_called_once()
    print("Large FP64 solves release reusable CUDA cache only under device memory pressure.")


def check_cuda_derivative_batches():
    import torch
    import quantax_torch as qtx
    from examples_torch.run_pipeline import Config
    from examples_torch.workflows import _system
    from quantax_torch.optimizer import minsr

    hamiltonian, state = _system(Config(L=4, depth=4, channels=4), True)
    spins = torch.as_tensor(configurations(), device=state.device)
    opt = qtx.optimizer.MinSR(state, hamiltonian)
    capacity = 8 * 2**30
    with patch.object(minsr, "_cuda_memory", return_value=(capacity, capacity)):
        assert opt._derivative_batch(spins) == len(spins)
        expected = dict(opt.jacobian_blocks(spins))
    with patch.object(minsr, "_cuda_memory", return_value=(capacity // 10, capacity)):
        assert opt._derivative_batch(spins) == 2
        actual = dict(opt.jacobian_blocks(spins))
    for block in expected:
        torch.testing.assert_close(actual[block], expected[block], rtol=3e-5, atol=2e-6)

    samples = qtx.sampler.Samples(spins, state(spins), reweight=1.0)
    get_Tmat = opt.get_Tmat

    def fail_full_batch(*args, **kwargs):
        if opt._jacobian_batch_limit is None:
            opt._last_jacobian_batch = len(spins)
            raise torch.cuda.OutOfMemoryError("Simulated derivative activation allocation failure")
        return get_Tmat(*args, **kwargs)

    with (patch.object(minsr, "_cuda_memory", return_value=(capacity, capacity)),
          patch.object(opt, "_cache_budget", return_value=0),
          patch.object(opt, "get_Ebar", wraps=opt.get_Ebar) as energy,
          patch.object(opt, "get_Tmat", side_effect=fail_full_batch)):
        assert opt.get_step(samples).isfinite().all()
        energy.assert_called_once()
    assert opt.jacobian_batch is None and opt._last_jacobian_batch == len(spins) // 2

    hamiltonian, state = _system(Config(depth=30, channels=64), False)
    spins = torch.empty((1000, state.nsites), device=state.device, dtype=torch.int8)
    opt = qtx.optimizer.MinSR(state, hamiltonian)
    with patch.object(minsr, "_cuda_memory", return_value=(10 * 2**30, 12 * 2**30)):
        assert opt._derivative_batch(spins) == len(spins)
        opt._jacobian_batch_limit = len(spins) // 2
        assert 2 < opt._derivative_batch(spins) < opt._jacobian_batch_limit

    hamiltonian, state = _system(Config(depth=30, channels=64), True)
    spins = torch.empty((1000, state.nsites), device=state.device, dtype=torch.int8)
    opt = qtx.optimizer.MinSR(state, hamiltonian)
    with patch.object(minsr, "_cuda_memory", return_value=(10 * 2**30, 12 * 2**30)):
        assert 64 <= opt._derivative_batch(spins) < len(spins)
    print("CUDA Jacobian batches respond to memory headroom and shrink after an allocation failure.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export-jax", type=Path)
    mode.add_argument("--reference", type=Path)
    mode.add_argument("--cuda-fast-paths", action="store_true")
    mode.add_argument("--transformer", action="store_true")
    mode.add_argument("--pure-transformer", action="store_true")
    args = parser.parse_args()
    if args.export_jax is not None:
        export_jax(args.export_jax)
    elif args.cuda_fast_paths:
        check_cuda_fast_paths()
    elif args.transformer:
        check_transformer()
    elif args.pure_transformer:
        check_transformer("transformer")
    else:
        check(args.reference)


if __name__ == "__main__":
    main()
