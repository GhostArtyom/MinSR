import logging
import math
import re
import sys
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, distribution
from itertools import islice
from operator import index
from pathlib import Path

import torch
from torch import distributed
from torch.func import functional_call, vjp, vmap

from ._cuda_gram import OzakiGram, OzakiLibraryUnavailable, add_gram_lower_, add_gram_tiled_, mirror_gram_, tune_gram
from ._device_jacobian import DeviceJacobianPlan, device_jacobian_adjoint, device_jacobian_blocks, plan_device_jacobian
from ._res_sum import batched_res_sum_vjp
from .solver import minsr_pinv_eig
from .tdvp import TDVP, _stack_components
from ..nn import Sequential
from ..nn._cuda_support import periodic_cuda_issue
from ..nn.sum_nets import ResBlock
from ..nn.transformer import _ConvTransformerBlock, _PeriodicTransformerBlock
from ..sampler import Samples


_DERIVATIVE_CACHE_BYTES = 320 * 2**20
_HOST_JACOBIAN_BLOCK_BYTES = 2 * 2**30


@dataclass(frozen=True)
class _JacobianCachePlan:
    samples: int
    cache: str | None
    retain_before: int | None = None
    device_plan: DeviceJacobianPlan | None = None


def _cuda_memory(device):
    """Return allocator headroom and physical capacity in bytes."""
    free, total = torch.cuda.mem_get_info(device)
    with torch.cuda.device(device):
        device_index = torch.cuda.current_device()
        limit = int(total * torch.cuda.get_per_process_memory_fraction(device_index))
    stats = torch.cuda.memory_stats(device)
    allocated = stats.get("allocated_bytes.all.current", 0)
    reserved = stats.get("reserved_bytes.all.current", 0)
    fragmented = stats.get("inactive_split_bytes.all.current", 0)
    reusable = max(0, reserved - allocated - fragmented)
    return max(0, min(free + reusable, limit - allocated - fragmented)), total


def _retry_batch(batch_size, message, device):
    request = re.search(r"allocate (\d+(?:\.\d+)?) (bytes|[KMGT]iB)\b", message)
    if request is not None:
        unit = ("bytes", "KiB", "MiB", "GiB", "TiB").index(request[2])
        requested = float(request[1]) * 1024**unit
        try:
            available, _ = _cuda_memory(device)
        except RuntimeError:
            return batch_size // 2
        if 0 < available < requested:
            # Estimate how many samples fit with 20% headroom. The
            # failed allocation may also include fixed-size buffers.
            return max(1, int(0.8 * batch_size * available / requested))
    return batch_size // 2


def _active_params(module):
    return {name: p.detach() for name, p in module.named_parameters() if p.requires_grad}


def _block_layers(net, *, split_conv_attention=False):
    if not _active_params(net):
        return Sequential([]), [], net
    if not isinstance(net, Sequential):
        return Sequential([]), [net], Sequential([])
    active = [i for i, layer in enumerate(net) if _active_params(layer)]
    width = math.isqrt(len(active))
    start = active[0]
    prefix = net[:start]
    ends = {active[min(i, len(active) - 1)] + 1 for i in range(width - 1, len(active) + width - 1, width)}
    if split_conv_attention:
        # Keep periodic convolutions eligible for the batched ResSum VJP.
        for i in active:
            if type(net[i]) is _ConvTransformerBlock:
                ends.update((i, i + 1))
    blocks = []
    for end in sorted(ends):
        if any(start <= i < end for i in active):
            blocks.append(net[start:end])
            start = end
    return prefix, blocks, net[start:]


def _on_orbits(module, x, params=None):
    def call(values):
        return module(values) if params is None else functional_call(module, params, (values,))

    if isinstance(module, Sequential):
        return call(x)
    return vmap(call)(x)


class MinSR(TDVP):
    """Compute the sample Gram matrix and step over parameter blocks.

    ``jacobian_batch`` bounds the number of sampled configurations in a
    derivative batch. When omitted, CUDA chooses it from allocator headroom
    and estimated temporary storage. Call ``plan_jacobian_cache`` before the
    first update to reuse a CUDA cache plan throughout training. Gram
    construction and the solve use all samples in double precision.

    ``ozaki_cublas`` optionally selects a cuBLAS shared library for real
    single-device FP64 Gram updates with Ozaki DSYRK. "auto" tries the
    version installed as a project dependency on eligible devices.

    ``energy_spike_guard`` centers the right-hand side at the reweighted
    mean when the two energy means differ by more than three weighted
    standard deviations. It limits below-average-weight energy residuals
    to three weighted standard deviations times the square root of the
    sample count.
    """

    def __init__(self, state, hamiltonian, solver=None, *, jacobian_batch=None, process_group=None, logger=None,
                 local_energy_observer=None, tune_cuda_backends=True, energy_spike_guard=False, ozaki_cublas=None,
                 host_jacobian_cache=True):
        super().__init__(state, hamiltonian, solver=minsr_pinv_eig() if solver is None else solver,
                         local_energy_observer=local_energy_observer, energy_spike_guard=energy_spike_guard)
        if self.vs_type == 1:
            raise ValueError("MinSR does not support non-holomorphic complex parameters.")
        if jacobian_batch is not None:
            jacobian_batch = index(jacobian_batch)
            if jacobian_batch < 1:
                raise ValueError("jacobian_batch must be positive.")
        self.jacobian_batch = jacobian_batch
        self.host_jacobian_cache = host_jacobian_cache
        self._logger = logger if logger is not None else logging.getLogger(__name__)
        self.process_group = process_group
        self._layers = tuple(_block_layers(net, split_conv_attention=state.device.type == "cuda")
                             for net in state.ansatz)
        self._complex_params = any(p.is_complex() for p in state.parameters())
        complex_derivatives = self.vs_type == 2 or self._complex_params or state.dtype.is_complex
        self._derivative_dtype = torch.complex128 if complex_derivatives else torch.float64
        self._gram_dtype = torch.float64 if self.vs_type == 2 else self._derivative_dtype
        self._ozaki_gram = self._init_ozaki_gram(ozaki_cublas, complex_derivatives)
        self._vjp_backends = set()
        self._vjp_backend_choices = {}
        self._gram_backends = set()
        self._gram_block_backends = []
        self._gram_backend_choices = {}
        self._tune_cuda_backends = tune_cuda_backends
        self._default_gram_backend = None if tune_cuda_backends else "tiled GEMM"
        self._last_cache_plan = (None, None)
        self._planned_cache = None
        self._cache_limit = None
        self._jacobian_batch_limit = None
        self._last_jacobian_batch = None

    def _init_ozaki_gram(self, library, complex_derivatives):
        if library is None:
            return None
        device = self.state.device
        eligible = (self.process_group is None and device.type == "cuda"
                    and self.vs_type == 0 and not complex_derivatives)
        if library != "auto":
            if not eligible:
                raise ValueError("Ozaki DSYRK requires a real single-device CUDA MinSR state.")
            return OzakiGram(library, device)

        if (not eligible or torch.are_deterministic_algorithms_enabled()
                or torch.cuda.get_device_capability(device) < (8, 0)):
            return None
        try:
            package = distribution("nvidia-cublas")
        except PackageNotFoundError:
            if sys.platform == "win32":
                return None
            path = Path(sys.prefix) / "lib" / "minsr-cublas" / "libcublas.so.13"
        else:
            relative = ("nvidia/cu13/bin/x86_64/cublas64_13.dll" if sys.platform == "win32"
                        else "nvidia/cu13/lib/libcublas.so.13")
            path = package.locate_file(relative)
        if not path.is_file():
            return None
        try:
            return OzakiGram(path, device)
        except (OSError, AttributeError, OzakiLibraryUnavailable) as error:
            self._logger.warning(f"Local Ozaki cuBLAS unavailable. Using native Gram. {error}")
            return None

    @property
    def ozaki_cublas(self):
        return None if self._ozaki_gram is None else self._ozaki_gram.path

    def _derivative_batch(self, spins, *, host_cache=False):
        count = len(spins)
        cap = min(count, self._jacobian_batch_limit or count)
        if self.jacobian_batch is not None:
            return min(cap, self.jacobian_batch)
        if cap <= 1 or not spins.is_cuda:
            return cap
        try:
            available, total = _cuda_memory(spins.device)
        except RuntimeError:
            return 2
        params = tuple(self.state.parameters())
        dtype_bytes = max((param.element_size() for param in params), default=spins.element_size())
        total_params = sum(param.numel() for param in params)
        blocks = [block for _, layers, _ in self._layers for block in layers]
        widest_block = max((sum(p.numel() for p in block.parameters() if p.requires_grad) for block in blocks),
                           default=total_params)
        channels = max((p.shape[0] for p in params if p.ndim >= 3), default=1)
        orbit = self.state.nsymm * max(getattr(net, "direction_count", 1) for net in self.state.ansatz)
        feature_bytes = orbit * int(self.state.nsites) * channels * dtype_bytes
        derivative_bytes = dtype_bytes * (2 if self.vs_type == 2 else 1)
        activations = 2 * (len(blocks) + 4) * feature_bytes
        block_row = widest_block * derivative_bytes
        centering = 2 * widest_block * self._derivative_dtype.itemsize
        if host_cache:
            centering = min(centering, 2 * _HOST_JACOBIAN_BLOCK_BYTES // count)
        native_rows = 0 if host_cache else total_params * derivative_bytes
        budget = available - total // 10

        # A full batch streams parameter blocks. Native derivatives can
        # accumulate for the solve, but there is no separate output assembly
        # during differentiation. Budget the overlapping activations and the
        # larger of block construction and accumulated derivatives/centering.
        full_bytes = count * (activations + max(3 * block_row, native_rows + centering))
        if cap == count and full_bytes <= budget:
            return count

        # A split batch assembles full-sample native buffers while computing
        # each chunk. Centering then needs space for a promoted block.
        fixed = count * (native_rows + centering)
        per_sample = max(1, 3 * (activations + block_row))
        # Try at least two samples unless an actual OOM has lowered the cap.
        return max(2, min(cap, count - 1, (budget - fixed) // per_sample))

    @torch.no_grad()
    def _prepare(self, spins):
        """Save only the inputs to the parameter blocks and the final output cotangents."""
        inputs = self.state._inputs(spins)
        shapes = [x.shape[1:-1] for x in inputs]
        positions = []
        endpoints = []
        for net, (prefix, blocks, tail), x in zip(self.state.ansatz, self._layers, inputs, strict=True):
            orbit_size = math.prod(x.shape[1:-1])
            chunks = []
            ends = []
            forward_batch = self.state.max_parallel
            directions = getattr(net, "direction_count", 1)
            max_samples = len(spins) if forward_batch is None else max(1, forward_batch // (orbit_size * directions))
            for s in x.reshape(len(spins), orbit_size, -1).split(max_samples):
                def apply(module, values):
                    result = _on_orbits(module, values.flatten(0, 1))
                    return result.unflatten(0, values.shape[:2])

                step_inputs = []
                values = apply(prefix, s)
                for block in blocks:
                    step_inputs.append(values)
                    values = apply(block, values)
                if not blocks:
                    values = apply(tail, values)
                chunks.append(step_inputs)
                ends.append(values)
            positions.append([torch.cat(group) if len(group) > 1 else group[0] for group in zip(*chunks)])
            endpoint = torch.cat(ends) if len(ends) > 1 else ends[0]
            endpoints.append(endpoint)

        def cotangents(*values):
            def projected(*before):
                outputs = []
                for (_, blocks, tail), value, shape in zip(self._layers, before, shapes):
                    wf = _on_orbits(tail, value) if blocks else value
                    outputs.append(wf.reshape(shape))
                psi = self.state.output_fn(tuple(outputs))
                return psi / psi.detach()

            psi, pullback = vjp(projected, *values)
            real = pullback(torch.ones_like(psi))
            if self.vs_type == 2:
                imag = pullback(torch.full_like(psi, 1j))
                return real, imag
            return real, ()

        real, imag = vmap(cotangents)(*endpoints)
        return positions, real, imag

    @torch.no_grad()
    def _block_vjp(self, block, x, delta_real, delta_imag, propagate, *, selected=None):
        if delta_imag is None and not self._complex_params:
            directions = (x.ndim == 6 and type(block) is Sequential and len(block)
                          and type(block[0]) is ResBlock and block[0].conv1.weight.ndim == 4)
            features = x.flatten(1, 2) if directions else x
            delta = delta_real.flatten(1, 2) if directions else delta_real
            result = batched_res_sum_vjp(block, features, delta, propagate, self.state.max_parallel,
                                         self._vjp_backend_choices, tune_backend=self._tune_cuda_backends,
                                         selected=selected)
            if result is not None:
                jac, upstream, periodic = result
                self._vjp_backends.add("periodic" if periodic else "unfold")
                if directions and upstream is not None:
                    upstream = upstream.unflatten(1, x.shape[1:3])
                return jac, upstream, None
        self._vjp_backends.add("autograd")
        if selected is None:
            params = _active_params(block)
        else:
            selected_params = {p for conv in selected for p in conv.parameters()}
            params = {name: p.detach() for name, p in block.named_parameters()
                      if p.requires_grad and p in selected_params}

        def backward_one(x, real, imag=None):
            if propagate:
                _, pullback = vjp(lambda p, s: _on_orbits(block, s, p), params, x)
            else:
                _, pullback = vjp(lambda p: _on_orbits(block, x, p), params)
            back_real = pullback(real)
            grad_real = torch.cat([p.flatten() for p in back_real[0].values()])
            upstream_real = back_real[1] if propagate else torch.empty(0, device=x.device)
            if imag is None:
                grad = grad_real.conj() if self._complex_params else grad_real
                return grad, upstream_real
            back_imag = pullback(imag)
            grad_imag = torch.cat([p.flatten() for p in back_imag[0].values()])
            upstream_imag = back_imag[1] if propagate else torch.empty(0, device=x.device)
            return torch.complex(grad_real, grad_imag), upstream_real, upstream_imag

        chunk = None
        if (x.is_cuda and self.state.max_parallel is not None and type(block) is Sequential
                and (selected is not None or any(type(layer) is _ConvTransformerBlock
                     or (self.state.nsymm > 2 and type(layer) is _PeriodicTransformerBlock) for layer in block))):
            chunk = max(1, self.state.max_parallel // x.shape[1])
        batched = vmap(backward_one, chunk_size=chunk)
        if delta_imag is None:
            jac, real = batched(x, delta_real)
            return jac, real, None
        jac, real, imag = batched(x, delta_real, delta_imag)
        return jac, real, imag

    def _differentiate(self, spins, first_block=0):
        positions, real, imag = self._prepare(spins)
        block_index = sum(len(blocks) for _, blocks, _ in self._layers)
        for i in reversed(range(len(self._layers))):
            _, blocks, _ = self._layers[i]
            r = real[i]
            im = imag[i] if imag else None
            for j in reversed(range(len(blocks))):
                block_index -= 1
                if block_index < first_block:
                    return
                jac, r, im = self._block_vjp(blocks[j], positions[i][j], r, im,
                                             propagate=j > 0 and block_index > first_block)
                yield block_index, jac

    def _native_jacobian_blocks(self, spins, first_block=0, *, host_cache=False):
        spins = torch.as_tensor(spins, device=self.state.device)
        nsamples = len(spins)
        batch_size = self._derivative_batch(spins, host_cache=host_cache)
        self._last_jacobian_batch = batch_size
        if batch_size >= nsamples:
            for i, jac in self._differentiate(spins, first_block):
                yield i, jac.cpu() if host_cache else jac
            return

        # Keep only this sample batch's activations. Write its derivatives
        # into full-size parameter blocks before centering across samples.
        blocks = {}
        device = "cpu" if host_cache else spins.device
        for start in range(0, nsamples, batch_size):
            end = min(start + batch_size, nsamples)
            for i, jac in self._differentiate(spins[start:end], first_block):
                if i not in blocks:
                    blocks[i] = jac.new_empty((nsamples, jac.shape[1]), device=device)
                blocks[i][start:end].copy_(jac)
        for i in tuple(blocks):
            yield i, blocks.pop(i)

    def jacobian_blocks(self, spins):
        """Yield double-precision logarithmic derivatives in reverse network order."""
        for i, jac in self._native_jacobian_blocks(spins):
            yield i, jac.to(self._derivative_dtype)

    def _host_jacobian_blocks(self, spins):
        # Each tile retains every sample for centering and cross-sample products.
        bytes_per_column = max(1, len(spins)) * self._derivative_dtype.itemsize
        width = max(1, _HOST_JACOBIAN_BLOCK_BYTES // bytes_per_column)
        for i, jac in self._native_jacobian_blocks(spins, host_cache=True):
            # Gram and the cached adjoint both reverse this iteration order.
            for tile in reversed(jac.split(width, dim=1)):
                yield i, tile

    def _normalized_block(self, jac, weight, *, with_mean=False):
        if jac.device.type == "cpu" and weight.is_cuda:
            # The host cache owns FP32 data. Center a fresh FP64 copy in place
            # so GPU storage scales with one parameter block and its reduction.
            jac = jac.contiguous().to(weight.device).to(self._derivative_dtype)
            mean = (jac * weight[:, None]).mean(dim=0) if with_mean else None
            weight = weight.to(jac.real.dtype)
            jac.sub_(jac.mean(dim=0)).mul_((weight[:, None] / len(weight)).sqrt())
            return (jac, mean) if with_mean else jac
        if (type(self) is MinSR and self.vs_type == 0 and self._derivative_dtype == torch.float64
                and jac.is_cuda and jac.dtype in (torch.float32, torch.float64) and jac.is_contiguous()
                and 512 <= len(jac) <= 1024 and jac.shape[1] >= 4096 and not jac.is_neg()
                and weight.dtype == torch.float64 and weight.is_contiguous() and not weight.is_neg()
                and not torch.are_deterministic_algorithms_enabled()
                and not (torch.is_grad_enabled() and (jac.requires_grad or weight.requires_grad))
                and periodic_cuda_issue(jac.device) is None):
            from triton.errors import TritonError

            from ._cuda_center import center_jacobian

            try:
                return center_jacobian(jac, weight, with_mean)
            except TritonError:
                pass
        jac = jac.to(self._derivative_dtype)
        if with_mean:
            mean = (jac * weight[:, None]).mean(dim=0)
        weight = weight.to(jac.real.dtype)
        centered = self._center_jacobian(jac, weight)
        block = _stack_components(centered) if self.vs_type == 2 else centered
        return (block, mean) if with_mean else block

    def get_Tmat(self, samples, *, _blocks=None, _native_cache=False, _retain_before=None, _host_cache=False,
                 _device_plan=None):
        self._gram_block_backends.clear()
        size = samples.nsamples * (2 if self.vs_type == 2 else 1)
        dtype = self._gram_dtype
        T = torch.zeros((size, size), device=self.state.device, dtype=dtype)
        means = []
        group = self.process_group
        rank = 0 if group is None else distributed.get_rank(group)
        world = 1 if group is None else distributed.get_world_size(group)
        tile = 128 if size <= 1024 else 256 if size <= 4096 else 512
        tune = (self._ozaki_gram is None and group is None and self.vs_type == 0
                and T.is_cuda and dtype == torch.float64 and size >= 512
                and not torch.are_deterministic_algorithms_enabled()
                and not (torch.is_grad_enabled() and samples.reweight_factor.requires_grad))
        if tune:
            with torch.cuda.device(T.device):
                tune = not torch.cuda.is_current_stream_capturing()
        backend = "full GEMM"
        mirror = False
        lower_only = False
        if _device_plan is not None:
            width = min(max(_device_plan.widths), _device_plan.columns)
            scratch = torch.empty((size * width,), dtype=dtype, device=T.device)
            blocks = device_jacobian_blocks(self, samples.spins, _device_plan, scratch)
        elif _host_cache:
            blocks = self._host_jacobian_blocks(samples.spins)
        elif _native_cache:
            blocks = self._native_jacobian_blocks(samples.spins)
        else:
            blocks = self.jacobian_blocks(samples.spins)
        weight = samples.reweight_factor
        if _device_plan is not None:
            weight = weight.to(self._derivative_dtype)
            scale = (weight / samples.nsamples).sqrt()[:, None]
        for i, raw in blocks:
            owned = i % world == rank
            if _device_plan is not None:
                block = scratch[:raw.numel()].view(raw.shape)
                if not _device_plan.stream:
                    block.copy_(raw)
                mean = (block.mT @ weight) / samples.nsamples
                block.sub_(block.mean(dim=0)).mul_(scale)
            elif owned and type(self) is MinSR:
                block, mean = self._normalized_block(raw, weight, with_mean=True)
            else:
                jac = raw.to(self._derivative_dtype)
                mean = (jac * weight[:, None]).mean(dim=0)
                if owned:
                    block = self._normalized_block(jac, weight)
            means.append(mean)
            if owned:
                wide = block.shape[1] >= 4096
                if tune and len(means) == 1 and wide:
                    backend = self._default_gram_backend
                    if backend is None:
                        key = (T.device, block.shape)
                        if key not in self._gram_backend_choices:
                            with torch.cuda.device(T.device):
                                self._gram_backend_choices[key] = tune_gram(T, block, tile)
                        backend = self._gram_backend_choices[key]
                if self._ozaki_gram is not None:
                    self._ozaki_gram.add_lower_(T, block)
                    lower_only = True
                    block_backend = "Ozaki FP64 DSYRK"
                elif wide and backend == "cuBLAS SYRK" and add_gram_lower_(T, block):
                    lower_only = True
                    block_backend = "cuBLAS SYRK"
                elif wide and backend == "tiled GEMM":
                    add_gram_tiled_(T, block, tile)
                    mirror = True
                    block_backend = "tiled GEMM"
                else:
                    T.addmm_(block, block.mH)
                    block_backend = "full GEMM"
                self._gram_backends.add(block_backend)
                self._gram_block_backends.append((i, block.shape[1], block_backend))
                if _blocks is not None and (_retain_before is None or i < _retain_before):
                    _blocks.append(raw if _native_cache else block)
                del block
            # Advancing the device iterator can allocate the next full-sample
            # group. Drop the current view before requesting another one.
            del raw
        if not means:
            raise ValueError("MinSR requires trainable parameters.")
        if lower_only or mirror:
            mirror_gram_(T, tile, lower_only)
        if group is not None:
            distributed.all_reduce(T, group=group)
        self._Omean = torch.cat(means[::-1])
        return T

    def _adjoint_blocks(self, samples, v, limit=None):
        if limit == 0:
            return []
        blocks = []
        weight = samples.reweight_factor
        if limit is None or type(self) is not MinSR:
            jacobians = islice(self.jacobian_blocks(samples.spins), limit)
        else:
            first = sum(len(blocks) for _, blocks, _ in self._layers) - limit
            jacobians = self._native_jacobian_blocks(samples.spins, first)
        for _, jac in jacobians:
            block = self._normalized_block(jac, weight)
            blocks.append(block.mH @ v)
        return blocks[::-1]

    def Ohvp(self, samples, v):
        return torch.cat(self._adjoint_blocks(samples, v))

    def _solve(self, matrix, rhs):
        if matrix.dtype != self._gram_dtype:
            raise ValueError(f"MinSR Gram must be constructed in {self._gram_dtype}, got {matrix.dtype}.")
        try:
            return super()._solve(matrix, rhs.to(matrix.dtype))
        except torch.cuda.OutOfMemoryError:
            self._solve_oom = True
            raise

    def solve(self, samples, Tmat, Ebar):
        rhs = _stack_components(Ebar) if self.vs_type == 2 else Ebar
        return self.Ohvp(samples, self._solve(Tmat, rhs))

    def _gather_samples(self, samples):
        group = self.process_group
        if group is None:
            return samples
        world = distributed.get_world_size(group)

        def gather(x):
            outputs = [torch.empty_like(x) for _ in range(world)]
            distributed.all_gather(outputs, x.contiguous(), group=group)
            return torch.cat(outputs)

        weights = gather(samples._unnormalized_weight)
        return Samples(gather(samples.spins), gather(samples.wave_function), weights / weights.mean())

    def _cache_budget(self, samples, element_size, memory=None):
        device = samples.spins.device
        try:
            available, total = _cuda_memory(device) if memory is None else memory
        except RuntimeError:
            return _DERIVATIVE_CACHE_BYTES
        # Account for the Gram, eigensolver copies/workspace, and allocator headroom.
        solve_reserve = 3 * samples.nsamples**2 * element_size + max(512 * 2**20, total // 10)
        return max(0, int(available) - solve_reserve)

    def _cache_plan(self, samples, element_size, *, memory=None):
        if (type(self) is not MinSR or self.process_group is not None or self.state.device.type != "cuda"
                or self.vs_type != 0 or self._complex_params):
            return None, None
        params = tuple(self.state.parameters())
        elements = samples.nsamples * sum(p.numel() for p in params)
        budget = (self._cache_budget(samples, element_size) if memory is None
                  else self._cache_budget(samples, element_size, memory))
        fp32 = self._derivative_dtype == torch.float64 and all(p.dtype == torch.float32 for p in params)
        if fp32 and elements * 4 > max(budget, _DERIVATIVE_CACHE_BYTES):
            return "host", None
        if self._cache_limit is not None:
            budget = min(budget, self._cache_limit)
        if elements * element_size <= min(budget, _DERIVATIVE_CACHE_BYTES):
            return "normalized", None
        if not fp32:
            return None, None
        if elements * 4 <= budget:
            return "native", None

        # Prefer the input-side prefix: the second pass can then stop before
        # those layers, avoiding their input as well as weight gradients.
        retained = 0
        for _, blocks, _ in self._layers:
            for block in blocks:
                budget -= samples.nsamples * 4 * sum(p.numel() for p in block.parameters() if p.requires_grad)
                if budget < 0:
                    return ("native", retained) if retained else (None, None)
                retained += 1
        return "native", None

    @torch.no_grad()
    def plan_jacobian_cache(self, samples):
        """Choose the cache after the training sampler and energy workspaces are live."""
        if (type(self) is not MinSR or self.process_group is not None or self.state.device.type != "cuda"
                or self.vs_type != 0 or self._derivative_dtype != torch.float64
                or any(p.dtype != torch.float32 for p in self.state.parameters())):
            return
        count = samples.nsamples
        try:
            available, total = _cuda_memory(self.state.device)
        except RuntimeError:
            return
        cache, retain_before = self._cache_plan(samples, self._derivative_dtype.itemsize, memory=(available, total))
        device_plan = None
        budget = max(0, available - max(512 * 2**20, total // 10))
        if cache in ("native", "host") and self._supports_device_jacobian():
            _, groups, _ = self._layers[0]
            widths = tuple(sum(p.numel() for p in group.parameters() if p.requires_grad) for group in groups)
            width = max(widths)
            gram = count**2 * self._gram_dtype.itemsize
            tile = count * width * self._derivative_dtype.itemsize
            channels = groups[0][0].conv2.weight.shape[0]
            # np.prod(lattice_shape) can be a 32-bit scalar on Windows.
            row = self.state.nsymm * int(self.state.nsites) * channels * 4
            batch = self._derivative_batch(samples.spins, host_cache=cache == "host")
            vjp = batch * ((len(groups) + 3) * row + 2 * width * 4)
            raw_cache = count * sum(widths) * 4
            native = raw_cache + max(6 * gram, gram + max(3 * tile, vjp))
            if cache == "host" or retain_before is not None or native > budget:
                host_columns = max(1, _HOST_JACOBIAN_BLOCK_BYTES // (count * self._derivative_dtype.itemsize))
                columns = host_columns if cache == "host" else width
                # In the projected case, retaining every intermediate for
                # 16 orbit members can trigger physical VRAM paging under WSL.
                save_features = self.state.nsymm == 1 or raw_cache <= budget
                while batch:
                    device_plan = plan_device_jacobian(samples=count, batch=batch, widths=widths, columns=columns,
                                                       host_columns=host_columns, feature_bytes=row, budget=budget,
                                                       save_features=save_features)
                    if device_plan is not None:
                        break
                    batch //= 2
                if device_plan is None:
                    cache, retain_before = "host", None
                else:
                    cache, retain_before = "device-blocked", int(not device_plan.sliced)
        if cache == "host" and not self.host_jacobian_cache:
            raise torch.cuda.OutOfMemoryError("No GPU Jacobian plan fits and host Jacobian caching is disabled.")
        self._planned_cache = _JacobianCachePlan(count, cache, retain_before, device_plan)
        detail = "" if device_plan is None else (f" | {device_plan.raw_columns} columns/VJP pass"
                                                  f" | {device_plan.batch} samples/batch"
                                                  f" | stream={device_plan.stream}"
                                                  f" | {min(device_plan.raw_columns, device_plan.columns)} columns/Gram tile")
        self._logger.info(f"CUDA MinSR Jacobian cache plan: {cache or 'off'} | "
                          f"{available / 2**30:.2f} GiB available, {budget / 2**30:.2f} GiB budget{detail}")

    def _supports_device_jacobian(self):
        state = self.state
        if (self._ozaki_gram is None or len(self._layers) != 1
                or not (state._default_input and state._default_output) or not state.max_parallel
                or state.nsymm not in (1, 16) or torch.is_autocast_enabled("cuda")
                or torch.are_deterministic_algorithms_enabled() or periodic_cuda_issue(state.device) is not None):
            return False
        with torch.cuda.device(state.device):
            if torch.cuda.is_current_stream_capturing():
                return False
        net = state.ansatz[0]
        if type(net) is not Sequential or getattr(net, "config", {}).get("ressum_symmetry", "external") != "external":
            return False
        hooks = torch.nn.modules.module
        if (hooks._global_forward_hooks or hooks._global_forward_pre_hooks
                or any(module._forward_hooks or module._forward_pre_hooks for module in net.modules())):
            return False
        _, groups, _ = self._layers[0]
        return len(groups) > 1 and all(
            type(group) is Sequential and all(
                type(layer) is ResBlock and not layer.bond_input and layer.conv1.weight.ndim == 4
                for layer in group
            ) for group in groups
        )

    @torch.no_grad()
    def get_step(self, samples):
        samples = self._gather_samples(samples)
        return self._step_with_retry(samples, self.get_Ebar(samples))

    def _retry_gpu_cache(self, plan, current):
        device = plan.device_plan
        if device is None:
            # Recompute the adjoint rather than keeping derivatives across the solve.
            if plan.cache is not None:
                return _JacobianCachePlan(plan.samples, None)
            if current > 1:
                self._jacobian_batch_limit = current // 2
                return plan
        else:
            # An unsliced first group pins the entire raw workspace during
            # the solve. Recompute it without changing the Gram tiling.
            if self._solve_oom and plan.retain_before:
                return replace(plan, retain_before=0)
            # Reuse the existing sliced Gram tile boundaries.
            columns = min(device.columns, max(1, _HOST_JACOBIAN_BLOCK_BYTES // (8 * plan.samples)))
            if device.raw_columns > columns:
                width = 2 * columns if device.raw_columns > 2 * columns else columns
                device = replace(device, raw_columns=width, columns=columns, saved_inputs=(0,))
            elif not device.stream:
                width = min(columns, max(device.widths))
                device = replace(device, raw_columns=width, columns=width, saved_inputs=(), stream=True)
            elif device.batch > 1:
                device = replace(device, batch=device.batch // 2)
            else:
                return None
            return replace(plan, retain_before=0, device_plan=device)
        return None

    @torch.no_grad()
    def _step_with_retry(self, samples, Ebar):
        if self.state.device.type != "cuda" or self.process_group is not None:
            return self._step_from_energy(samples, Ebar)

        initial_batch_limit = self._jacobian_batch_limit
        initial_cache_limit = self._cache_limit
        initial_plan = self._planned_cache
        try:
            if not self.host_jacobian_cache and (initial_plan is None or initial_plan.samples != samples.nsamples):
                self.plan_jacobian_cache(samples)
            while True:
                self._solve_oom = False
                try:
                    return self._step_from_energy(samples, Ebar)
                except torch.cuda.OutOfMemoryError as error:
                    current = self._last_jacobian_batch or min(
                        self._jacobian_batch_limit or samples.nsamples,
                        self.jacobian_batch or samples.nsamples, samples.nsamples,
                    )
                    expanded_cache = self._cache_limit is None and self._last_cache_plan[0] == "native"
                    planned_gpu = (self._planned_cache is not None and self._planned_cache.samples == samples.nsamples
                                   and self._planned_cache.cache != "host")
                    if current <= 1 and not (planned_gpu or expanded_cache):
                        raise
                    message = str(error)
                    if planned_gpu:
                        retry = self._retry_gpu_cache(self._planned_cache, current)
                        if retry is None and not self.host_jacobian_cache:
                            raise
                # Release references held by the failed attempt before
                # returning unused CUDA allocator blocks to the driver.
                torch.cuda.empty_cache()
                if planned_gpu:
                    if retry is None:
                        self._planned_cache = _JacobianCachePlan(samples.nsamples, "host")
                        self._logger.warning("MinSR CUDA out of memory. Retrying with a host Jacobian cache.")
                    else:
                        self._planned_cache = retry
                        stage = "solve" if self._solve_oom else "derivatives or Gram"
                        self._logger.warning(f"MinSR CUDA out of memory ({stage}). Retrying on GPU: {retry}, "
                                             f"batch limit={self._jacobian_batch_limit}.")
                    continue
                if expanded_cache:
                    self._cache_limit = _DERIVATIVE_CACHE_BYTES
                    self._logger.warning("MinSR CUDA out of memory. Retrying with a smaller derivative cache.")
                    continue
                self._jacobian_batch_limit = _retry_batch(current, message, Ebar.device)
                self._logger.warning(
                    f"MinSR CUDA out of memory. Retrying with Jacobian batch={self._jacobian_batch_limit} (was {current})"
                )
        except BaseException:
            self._jacobian_batch_limit = initial_batch_limit
            self._cache_limit = initial_cache_limit
            self._planned_cache = initial_plan
            raise

    def _step_from_energy(self, samples, Ebar):
        self._last_jacobian_batch = None
        self._vjp_backends.clear()
        self._gram_backends.clear()
        planned = self._planned_cache
        device_plan = None
        if planned is not None and planned.samples == samples.nsamples:
            cache, retain_before, device_plan = planned.cache, planned.retain_before, planned.device_plan
        else:
            cache, retain_before = self._cache_plan(samples, self._derivative_dtype.itemsize)
        if cache == "host" and not self.host_jacobian_cache:
            raise torch.cuda.OutOfMemoryError("Host Jacobian caching is disabled.")
        self._last_cache_plan = cache, retain_before
        if device_plan is not None:
            self._last_jacobian_batch = device_plan.batch
            blocks = []
            T = self.get_Tmat(samples, _blocks=blocks, _native_cache=True, _retain_before=retain_before,
                              _device_plan=device_plan)
            v = self._solve(T, Ebar)
            del T
            step = device_jacobian_adjoint(self, samples, v, blocks, device_plan)
        elif cache is None:
            T = self.get_Tmat(samples)
            step = self.solve(samples, T, Ebar)
        else:
            blocks = []
            native = cache in ("native", "host")
            T = self.get_Tmat(samples, _blocks=blocks, _native_cache=native, _retain_before=retain_before,
                              _host_cache=cache == "host")
            v = self._solve(T, Ebar)
            del T
            step_blocks = []
            while blocks:
                block = blocks.pop()
                if native:
                    # Promote the cached FP32 derivatives before centering.
                    block = self._normalized_block(block, samples.reweight_factor)
                step_blocks.append(block.mH @ v)
                del block
            if retain_before is not None:
                total_blocks = sum(len(blocks) for _, blocks, _ in self._layers)
                step_blocks.extend(self._adjoint_blocks(samples, v, total_blocks - retain_before))
            step = torch.cat(step_blocks)
        return self.build_step(step, self._Omean, self.energy)

    def log_backends(self, logger):
        vjp = ", ".join(sorted(self._vjp_backends))
        gram = ", ".join(sorted(self._gram_backends))
        cache, retained = self._last_cache_plan
        cache_status = cache or "off"
        if retained is not None:
            cache_status += f" ({retained} blocks)"
        batch = self._last_jacobian_batch
        detail = f" | {batch} samples/batch" if batch is not None else ""
        logger.info(f"CUDA MinSR derivatives: {vjp} | cache={cache_status}{detail}")
        logger.info(f"CUDA MinSR Gram: {gram}")
        if len(self._gram_backends) > 1:
            gram_blocks = ", ".join(f"block {index} ({width} columns) via {backend}"
                                    for index, width, backend in self._gram_block_backends)
            logger.info(f"CUDA MinSR Gram blocks ({self._gram_dtype}): {gram_blocks}")
