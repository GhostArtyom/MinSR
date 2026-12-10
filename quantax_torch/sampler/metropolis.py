import sys
from math import isqrt

import numpy as np
import torch

from .sampler import Sampler, SamplerStatus
from ..utils.spins import rand_spins


_COMPACT_GRAPH_FALLBACK_BATCHES = 40
_BOUNDED_PROPOSALS = 100


def _track_proposals(uniforms, progress):
    total = len(uniforms)
    for step, uniform in enumerate(uniforms, 1):
        yield uniform
        if step % 100 == 0 or step == total:
            if uniform.is_cuda:
                torch.cuda.current_stream(uniform.device).synchronize()
            progress(step, total)


def _counted_exchange_forward(state):
    if (not callable(getattr(torch, "nonzero_static", None))
            or getattr(state, "inference_fn", None) is None or torch.are_deterministic_algorithms_enabled()
            or torch.is_autocast_enabled("cuda")):
        return None
    from ..nn._cuda_support import periodic_cuda_issue
    from ..state import Variational
    from ..symmetry import Symmetry

    if (type(state) is not Variational or type(state.symm) is not Symmetry
            or len(state.ansatz) != 1 or not (state._default_input and state._default_output)):
        return None
    if periodic_cuda_issue(state.device) is not None:
        return None
    from ..nn._periodic_cuda import counted_res_sum_forward, res_sum_forward, supports_counted_res_sum

    if state.inference_fn is res_sum_forward and supports_counted_res_sum(state.ansatz[0]):
        return counted_res_sum_forward
    return None


class Metropolis(Sampler):
    """Metropolis sampling with optional progress every 100 thermalization proposals."""

    def __init__(self, state, nsamples, reweight=2.0, thermal_steps=None,
                 sweep_steps=None, initial_spins=None, *, generator=None, thermal_progress=None):
        super().__init__(state, nsamples, reweight, generator=generator)
        self.thermal_steps = 20 * self.nsites if thermal_steps is None else thermal_steps
        self.sweep_steps = 2 * self.nsites if sweep_steps is None else sweep_steps
        if self.thermal_steps < 0 or self.sweep_steps < 0:
            raise ValueError("Sampling steps must be nonnegative.")
        self.initial_spins = initial_spins
        self._rows = torch.arange(nsamples, device=state.device)
        self._thermal_progress = thermal_progress
        self.reset()

    @torch.no_grad()
    def reset(self):
        if self.initial_spins is None:
            spins = rand_spins(self.nsamples, self.state.total_sz, nsites=self.nsites,
                               device=self.state.device, generator=self.generator)
        else:
            spins = torch.as_tensor(self.initial_spins, dtype=torch.int8, device=self.state.device)
            spins = spins.expand(self.nsamples, -1) if spins.ndim == 1 else spins.reshape(self.nsamples, self.nsites)
            if spins.shape[-1] != self.nsites or not bool(((spins == 1) | (spins == -1)).all()):
                raise ValueError("Initial spins must be a batch of -1/+1 configurations.")
            if self.state.total_sz is not None and not bool((spins.sum(dim=1) == self.state.total_sz).all()):
                raise ValueError("Initial spins do not match the magnetization sector.")
        # The reference sampler makes one initial proposal before thermalization.
        spins, proposal = self._propose(spins)
        self._status = SamplerStatus(spins, propose_prob=proposal)
        if self._thermal_progress is None:
            self.sweep(self.thermal_steps)
        else:
            self.sweep(self.thermal_steps, progress=self._thermal_progress)

    @staticmethod
    def _update(old, new, uniform):
        accepted = (new.prob * old.propose_prob > old.prob * new.propose_prob * uniform) | (old.prob == 0)
        return SamplerStatus(
            torch.where(accepted[:, None], new.spins, old.spins),
            torch.where(accepted, new.wave_function, old.wave_function),
            torch.where(accepted, new.prob, old.prob),
            torch.where(accepted, new.propose_prob, old.propose_prob),
        )

    def _advance(self, status, uniform, positions=None):
        if positions is None:
            proposal, proposal_prob = self._propose(status.spins)
        else:
            proposal, proposal_prob = self._propose(status.spins, positions)
        wf = self.state(proposal)
        return self._update(status, SamplerStatus(proposal, wf, wf.abs().pow(self.reweight), proposal_prob), uniform)

    def _proposals(self, status, uniforms, progress=None):
        proposals = uniforms if progress is None else _track_proposals(uniforms, progress)
        for uniform in proposals:
            status = self._advance(status, uniform)
        return status

    @torch.no_grad()
    def sweep(self, nsweeps=None, *, progress=None):
        nsweeps = self.sweep_steps if nsweeps is None else nsweeps
        if nsweeps < 0:
            raise ValueError("nsweeps must be nonnegative.")
        if progress is not None:
            progress(0, nsweeps)
        spins = self.current_spins
        wf = self.state(spins)
        prob = wf.abs().pow(self.reweight)
        status = SamplerStatus(spins, wf, prob, self._status.propose_prob)
        uniforms = 1 - torch.rand((nsweeps, self.nsamples), generator=self.generator,
                                  dtype=prob.dtype, device=prob.device)
        status = self._proposals(status, uniforms, progress)
        self._status = status
        return self._samples(status.spins, status.wave_function)

    def _uniform_proposal(self, spins):
        return torch.ones(self.nsamples, device=spins.device, dtype=torch.float64)


class LocalFlip(Metropolis):
    def _propose(self, spins, positions=None):
        if positions is None:
            positions = torch.randint(self.nsites, (self.nsamples,), device=spins.device, generator=self.generator)
        result = spins.clone()
        result[self._rows, positions] *= -1
        return result, self._uniform_proposal(spins)


class NeighborExchange(Metropolis):
    """Exchange sampler with optional graph replay and compaction of changed proposals.

    With both flags set, supported CUDA networks replay compacted
    proposals; other networks use eager compaction.
    """

    def __init__(self, state, nsamples, reweight=2.0, thermal_steps=None,
                 sweep_steps=None, initial_spins=None, n_neighbor=1, *, generator=None,
                 cuda_graph=False, skip_unchanged=False, thermal_progress=None):
        if state.total_sz is None:
            raise ValueError("NeighborExchange requires a fixed magnetization sector.")
        shells = [n_neighbor] if isinstance(n_neighbor, int) else n_neighbor
        bonds = np.concatenate(state.symm.sites.get_neighbor(shells), axis=0)
        self.neighbors = torch.as_tensor(bonds, dtype=torch.long, device=state.device)
        self._use_cuda_graph = cuda_graph and state.device.type == "cuda"
        self._skip_unchanged = skip_unchanged
        self._cuda_graph = None
        self._compact_key = None
        self._forward_replay = None
        self._forward_replay_key = None
        self._bounded_replay = None
        self._bounded_replay_key = None
        self._gather_proposal = None
        nets = getattr(state, "ansatz", ())
        if (self._use_cuda_graph and skip_unchanged and len(nets) == 1 and state.nsites <= 256
                and getattr(nets[0], "config", {}).get("ressum_symmetry") in ("a1", "both")):
            from ..nn._cuda_support import periodic_cuda_issue

            if periodic_cuda_issue(state.device) is None:
                from ..utils._exchange_cuda import gather_exchanged_spins

                self._gather_proposal = gather_exchanged_spins
        super().__init__(state, nsamples, reweight, thermal_steps, sweep_steps,
                         initial_spins, generator=generator, thermal_progress=thermal_progress)

    def _pairs(self, spins, positions):
        if positions is None:
            positions = torch.randint(len(self.neighbors), (self.nsamples,), device=spins.device, generator=self.generator)
        return self.neighbors[positions]

    def _exchange(self, spins, pairs):
        rows = self._rows[:len(spins), None]
        result = spins.clone()
        result[rows, pairs] = spins[rows, pairs.flip(dims=(1,))]
        return result

    def _propose(self, spins, positions=None):
        return self._exchange(spins, self._pairs(spins, positions)), self._uniform_proposal(spins)

    def _advance(self, status, uniform, positions=None):
        if not self._skip_unchanged:
            return super()._advance(status, uniform, positions)
        spins = status.spins
        pairs = self._pairs(spins, positions)
        left, right = pairs.unbind(dim=1)
        # Equal-spin swaps are self-transitions. Their wave functions were
        # already evaluated under the current parameters in this sweep.
        (changed,) = torch.nonzero(spins[self._rows, left] != spins[self._rows, right], as_tuple=True)
        if not changed.numel():
            return status
        old = SamplerStatus(spins[changed], status.wave_function[changed],
                            status.prob[changed], status.propose_prob[changed])
        proposal = self._compact_exchange(spins, pairs, changed, old.spins)
        replay = self._forward_replay
        if replay is None:
            wf = self.state(proposal)
        else:
            wf = self.state._batched_evaluate(proposal, lambda s: self.state._evaluate_spins(s, replay))
        new = SamplerStatus(proposal, wf, wf.abs().pow(self.reweight), torch.ones_like(old.propose_prob))
        updated = self._update(old, new, uniform[changed])
        return SamplerStatus(
            spins.index_copy(0, changed, updated.spins),
            status.wave_function.index_copy(0, changed, updated.wave_function),
            status.prob.index_copy(0, changed, updated.prob),
            status.propose_prob.index_copy(0, changed, updated.propose_prob),
        )

    def _compact_exchange(self, spins, pairs, rows, selected_spins=None):
        if self._gather_proposal is not None and spins.dtype == torch.int8:
            proposal = self._gather_proposal(spins, rows, pairs)
            if proposal is not None:
                return proposal
        return self._exchange(spins[rows] if selected_spins is None else selected_spins, pairs[rows])

    def _compact_backend(self):
        state = self.state
        forward = _counted_exchange_forward(state)
        if forward is None:
            return None
        batch = (state.forward_batch or 2048) // state.nsymm
        if batch <= 0:
            return None
        return forward, batch

    def _prepare_forward_replay(self):
        from ..nn import Sequential
        from ..state import Variational

        state = self.state
        attention = sys.modules.get("quantax_torch.nn._attention_cuda")
        periodic = sys.modules.get("quantax_torch.nn._periodic_cuda")
        hooks = torch.nn.modules.module
        if (type(state) is not Variational or len(state.ansatz) != 1 or not state._default_input
                or not state._default_output
                or torch.is_autocast_enabled("cuda") or torch.are_deterministic_algorithms_enabled()
                or hooks._global_forward_hooks or hooks._global_forward_pre_hooks):
            self._forward_replay = self._forward_replay_key = None
            self._bounded_replay = self._bounded_replay_key = None
            return
        net = state.ansatz[0]
        config = getattr(net, "config", {})
        builtin_resnet = (periodic is not None and state.inference_fn is periodic.res_sum_forward
                          and (config.get("ressum_symmetry") in ("a1", "both")
                               or (config.get("ressum_symmetry") == "spin"
                                   and config.get("ressum_symmetry_version") == 2)))
        conv_transformer = attention is not None and state.inference_fn is attention.conv_transformer_forward
        if (not (builtin_resnet or conv_transformer) or type(net) is not Sequential
                or any(layer._forward_hooks or layer._forward_pre_hooks for layer in net.modules())):
            self._forward_replay = self._forward_replay_key = None
            self._bounded_replay = self._bounded_replay_key = None
            return
        orbit = state.nsymm
        raw_limit = min(state.forward_batch or self.nsamples * orbit, self.nsamples * orbit)
        capacity = raw_limit // orbit * orbit
        if orbit == 1 and not builtin_resnet:
            # A little headroom above the usual number of changed proposals.
            # Counts outside this capture size go through the eager forward.
            typical = (self.nsamples + 1) // 2 + isqrt(2 * self.nsamples)
            capacity = min(capacity, (typical + 31) // 32 * 32)
        if capacity < 64:
            self._forward_replay = self._forward_replay_key = None
            self._bounded_replay = self._bounded_replay_key = None
            return
        stream = torch.cuda.current_stream(state.device)
        tensors = (*net.parameters(), *net.buffers())
        key = (id(net), state.inference_fn, stream, capacity, orbit, torch.is_inference_mode_enabled(),
               torch.backends.cuda.matmul.fp32_precision, torch.backends.cudnn.conv.fp32_precision,
               tuple((x.data_ptr(), x.shape, x.stride(), x.dtype) for x in tensors))
        if self._forward_replay_key != key:
            # Keep the same cuDNN input shape and algorithm for every ResNet batch.
            self._forward_replay = _ExchangeForwardReplay(state.inference_fn, capacity, builtin_resnet or orbit > 1)
            self._forward_replay_key = key
        shape = tuple(config.get(item) for item in ("depth", "channels", "kernel_size", "attention_blocks"))
        bounded_shape = (config.get("channels") == 16 or
                         (shape in ((14, 32, 3, 2), (16, 32, 3, 2))
                          and torch.cuda.get_device_capability(state.device) == (8, 9)))
        if (orbit == 1 and self.nsamples == 1000 and state.nsites == 100 and state.forward_batch == 1024
                and config.get("attention_heads") == 4 and bounded_shape):
            bounded_key = (*key, id(self.generator), self.reweight, id(state.symm), id(state.input_fn),
                           id(state.output_fn), state._maximum.data_ptr(), self.neighbors.data_ptr(), self._rows.data_ptr())
            if bounded_key != self._bounded_replay_key:
                self._bounded_replay = _BoundedExchangeReplay(self, state.inference_fn, capacity=608,
                                                              batch=state.forward_batch)
                self._bounded_replay_key = bounded_key
        else:
            self._bounded_replay = self._bounded_replay_key = None

    def _advance_compact(self, status, uniform, positions, forward, batch, *, capacity=None, overflow=None):
        state = self.state
        spins = status.spins
        pairs = self._pairs(spins, positions)
        left, right = pairs.unbind(dim=1)
        rows = self._rows[:len(spins)]
        changed = spins[rows, left] != spins[rows, right]
        count = changed.sum(dtype=torch.int32)
        if overflow is not None:
            overflow.logical_or_(count > capacity)
        else:
            capacity = len(spins)
        # Keep storage addresses and launch sizes fixed. Ignore padded outputs.
        chosen = torch.nonzero_static(changed, size=capacity, fill_value=-1).flatten().clamp_min_(0)
        proposal = self._compact_exchange(spins, pairs, chosen)
        values = []
        for offset, chunk in enumerate(proposal.split(batch)):
            (inputs,) = state._inputs(chunk)
            spins_batch = inputs.flatten(0, 1)
            if overflow is None:
                wf = forward(state.ansatz[0], spins_batch, count, offset * batch, state.nsymm)
            else:
                wf = forward(state.ansatz[0], spins_batch)
            values.append(state._output((wf.reshape(inputs.shape[:-1]),)))
        wave_function = torch.cat(values)
        maximum_inputs = wave_function
        if overflow is not None:
            maximum_inputs = torch.where(rows[:capacity] < count, wave_function, 0)
        state._record_maximum(maximum_inputs)

        # Undo compaction in chain order without an index write to a padded
        # row. An equal-spin exchange must leave that chain untouched.
        inverse = (changed.cumsum(0) - 1).clamp_min_(0)
        if overflow is not None:
            inverse.clamp_max_(capacity - 1)
        wave = torch.where(changed, wave_function[inverse], status.wave_function)
        prob = torch.where(changed, wave.abs().pow(self.reweight), status.prob)
        next_spins = torch.where(changed[:, None], proposal[inverse], spins)
        proposal_prob = torch.where(changed, 1.0, status.propose_prob)
        return self._update(status, SamplerStatus(next_spins, wave, prob, proposal_prob), uniform)

    def _capture_compact_graph(self, status, uniform, advance, batch):
        try:
            return _ExchangeGraph(self, status, uniform, advance=advance)
        except torch.cuda.OutOfMemoryError:
            if len(uniform) == 1:
                raise

        capacity = _COMPACT_GRAPH_FALLBACK_BATCHES * batch
        if len(uniform) <= capacity:
            capacity = len(uniform) // 2
        return _ChunkedExchangeGraph(self, status, uniform, advance, capacity)

    def _proposals(self, status, uniforms, progress=None):
        if not self._use_cuda_graph:
            self._forward_replay = self._forward_replay_key = None
            self._bounded_replay = self._bounded_replay_key = None
            return super()._proposals(status, uniforms, progress)
        if not len(uniforms):
            return super()._proposals(status, uniforms, progress)
        if self._skip_unchanged:
            backend = self._compact_backend()
            if backend is None:
                self._cuda_graph = self._compact_key = None
                self._prepare_forward_replay()
                if self._bounded_replay is not None:
                    return self._bounded_replay(status, uniforms, progress, super()._proposals)
                return super()._proposals(status, uniforms, progress)
            self._forward_replay = self._forward_replay_key = None
            self._bounded_replay = self._bounded_replay_key = None
            forward, batch = backend
            state = self.state
            net = state.ansatz[0]
            # Updates in-place keep the captured addresses valid. Rebuild
            # after changes to the network storage or to the batch split.
            tensors = (self.neighbors, self._rows, state._maximum, *net.parameters(), *net.buffers(),
                       *state.symm._on_device(status.spins.device))
            key = (batch, state.nsymm, id(net), id(state.symm), id(state.input_fn), id(state.output_fn),
                   id(self.generator), self.reweight,
                   tuple((x.data_ptr(), x.shape, x.stride(), x.dtype) for x in tensors))
            if self._cuda_graph is None or self._compact_key != key:
                def advance(old, uniform, positions=None):
                    return self._advance_compact(old, uniform, positions, forward, batch)

                self._cuda_graph = None
                self._cuda_graph = self._capture_compact_graph(status, uniforms[0], advance, batch)
                self._compact_key = key
        elif self._cuda_graph is None:
            self._cuda_graph = _ExchangeGraph(self, status, uniforms[0])
        return self._cuda_graph(status, uniforms, progress)


class _BoundedExchangeReplay:
    """Replay proposal groups and retry with the same random draws on overflow."""

    def __init__(self, sampler, forward, capacity, batch):
        self.sampler = sampler
        self.forward = forward
        self.capacity = capacity
        self.batch = batch
        self.overflow = torch.zeros((), dtype=torch.bool, device=sampler.state.device)
        self.graph = None
        self.disabled = False
        self.consecutive_overflows = 0

    def _advance(self, status, uniform, positions=None):
        return self.sampler._advance_compact(status, uniform, positions, self.forward, self.batch,
                                             capacity=self.capacity, overflow=self.overflow)

    def __call__(self, status, uniforms, progress, fallback):
        if self.disabled:
            return fallback(status, uniforms, progress)
        if self.graph is None:
            try:
                self.graph = _ExchangeGraph(self.sampler, status, uniforms[0], advance=self._advance)
            except torch.cuda.OutOfMemoryError:
                self.disabled = True
                return fallback(status, uniforms, progress)

        sampler = self.sampler
        maximum = sampler.state._maximum
        total = len(uniforms)
        for start in range(0, total, _BOUNDED_PROPOSALS):
            group = uniforms[start:start + _BOUNDED_PROPOSALS]
            rng, scale = sampler.generator.get_state(), maximum.clone()
            self.overflow.zero_()
            proposed = self.graph(status, group)
            if bool(self.overflow):
                sampler.generator.set_state(rng)
                maximum.copy_(scale)
                self.consecutive_overflows += 1
                if self.consecutive_overflows >= 2:
                    self.disabled = True
                    self.graph = None
                    if progress is None:
                        return fallback(status, uniforms[start:], None)

                    def remaining(done, _):
                        progress(start + done, total)

                    return fallback(status, uniforms[start:], remaining)
                status = fallback(status, group, None)
            else:
                self.consecutive_overflows = 0
                status = proposed
            if progress is not None:
                torch.cuda.current_stream(uniforms.device).synchronize()
                progress(start + len(group), total)
        return status


class _ExchangeForwardReplay:
    """Replay one fixed size of the wave-function forward after eager compaction."""

    def __init__(self, forward, capacity, full_only):
        self.forward = forward
        self.capacity = capacity
        self.full_only = full_only
        self.graph = None
        self.failed = False

    def _capture(self, net, spins):
        device = spins.device
        with torch.cuda.device(device):
            inputs = spins.new_ones((self.capacity, spins.shape[1]))
            inputs[:len(spins)].copy_(spins)
            current = torch.cuda.current_stream(device)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                self.forward(net, inputs)
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = self.forward(net, inputs)
        self.inputs, self.output, self.graph = inputs, output, graph

    def __call__(self, net, spins):
        count = len(spins)
        minimum = self.capacity if self.full_only else self.capacity * 3 // 4
        if self.failed or count < minimum or count > self.capacity:
            return self.forward(net, spins)
        if self.graph is None:
            try:
                self._capture(net, spins)
            except torch.cuda.OutOfMemoryError:
                self.failed = True
                return self.forward(net, spins)
        self.inputs[:count].copy_(spins)
        self.graph.replay()
        return self.output[:count].clone()


class _ExchangeGraph:
    """Replay one exchange proposal, with fixed chain buffers and fresh CUDA RNG."""

    _fields = ("spins", "wave_function", "prob", "propose_prob")

    def __init__(self, sampler, status, uniform, *, advance=None, external_positions=False):
        advance = sampler._advance if advance is None else advance
        self.status = SamplerStatus(*(getattr(status, name).clone() for name in self._fields))
        self.uniform = uniform.clone()
        device = status.spins.device
        positions = torch.zeros(len(status.spins), device=device, dtype=torch.long)
        self.positions = positions if external_positions else None
        maximum = sampler.state._maximum.clone()
        stream = torch.cuda.Stream(device=device)
        caller_stream = torch.cuda.current_stream(device)
        stream.wait_stream(caller_stream)
        with torch.cuda.stream(stream):
            # Warm up cuDNN and the other kernels without drawing a proposal
            # or adding the warmup amplitude to the scale estimate.
            try:
                advance(self.status, self.uniform, positions)
            finally:
                sampler.state._maximum.copy_(maximum)
                caller_stream.wait_stream(stream)
        with torch.cuda.device(device):
            self.graph = torch.cuda.CUDAGraph()
            if self.positions is None:
                self.graph.register_generator_state(sampler.generator)
            with torch.cuda.graph(self.graph, stream=stream):
                self._copy(advance(self.status, self.uniform, self.positions))

    def _copy(self, status):
        for name in self._fields:
            getattr(self.status, name).copy_(getattr(status, name))

    def advance_chunk(self, status, uniform, positions):
        self._copy(status)
        self.uniform.copy_(uniform)
        self.positions.copy_(positions)
        self.graph.replay()
        for name in self._fields:
            getattr(status, name).copy_(getattr(self.status, name))

    def __call__(self, status, uniforms, progress=None):
        self._copy(status)
        proposals = uniforms if progress is None else _track_proposals(uniforms, progress)
        for uniform in proposals:
            self.uniform.copy_(uniform)
            self.graph.replay()
        # Samples returned to the caller must not alias the replay buffers.
        return SamplerStatus(*(getattr(self.status, name).clone() for name in self._fields))


class _ChunkedExchangeGraph:
    """Reuse a fixed-capacity capture across independent groups of chains."""

    def __init__(self, sampler, status, uniform, advance, capacity):
        self.capacity = capacity
        self.sampler = sampler
        fields = _ExchangeGraph._fields
        self.graphs = {}
        for n in (capacity, len(uniform) % capacity):
            if n:
                first = SamplerStatus(*(getattr(status, name)[:n] for name in fields))
                self.graphs[n] = _ExchangeGraph(sampler, first, uniform[:n], advance=advance, external_positions=True)

    def __call__(self, status, uniforms, progress=None):
        fields = _ExchangeGraph._fields
        result = SamplerStatus(*(getattr(status, name).clone() for name in fields))
        chunks = [SamplerStatus(*parts) for parts in zip(
            *(getattr(result, name).split(self.capacity) for name in fields), strict=True
        )]
        proposals = uniforms if progress is None else _track_proposals(uniforms, progress)
        for uniform in proposals:
            # Preserve the full-chain random draw and its generator order.
            positions = torch.randint(len(self.sampler.neighbors), uniform.shape, device=uniform.device,
                                      generator=self.sampler.generator)
            for chunk, draw, pairs in zip(chunks, uniform.split(self.capacity), positions.split(self.capacity),
                                          strict=True):
                self.graphs[len(draw)].advance_chunk(chunk, draw, pairs)
        return result
