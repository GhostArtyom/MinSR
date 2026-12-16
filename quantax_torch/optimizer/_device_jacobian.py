"""Assemble one all-sample Jacobian block at a time on CUDA."""

from dataclasses import dataclass

import torch

from ..nn import Sequential


@dataclass(frozen=True)
class DeviceJacobianPlan:
    batch: int
    widths: tuple[int, ...]
    columns: int
    raw_columns: int
    saved_inputs: tuple[int, ...]
    stream: bool = False

    @property
    def sliced(self):
        return self.stream or self.raw_columns < max(self.widths)


def plan_device_jacobian(*, samples, batch, widths, columns, host_columns, feature_bytes, budget, save_features):
    feature_bytes = int(feature_bytes)
    widest = max(widths)
    gram = samples**2 * 8
    tile = samples * min(widest, columns) * 8
    raw = samples * widest * 4
    feature_block = samples * feature_bytes
    # Allow for a batch's forward and reverse temporaries as well as the
    # all-sample input cotangents and the largest raw block. cuBLAS and
    # cuSOLVER also need memory outside the live Jacobian tensors.
    derivative = batch * max((len(widths) + 3) * feature_bytes, 3 * feature_bytes + 2 * widest * 4)
    # The allocator can retain reverse-pass buffers while the next Gram
    # tile gets its cuBLAS workspace. Budget both instead of comparing peaks.
    build = gram + feature_block + raw + tile + derivative + max(4 * gram, 2 * tile)
    solve = 6 * gram + raw
    if max(build, solve) > budget:
        # Retain the host-cache Gram tile boundaries. Each pass holds the
        # current group's input, upstream cotangents, and up to two tiles.
        tile = samples * min(widest, host_columns) * 8
        fixed = gram + 2 * feature_block + tile + derivative + max(4 * gram, 2 * tile)
        for tiles in (2, 1):
            width = tiles * host_columns
            if width < widest and fixed + samples * width * 4 <= budget:
                return DeviceJacobianPlan(batch, widths, host_columns, width, (0, len(widths) - 1))
        # Keep only the upstream cotangents across sample batches. The FP64
        # Gram scratch doubles as the column buffer and dies before the solve.
        streamed = gram + feature_block + tile + derivative + max(gram, 512 * 2**20)
        if max(streamed, 6 * gram) <= budget:
            width = min(widest, host_columns)
            return DeviceJacobianPlan(batch, widths, width, width, (), stream=True)
        return None

    # The first group's input has a single channel. Save other checkpoints
    # from the end so that the expensive prefixes need less recomputation.
    saved = [0]
    if save_features:
        budget -= build
        for index in reversed(range(1, len(widths))):
            if feature_block > budget:
                break
            saved.append(index)
            budget -= feature_block
    return DeviceJacobianPlan(batch, widths, columns, widest, tuple(saved))


def _restore_input(state, spins, prefix, batch):
    (inputs,) = state._inputs(spins)
    inputs = inputs.reshape(len(spins), state.nsymm, -1)
    features = [prefix(chunk.flatten(0, 1)).unflatten(0, chunk.shape[:2]) for chunk in inputs.split(batch)]
    return torch.cat(features) if len(features) > 1 else features[0]


def device_jacobian_blocks(optimizer, spins, plan, scratch):
    state = optimizer.state
    prefix, groups, _ = optimizer._layers[0]
    forward_batch = max(1, state.max_parallel // state.nsymm)
    batches = []
    for chunk in spins.split(plan.batch):
        inputs, real, _ = optimizer._prepare(chunk)
        batches.append((chunk, {index: inputs[0][index] for index in plan.saved_inputs}, real[0]))
        del inputs, real

    workspace = scratch if plan.stream else spins.new_empty((len(spins) * plan.raw_columns,), dtype=torch.float32)
    if plan.sliced:
        yield from _sliced_blocks(optimizer, batches, groups, prefix, forward_batch, workspace, plan)
        return

    # Different group widths would otherwise request separate large
    # allocator blocks. The only group kept for the solve is yielded last.
    for index in reversed(range(len(groups))):
        restore = Sequential([prefix, *groups[:index]]) if index not in plan.saved_inputs else None
        jacobian = workspace[:len(spins) * plan.widths[index]].view(len(spins), plan.widths[index])
        offset = 0
        for slot, (chunk, inputs, cotangent) in enumerate(batches):
            features = inputs.pop(index) if restore is None else _restore_input(state, chunk, restore, forward_batch)
            raw, upstream, _ = optimizer._block_vjp(groups[index], features, cotangent, None, index > 0)
            jacobian[offset:offset + len(chunk)].copy_(raw)
            offset += len(chunk)
            batches[slot] = (chunk, inputs, upstream)
            del raw, features, cotangent, upstream
        # Match the existing host-cache Gram accumulation order.
        for tile in reversed(jacobian.split(plan.columns, dim=1)):
            yield index, tile
        del jacobian, tile


def _selected_convolutions(group, first, stop):
    selected = set()
    first_column = None
    offset = 0
    for layer in group:
        for conv in (layer.conv1, layer.conv2):
            end = offset + sum(p.numel() for p in conv.parameters() if p.requires_grad)
            if end > offset and offset < stop and end > first:
                selected.add(conv)
                if first_column is None:
                    first_column = offset
            offset = end
    return selected, first - first_column


def _sliced_blocks(optimizer, batches, groups, prefix, forward_batch, workspace, plan):
    count = workspace.numel() // plan.raw_columns
    for index in reversed(range(len(groups))):
        group = groups[index]
        restore = Sequential([prefix, *groups[:index]]) if index not in plan.saved_inputs else None
        features = None if plan.stream else [
            inputs.pop(index) if restore is None else _restore_input(optimizer.state, chunk, restore, forward_batch)
            for chunk, inputs, _ in batches
        ]
        for first in reversed(range(0, plan.widths[index], plan.raw_columns)):
            stop = min(first + plan.raw_columns, plan.widths[index])
            width = stop - first
            selected, skip = _selected_convolutions(group, first, stop)
            jacobian = workspace[:count * width].view(count, width)
            offset = 0
            for slot, (chunk, inputs, cotangent) in enumerate(batches):
                x = (_restore_input(optimizer.state, chunk, restore, forward_batch)
                     if features is None else features[slot])
                # Only the last pass sends the cotangent to the preceding group.
                raw, upstream, _ = optimizer._block_vjp(group, x, cotangent, None, index > 0 and first == 0,
                                                         selected=selected)
                jacobian[offset:offset + len(chunk)].copy_(raw[:, skip:skip + width])
                offset += len(chunk)
                if first == 0:
                    batches[slot] = (chunk, inputs, upstream)
                    if features is not None:
                        features[slot] = None
                del raw, cotangent, upstream, x
            for tile in reversed(jacobian.split(plan.columns, dim=1)):
                yield index, tile
            del jacobian, tile


def device_jacobian_adjoint(optimizer, samples, dual, first_group, plan):
    weight = samples.reweight_factor.to(torch.float64)
    scaled = dual * (weight / samples.nsamples).sqrt()
    # Move sample centering onto the full dual before splitting its rows.
    coefficients = scaled - scaled.mean()
    step = [tile.to(torch.float64).mT @ coefficients for tile in reversed(first_group)]
    first_block = int(bool(first_group))
    remaining = [dual.new_zeros(width) for width in plan.widths[first_block:]]
    for spins, values in zip(samples.spins.split(plan.batch), coefficients.split(plan.batch), strict=True):
        for index, jac in optimizer._differentiate(spins, first_block=first_block):
            remaining[index - first_block].add_(jac.to(torch.float64).mT @ values)
    return torch.cat([*step, *remaining])
