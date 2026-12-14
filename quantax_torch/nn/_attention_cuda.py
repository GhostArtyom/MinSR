"""Fused inference for small, dense periodic attention layers."""

from functools import cache
from itertools import groupby

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ._cuda_support import cuda_capability
from ._periodic_cuda import _finish_res_sum, _run_blocks
from .modules import Linear, Sequential
from .sum_nets import ResBlock
from .transformer import _ConvTransformerBlock, _OrbitTokens, _PeriodicTransformerBlock, _fused_attention_shape


@triton.jit
def _encode_patterns(SPINS, INDICES, LOOKUP, OUT, count, N: tl.constexpr, BITS: tl.constexpr, TILE: tl.constexpr):
    pos = tl.program_id(0) * TILE + tl.arange(0, TILE)
    site = pos % N
    code = tl.full((TILE,), 0, tl.int32)
    for bit in tl.static_range(BITS):
        neighbor = tl.load(INDICES + site * BITS + bit)
        spin = tl.load(SPINS + pos - site + neighbor, pos < count, 0)
        code += tl.where(spin > 0, 1 << bit, 0)
    tl.store(OUT + pos, tl.load(LOOKUP + code), pos < count)


def _pattern_ids(layer, spins):
    # Avoid materializing the [batch, sites, neighbors] gathers during inference.
    sites, bits = layer.indices.shape
    if not spins.is_contiguous() or spins.shape[-1] != sites or not spins.numel():
        return layer(spins)
    ids = torch.empty_like(spins, dtype=torch.long)
    _encode_patterns[(triton.cdiv(spins.numel(), 256),)](
        spins, layer.indices, layer.lookup, ids, spins.numel(), sites, bits, 256,
    )
    return ids


@triton.jit
def _warp_softmax_sum(subtotal, ROWS: tl.constexpr):
    lane = tl.arange(0, 32)
    for i in tl.static_range(5):
        partner = tl.broadcast_to((lane ^ (16 >> i))[None, :], (ROWS, 32))
        subtotal += tl.gather(subtotal, partner, axis=1)
    return subtotal


@triton.jit
def _bias_softmax(LOGITS, BIAS, OUT, rows, N: tl.constexpr, HEADS: tl.constexpr, SCALE: tl.constexpr,
                  TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    lane = tl.arange(0, 32)
    head_query = row % (HEADS * N)
    entries = ()
    for i in tl.static_range(4):
        col = lane + i * 32
        valid = col[None, :] < N
        product = tl.load(LOGITS + row[:, None] * N + col[None, :], (row[:, None] < rows) & valid, 0)
        bias = tl.load(BIAS + head_query[:, None] * N + col[None, :], valid, 0)
        entries += (tl.where(valid, product * SCALE + bias, -float("inf")),)

    # Match the four entries per lane and XOR reduction of CUDA PersistentSoftmax.
    maximum = tl.max(tl.maximum(tl.maximum(entries[0], entries[1]), tl.maximum(entries[2], entries[3])), 1)
    subtotal = tl.full((TILE, 32), 0, tl.float32)
    exponents = ()
    for i in tl.static_range(4):
        value = libdevice.exp(entries[i] - maximum[:, None])
        exponents += (value,)
        subtotal += value
    subtotal = _warp_softmax_sum(subtotal, TILE)
    for i in tl.static_range(4):
        col = lane + i * 32
        output = libdevice.div_rn(exponents[i], subtotal)
        tl.store(OUT + row[:, None] * N + col[None, :], output, (row[:, None] < rows) & (col[None, :] < N))


def _fused_bias_softmax(logits, bias, scale):
    if not logits.is_contiguous():
        return (logits * scale + bias).softmax(dim=-1)
    heads, sites, _ = logits.shape[-3:]
    weights = torch.empty_like(logits)
    rows = logits.numel() // sites
    _bias_softmax[(triton.cdiv(rows, 4),)](
        logits, bias.contiguous(), weights, rows, sites, heads, scale, 4,
        num_warps=4, enable_fp_fusion=False, enable_reflect_ftz=False,
    )
    return weights


@cache
def _exact_attention_device(device):
    # The two FP32 matrix products were checked against cuBLAS on these devices.
    return cuda_capability(device) in ((8, 9), (12, 0))


def _exact_attention(block, qkv):
    if (qkv.ndim != 3 or qkv.shape[1] != 100 or qkv.dtype != torch.float32 or not qkv.numel()
            or block.relative_bias.dtype != qkv.dtype or block.displacement.shape != (100, 100)):
        return None
    sample_heads = len(qkv) * block.heads
    width = block.head_width
    # The wider heads benefit from fusion when there are enough independent products.
    tuned_shape = 2 <= width <= 32 or (32 < width <= 96 and sample_heads >= 512)
    # A one-feature head and a single matrix pair did not match cuBLAS bitwise.
    if (tuned_shape and sample_heads > 1
            and torch.backends.cuda.matmul.fp32_precision == "ieee" and _exact_attention_device(qkv.device)):
        mixed = _fused_attention(block, qkv, exact=True)
        if mixed is not None:
            return mixed
    return block._torch_attention(qkv, softmax_fn=_fused_bias_softmax)


@triton.jit
def _attention_scores(product, BIAS, DISPLACEMENT, row, col, head, N: tl.constexpr, CLASSES: tl.constexpr,
                      SCALE: tl.constexpr):
    offset = row[:, None] * N + col[None, :]
    valid = (row[:, None] < N) & (col[None, :] < N)
    if DISPLACEMENT is None:
        bias = tl.load(BIAS + head * N * N + offset, valid, 0)
    else:
        index = tl.load(DISPLACEMENT + offset, valid, 0)
        bias = tl.load(BIAS + head * CLASSES + index)
    return tl.where(col[None, :] < N, product * SCALE + bias, -float("inf"))


@triton.jit
def _softmax(scores):
    weights = tl.exp(scores - tl.max(scores, axis=1)[:, None])
    return weights / tl.sum(weights, axis=1)[:, None]


@triton.jit
def _exact_softmax(scores, ROWS: tl.constexpr):
    values = libdevice.exp(scores - tl.max(scores, axis=1)[:, None])
    # Each PyTorch lane sums columns lane + {0,32,64,96} in this order.
    groups = values.reshape((ROWS, 4, 32)).permute((0, 2, 1)).reshape((ROWS, 32, 2, 2))
    even, odd = tl.split(groups)
    first, third = tl.split(even)
    second, fourth = tl.split(odd)
    subtotal = _warp_softmax_sum(first + second + third + fourth, ROWS)
    lane = tl.arange(0, 32)
    total = tl.sum(tl.where(lane[None, :] == 0, subtotal, 0.0), axis=1)
    return libdevice.div_rn(values, total[:, None])


@triton.jit
def _attention(QKV, BIAS, DISPLACEMENT, OUT, N: tl.constexpr, HEADS: tl.constexpr, WIDTH: tl.constexpr,
               CLASSES: tl.constexpr, SCALE: tl.constexpr, QUERY_TILE: tl.constexpr, KEY_TILE: tl.constexpr,
               QUERY_GROUPS: tl.constexpr = 0, EXACT: tl.constexpr = False):
    sample_head = tl.program_id(0) // QUERY_GROUPS if QUERY_GROUPS else tl.program_id(0)
    tile = tl.program_id(0) % QUERY_GROUPS if QUERY_GROUPS else tl.program_id(1)
    sample, head = (sample_head // HEADS).to(tl.int64), sample_head % HEADS
    row = tile * QUERY_TILE + tl.arange(0, QUERY_TILE)
    col = tl.arange(0, KEY_TILE)
    lanes = tl.arange(0, 16)
    channels: tl.constexpr = HEADS * WIDTH
    base = QKV + sample * N * 3 * channels + head * WIDTH
    product = tl.full((QUERY_TILE, KEY_TILE), 0, tl.float32)
    for offset in range(0, WIDTH, 16):
        channel = lanes + offset
        query = tl.load(base + row[:, None] * (3 * channels) + channel[None, :],
                        (row[:, None] < N) & (channel[None, :] < WIDTH), 0)
        key = tl.load(base + channels + col[None, :] * (3 * channels) + channel[:, None],
                      (col[None, :] < N) & (channel[:, None] < WIDTH), 0)
        product = tl.dot(query, key, product, input_precision="ieee")
    scores = _attention_scores(product, BIAS, DISPLACEMENT, row, col, head, N, CLASSES, SCALE)
    weights = _exact_softmax(scores, QUERY_TILE) if EXACT else _softmax(scores)
    for offset in range(0, WIDTH, 16):
        channel = lanes + offset
        value = tl.load(base + 2 * channels + col[:, None] * (3 * channels) + channel[None, :],
                        (col[:, None] < N) & (channel[None, :] < WIDTH), 0)
        mixed = tl.dot(weights, value, input_precision="ieee")
        tl.store(OUT + (sample * N + row[:, None]) * channels + head * WIDTH + channel[None, :],
                 mixed, (row[:, None] < N) & (channel[None, :] < WIDTH))


@triton.jit
def _attention_narrow(QKV, BIAS, DISPLACEMENT, OUT, N: tl.constexpr, HEADS: tl.constexpr, WIDTH: tl.constexpr,
                      CLASSES: tl.constexpr, SCALE: tl.constexpr, GROUPS: tl.constexpr, KEYS: tl.constexpr):
    # Q/K/V planes are contiguous for each head. Four FP32 components can
    # be reduced directly, avoiding the padded dimensions of tl.dot.
    sample_head = tl.program_id(0) // GROUPS
    sample, head = sample_head // HEADS, sample_head % HEADS
    row = (tl.program_id(0) % GROUPS) * 8 + tl.arange(0, 8)
    col = tl.arange(0, KEYS)
    base = QKV + sample_head * (3 * N * WIDTH)
    product = tl.full((8, KEYS), 0, tl.float32)
    for channel in tl.static_range(WIDTH):
        query = tl.load(base + row * WIDTH + channel, row < N, 0)
        key = tl.load(base + (N + col) * WIDTH + channel, col < N, 0)
        product = tl.fma(query[:, None], key[None, :], product)
    weights = _softmax(_attention_scores(product, BIAS, DISPLACEMENT, row, col, head, N, CLASSES, SCALE))
    dest = OUT + (sample * N + row) * (HEADS * WIDTH) + head * WIDTH
    for channel in tl.static_range(WIDTH):
        value = tl.load(base + (2 * N + col) * WIDTH + channel, col < N, 0)
        mixed = tl.sum(weights * value[None, :], axis=1)
        tl.store(dest + channel, mixed, row < N)


def _fused_attention(block, qkv, *, exact=False):
    if qkv.ndim != 3 or not qkv.is_contiguous() or qkv.dtype != torch.float32:
        return None
    batch, sites, _ = qkv.shape
    bias, displacement = block.relative_bias, block.displacement
    supported_shape = sites == 100 if exact else _fused_attention_shape(sites, block.head_width)
    if (not batch or not supported_shape
            or displacement.shape != (sites, sites) or not displacement.is_contiguous()
            or bias.dtype != qkv.dtype or not bias.is_contiguous()):
        return None
    heads, width = block.heads, block.head_width
    classes = bias.shape[1]
    mixed = qkv.new_empty((batch, sites, heads * width))
    keys = triton.next_power_of_2(sites)
    if not exact and sites == 100 and width == 4:
        packed = qkv.reshape(batch, sites, 3, heads, width).permute(0, 3, 2, 1, 4).contiguous()
        groups = triton.cdiv(sites, 8)
        _attention_narrow[(batch * heads * groups,)](
            packed, bias, displacement, mixed, sites, heads, width, classes, block.scale, groups, keys,
            num_warps=2, enable_fp_fusion=False,
        )
    else:
        grouped = exact or (sites == 100 and width == 8)
        query_tile = 16
        warps = 4 if not grouped or (exact and width <= 16) else 2
        groups = triton.cdiv(sites, query_tile)
        if grouped and batch >= 128:
            # All samples use the same relative bias. Gather it once rather
            # than repeating the displacement lookup for every query tile.
            bias = bias.index_select(1, displacement.flatten())
            displacement = None
        grid = (batch * heads * groups,) if grouped else (batch * heads, groups)
        _attention[grid](
            qkv, bias, displacement, mixed, sites, heads, width, classes, block.scale, query_tile, keys,
            groups if grouped else 0, exact, num_warps=warps,
            enable_fp_fusion=False, enable_reflect_ftz=not exact,
        )
    return mixed


@triton.jit
def _norm_qkv(X, WEIGHT, SHIFT, PROJECTION, BIAS, QKV, rows,
              C: tl.constexpr, EPS: tl.constexpr, TILE: tl.constexpr, COLS: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    col = tl.arange(0, C)
    dest = tl.arange(0, COLS)
    valid = row[:, None] < rows
    # Match CUDA LayerNorm's four-value Welford groups and warp reduction.
    lane = tl.arange(0, C // 4)
    start = row[:, None] * C + 4 * lane[None, :]
    mean = tl.load(X + start, valid, 0)
    m2 = tl.full((TILE, C // 4), 0, tl.float32)
    for i in tl.static_range(1, 4):
        value = tl.load(X + start + i, valid, 0)
        delta = value - mean
        mean = tl.fma(delta, 1.0 / (i + 1), mean)
        m2 = tl.fma(delta, value - mean, m2)
    for i in tl.static_range(0, 2 if C == 16 else 3):
        stride = (C // 8) >> i
        other = tl.broadcast_to(((lane + stride) % (C // 4))[None, :], (TILE, C // 4))
        partner_mean = tl.gather(mean, other, axis=1)
        delta = mean - partner_mean
        m2 = tl.fma(delta * delta * (4 << i), 0.5, tl.gather(m2, other, axis=1) + m2)
        mean = partner_mean * 0.5 + mean * 0.5
    mean = tl.sum(tl.where(lane[None, :] == 0, mean, 0.0), axis=1)
    variance = tl.sum(tl.where(lane[None, :] == 0, m2, 0.0), axis=1) / C
    x = tl.load(X + row[:, None] * C + col[None, :], valid, 0)
    scaled = (x - mean[:, None]) * libdevice.rsqrt(variance + EPS)[:, None]
    normalized = tl.fma(tl.load(WEIGHT + col)[None, :], scaled, tl.load(SHIFT + col)[None, :])
    weights = tl.load(PROJECTION + dest[None, :] * C + col[:, None], dest[None, :] < 3 * C, 0)
    values = tl.dot(normalized, weights, input_precision="ieee") + tl.load(BIAS + dest, dest < 3 * C, 0)[None, :]
    tl.store(QKV + row[:, None] * (3 * C) + dest[None, :], values, valid & (dest[None, :] < 3 * C))


def _project_qkv(block, tokens):
    channels = tokens.shape[-1]
    if (tokens.ndim != 3 or channels not in (16, 32) or not tokens.numel()
            or tokens.dtype != torch.float32 or not tokens.is_contiguous()):
        return None
    norm, projection = block.attention_norm, block.qkv
    if (type(norm) is not torch.nn.LayerNorm or norm.normalized_shape != (channels,)
            or type(projection) is not Linear or projection.in_features != channels
            or projection.out_features != 3 * channels
            or any(p is None or p.dtype != tokens.dtype or not p.is_contiguous()
                   for p in (norm.weight, norm.bias, projection.weight, projection.bias))
            or any(p.data_ptr() % 16 for p in (tokens, norm.weight, norm.bias))):
        return None
    rows = tokens.numel() // channels
    qkv = tokens.new_empty((*tokens.shape[:-1], 3 * channels))
    _norm_qkv[(triton.cdiv(rows, 32),)](
        tokens, norm.weight, norm.bias, projection.weight, projection.bias, qkv, rows,
        channels, norm.eps, 32, triton.next_power_of_2(3 * channels), num_warps=4, enable_fp_fusion=False,
    )
    return qkv


@triton.jit
def _residual_norm(X, P, BIAS, WEIGHT, SHIFT, RESIDUAL, NORM,
                   rows, C: tl.constexpr, EPS: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    col = tl.arange(0, C)
    offset = row[:, None] * C + col[None, :]
    valid = row[:, None] < rows
    x = tl.load(X + offset, valid, 0)
    projected = tl.load(P + offset, valid, 0) + tl.load(BIAS + col)[None, :]
    residual = x + projected
    centered = residual - tl.sum(residual, axis=1)[:, None] / C
    variance = tl.sum(centered * centered, axis=1) / C
    normalized = centered * libdevice.rsqrt(variance + EPS)[:, None]
    normalized = normalized * tl.load(WEIGHT + col)[None, :] + tl.load(SHIFT + col)[None, :]
    tl.store(RESIDUAL + offset, residual, valid)
    tl.store(NORM + offset, normalized, valid)


@triton.jit
def _bias_gelu(X, BIAS, size, C: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    value = tl.load(X + i, i < size, 0) + tl.load(BIAS + i % C)
    # Match the exact GELU formula used by torch.nn.GELU.
    result = (value * 0.5) * (1 + libdevice.erf(value * 0.7071067811865476))
    tl.store(X + i, result, i < size)


@triton.jit
def _bias_residual(X, BIAS, RESIDUAL, size, C: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    output = tl.load(X + i, i < size, 0) + tl.load(BIAS + i % C)
    output += tl.load(RESIDUAL + i, i < size, 0)
    tl.store(X + i, output, i < size)


def _finish_block(block, tokens, mixed):
    channels = tokens.shape[-1]
    if (tokens.ndim != 3 or channels not in (16, 32) or not tokens.numel()
            or tokens.dtype != torch.float32 or mixed.dtype != tokens.dtype
            or not tokens.is_contiguous() or not mixed.is_contiguous() or len(block.mlp) != 3):
        return None
    project, norm = block.project, block.mlp_norm
    expand, gelu, reduce = block.mlp
    if (type(norm) is not torch.nn.LayerNorm or norm.normalized_shape != (channels,)
            or any(p is None or p.dtype != tokens.dtype or not p.is_contiguous()
                   for p in (norm.weight, norm.bias))
            or type(gelu) is not torch.nn.GELU or gelu.approximate != "none"
            or any(type(layer) is not Linear or layer.in_features != cin or layer.out_features != cout
                   or layer.weight.dtype != tokens.dtype or layer.bias is None
                   or layer.bias.dtype != tokens.dtype or not layer.bias.is_contiguous()
                   for layer, cin, cout in ((project, channels, channels), (expand, channels, 2 * channels),
                                            (reduce, 2 * channels, channels)))):
        return None

    projected = mixed.flatten(0, 1).mm(project.weight.T)
    residual, normalized = torch.empty_like(projected), torch.empty_like(projected)
    _residual_norm[(triton.cdiv(len(projected), 16),)](
        tokens, projected, project.bias, norm.weight, norm.bias, residual, normalized,
        len(projected), channels, norm.eps, 16, num_warps=4, enable_fp_fusion=False,
    )
    hidden = normalized.mm(expand.weight.T)
    _bias_gelu[(triton.cdiv(hidden.numel(), 256),)](
        hidden, expand.bias, hidden.numel(), 2 * channels, 256, enable_fp_fusion=False,
    )
    out = hidden.mm(reduce.weight.T)
    _bias_residual[(triton.cdiv(out.numel(), 256),)](out, reduce.bias, residual, out.numel(), channels, 256)
    return out.reshape_as(tokens)


def _infer(net, spins, *, periodic, exact=False):
    hooks = torch.nn.modules.module
    if (torch.is_grad_enabled() or torch.is_autocast_enabled("cuda") or not spins.is_cuda
            or torch.are_deterministic_algorithms_enabled() or type(net) is not Sequential
            or hooks._global_forward_hooks or hooks._global_forward_pre_hooks
            or any(layer._forward_hooks or layer._forward_pre_hooks for layer in net.modules())):
        return net(spins)

    def run(layers, x):
        for layer in layers:
            if type(layer) is _OrbitTokens:
                x = _pattern_ids(layer, x)
            elif type(layer) in (_PeriodicTransformerBlock, _ConvTransformerBlock):
                if exact:
                    x = layer(x, attention_fn=_exact_attention)
                else:
                    x = layer(x, project_fn=_project_qkv, attention_fn=_fused_attention, finish_fn=_finish_block)
            else:
                x = layer(x)
        return x

    with torch.cuda.device(spins.device):
        layers = net.layers
        if not periodic:
            return run(layers, spins)
        x = layers[0](spins)
        # The attention block divides the residual trunk into two runs.
        for convolutions, group in groupby(layers[1:-3], lambda layer: type(layer) is ResBlock):
            x = _run_blocks(x, tuple(group), (None, 0, 0)) if convolutions else run(group, x)
        out = _finish_res_sum(x, layers[-3:])
        return run(layers[-3:], x) if out is None else out


def transformer_forward(net, spins):
    return _infer(net, spins, periodic=False, exact=True)


def conv_attention_forward(net, spins):
    return _infer(net, spins, periodic=False)


def conv_transformer_forward(net, spins):
    return _infer(net, spins, periodic=True)
