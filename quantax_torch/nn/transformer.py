import math

import torch
from torch import nn

from .activation import Exp, Scale, SinhShift
from .modules import Lambda, Linear, Sequential
from .sum_nets import ResSum
from ..global_defs import get_generator, get_lattice, get_params_dtype, is_default_cpl, is_params_cpl
from ..sites import Grid


def _fused_attention_shape(sites, head_width):
    return 32 <= sites <= 128 and 1 <= head_width <= 16


class _PeriodicTransformerBlock(nn.Module):
    def __init__(self, channels, heads, extent, *, square_bias=False, share_square_bias=True, generator=None):
        super().__init__()
        self.heads = heads
        self.head_width = channels // heads
        self.scale = self.head_width ** -0.5
        dtype = get_params_dtype()
        self.attention_norm = nn.LayerNorm(channels, dtype=dtype)
        self.qkv = Linear(channels, 3 * channels, key=generator)
        self.project = Linear(channels, channels, key=generator)
        self.mlp_norm = nn.LayerNorm(channels, dtype=dtype)
        self.mlp = nn.Sequential(
            Linear(channels, 2 * channels, key=generator),
            nn.GELU(),
            Linear(2 * channels, channels, key=generator),
        )

        sites = torch.arange(extent**2)
        rows, cols = sites // extent, sites % extent
        delta_row = (rows[:, None] - rows[None, :]) % extent
        delta_col = (cols[:, None] - cols[None, :]) % extent
        displacement = delta_row * extent + delta_col
        if square_bias:
            # Reflections remove the signs of the periodic displacements;
            # interchanging axes then leaves one unordered pair per C4v orbit.
            delta_row = torch.minimum(delta_row, extent - delta_row)
            delta_col = torch.minimum(delta_col, extent - delta_col)
            major = torch.maximum(delta_row, delta_col)
            minor = torch.minimum(delta_row, delta_col)
            shell_index = major * (major + 1) // 2 + minor
            distances = extent // 2 + 1
            bias = torch.empty(heads, distances * (distances + 1) // 2, dtype=dtype)
            generator = get_generator(bias.device) if generator is None else generator
            nn.init.normal_(bias, generator=generator)
            # Start different heads on different distance shells. A log(N)
            # bonus lets one shell compete with the N sites in a softmax row.
            head = torch.arange(heads)
            shell = head % min(4, bias.shape[1])
            bias[head, shell] += math.log(extent**2)
            if share_square_bias:
                displacement = shell_index
            else:
                # Expand the initialized shells without changing the wave function or RNG draws.
                shifts = torch.arange(extent**2)
                bias = bias[:, shell_index[shifts, 0]]
        else:
            bias = torch.zeros(heads, extent**2, dtype=dtype)
        self.register_buffer("displacement", displacement, persistent=False)
        self.relative_bias = nn.Parameter(bias)

    def _torch_attention(self, qkv, softmax_fn=None):
        # [..., sites, 3, heads, width] -> [..., heads, 3, sites, width]
        split = qkv.unflatten(-1, (3, self.heads, self.head_width)).transpose(-4, -2)
        query, key, value = split.unbind(-3)
        logits = query @ key.transpose(-1, -2)
        bias = self.relative_bias[:, self.displacement]
        if softmax_fn is None:
            attention = (logits * self.scale + bias).softmax(dim=-1)
        else:
            attention = softmax_fn(logits, bias, self.scale)
        return (attention @ value).transpose(-3, -2).flatten(-2)

    def forward(self, tokens, *, project_fn=None, attention_fn=None, finish_fn=None):
        qkv = None if project_fn is None else project_fn(self, tokens)
        if qkv is None:
            qkv = self.qkv(self.attention_norm(tokens))
        mixed = None if attention_fn is None else attention_fn(self, qkv)
        if mixed is None:
            mixed = self._torch_attention(qkv)
        if finish_fn is not None:
            result = finish_fn(self, tokens, mixed)
            if result is not None:
                return result
        tokens = tokens + self.project(mixed)
        return tokens + self.mlp(self.mlp_norm(tokens))


class _ConvTransformerBlock(_PeriodicTransformerBlock):
    def forward(self, features, *, project_fn=None, attention_fn=None, finish_fn=None):
        tokens = super().forward(features.flatten(-2).transpose(-1, -2),
                                 project_fn=project_fn, attention_fn=attention_fn, finish_fn=finish_fn)
        return tokens.transpose(-1, -2).reshape_as(features)


def _square_extent(name, channels, attention_heads):
    lattice = get_lattice()
    if (not isinstance(lattice, Grid) or lattice.dim != 2
            or lattice.shape[0] != lattice.shape[1] or not lattice.pbc.all()):
        raise ValueError(f"{name} requires a periodic square grid.")
    if is_default_cpl() or is_params_cpl():
        raise ValueError(f"{name} requires real parameters and real wave functions.")
    if channels < 1 or attention_heads < 1 or channels % attention_heads:
        raise ValueError("channels must be positive and divisible by positive attention_heads.")
    return lattice.shape[0]


def ConvTransformer(depth, channels, kernel_size, use_sinh=True, *, attention_heads=4,
                    attention_blocks=1, generator=None):
    """ResSum with global attention between groups of periodic convolutions."""
    extent = _square_extent("ConvTransformer", channels, attention_heads)
    residual_blocks = depth // 2
    if not 1 <= attention_blocks <= max(1, residual_blocks - 1):
        raise ValueError("attention_blocks must fit between the convolution residual blocks.")
    net = ResSum(depth, channels, kernel_size, use_sinh=use_sinh, generator=generator)
    for i in range(attention_blocks):
        after = max(1, (i + 1) * residual_blocks // (attention_blocks + 1))
        block = _ConvTransformerBlock(channels, attention_heads, extent, generator=generator)
        net.insert(1 + after + i, block)
    net.config.update(architecture="conv-transformer", attention_heads=attention_heads)
    if attention_blocks != 1:
        net.config["attention_blocks"] = attention_blocks
    return net


def Transformer(depth=4, channels=32, use_sinh=True, *, attention_heads=4, built_in_a1=True, generator=None):
    """A translation-invariant site-token wave function with optional C4v invariance."""
    extent = _square_extent("Transformer", channels, attention_heads)
    if depth < 1 or channels < 2:
        raise ValueError("Transformer requires positive depth and at least two channels.")
    layers = [Lambda(lambda spins: spins.unsqueeze(-1)), Linear(1, channels, key=generator)]
    layers.extend(
        _PeriodicTransformerBlock(channels, attention_heads, extent, square_bias=True,
                                  share_square_bias=built_in_a1, generator=generator)
        for _ in range(depth)
    )
    layers.extend([
        Scale(1 / math.sqrt(depth)),
        SinhShift() if use_sinh else Exp(),
        Lambda(lambda tokens: tokens.mean(dim=(-2, -1))),
    ])
    net = Sequential(layers)
    net.config = dict(depth=depth, channels=channels, use_sinh=use_sinh,
                      architecture="transformer", attention_heads=attention_heads)
    if not built_in_a1:
        net.config["built_in_a1"] = False
    return net
