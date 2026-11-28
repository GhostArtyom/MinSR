import math

import torch
from torch import nn

from .activation import Exp, Scale, SinhShift
from .modules import Lambda, Linear, Sequential
from .sum_nets import ResSum
from ..global_defs import get_generator, get_lattice, get_params_dtype, is_default_cpl, is_params_cpl
from ..sites import Grid


class _PeriodicTransformerBlock(nn.Module):
    def __init__(self, channels, heads, extent, *, square_symmetry=False, generator=None):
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
        if square_symmetry:
            # Reflections remove the signs of the periodic displacements;
            # interchanging axes then leaves one unordered pair per C4v orbit.
            delta_row = torch.minimum(delta_row, extent - delta_row)
            delta_col = torch.minimum(delta_col, extent - delta_col)
            major = torch.maximum(delta_row, delta_col)
            minor = torch.minimum(delta_row, delta_col)
            displacement = major * (major + 1) // 2 + minor
            distances = extent // 2 + 1
            bias = torch.empty(heads, distances * (distances + 1) // 2, dtype=dtype)
            # A uniform bias initially erases geometry from a site-only embedding.
            generator = get_generator(bias.device) if generator is None else generator
            nn.init.normal_(bias, std=0.1, generator=generator)
        else:
            displacement = delta_row * extent + delta_col
            bias = torch.zeros(heads, extent**2, dtype=dtype)
        self.register_buffer("displacement", displacement, persistent=False)
        self.relative_bias = nn.Parameter(bias)

    def forward(self, tokens):
        qkv = self.qkv(self.attention_norm(tokens))
        # [..., sites, 3, heads, width] -> [..., heads, 3, sites, width]
        qkv = qkv.unflatten(-1, (3, self.heads, self.head_width)).transpose(-4, -2)
        query, key, value = qkv.unbind(-3)
        logits = (query @ key.transpose(-1, -2)) * self.scale
        attention = (logits + self.relative_bias[:, self.displacement]).softmax(dim=-1)
        mixed = (attention @ value).transpose(-3, -2).flatten(-2)
        tokens = tokens + self.project(mixed)
        return tokens + self.mlp(self.mlp_norm(tokens))


class _ConvTransformerBlock(_PeriodicTransformerBlock):
    def forward(self, features):
        tokens = super().forward(features.flatten(-2).transpose(-1, -2))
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


def ConvTransformer(depth, channels, kernel_size, use_sinh=True, *, attention_heads=4, generator=None):
    """ResSum with a global attention block on a periodic square grid."""
    extent = _square_extent("ConvTransformer", channels, attention_heads)
    net = ResSum(depth, channels, kernel_size, use_sinh=use_sinh, generator=generator)
    block = _ConvTransformerBlock(channels, attention_heads, extent, generator=generator)
    net.insert(1 + max(1, depth // 4), block)
    net.config.update(architecture="conv-transformer", attention_heads=attention_heads)
    return net


def Transformer(depth=4, channels=32, use_sinh=True, *, attention_heads=4, generator=None):
    """A site-token wave function invariant under translations and C4v."""
    extent = _square_extent("Transformer", channels, attention_heads)
    if depth < 1 or channels < 2:
        raise ValueError("Transformer requires positive depth and at least two channels.")
    layers = [Lambda(lambda spins: spins.unsqueeze(-1)), Linear(1, channels, key=generator)]
    layers.extend(
        _PeriodicTransformerBlock(channels, attention_heads, extent, square_symmetry=True, generator=generator)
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
    return net
