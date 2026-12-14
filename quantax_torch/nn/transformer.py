import math

import torch
from torch import nn

from .activation import Exp, Scale, SinhShift
from .modules import Lambda, Linear, NoGradLayer, Sequential
from .sum_nets import ResSum
from ..global_defs import get_generator, get_lattice, get_params_dtype, is_default_cpl, is_params_cpl
from ..sites import Grid


TRANSFORMER_INPUTS = ("site", "neighbors", "patch", "orbit", "diamond")
TRANSFORMER_ATTENTION = ("standard", "factored")


def _fused_attention_shape(sites, head_width):
    return 32 <= sites <= 128 and 1 <= head_width <= 16


class _PeriodicTransformerBlock(nn.Module):
    def __init__(self, channels, heads, extent, *, square_bias=False, share_square_bias=True,
                 factored=False, ffn_width=None, generator=None):
        super().__init__()
        self.heads = heads
        self.head_width = channels // heads
        self.scale = self.head_width ** -0.5
        dtype = get_params_dtype()
        self.attention_norm = nn.LayerNorm(channels, dtype=dtype)
        qkv = Linear(channels, 3 * channels, key=generator)
        if factored:
            # Keep V and the subsequent initialization draws paired with standard attention.
            qkv.out_features = channels
            qkv.weight = nn.Parameter(qkv.weight.detach()[-channels:].clone())
            qkv.bias = nn.Parameter(qkv.bias.detach()[-channels:].clone())
            self.value = qkv
        else:
            self.qkv = qkv
        self.factored = factored
        self.project = Linear(channels, channels, key=generator)
        self.mlp_norm = nn.LayerNorm(channels, dtype=dtype)
        hidden = 2 * channels if ffn_width is None else ffn_width
        self.mlp = nn.Sequential(
            Linear(channels, hidden, key=generator),
            nn.GELU(),
            Linear(hidden, channels, key=generator),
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
        if factored:
            # Normalize over all lattice sites, counting the multiplicity of each shared displacement.
            self.relative_weight = nn.Parameter((bias - bias[:, displacement[0]].logsumexp(-1, keepdim=True)).exp())
        else:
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
        if self.factored:
            values = self.value(self.attention_norm(tokens))
            values = values.unflatten(-1, (self.heads, self.head_width)).transpose(-3, -2)
            weights = self.relative_weight[:, self.displacement]
            mixed = torch.einsum("hij,...hjd->...hid", weights, values).transpose(-3, -2).flatten(-2)
        else:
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


class _NeighborFeatures(NoGradLayer):
    def __init__(self, extent):
        super().__init__()
        sites = torch.arange(extent**2)
        row, col = sites // extent, sites % extent
        offsets = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1], [-1, -1], [-1, 1], [1, -1], [1, 1]])
        dr, dc = offsets[:, None].unbind(-1)
        neighbors = ((row + dr) % extent) * extent + (col + dc) % extent
        self.register_buffer("neighbors", neighbors, persistent=False)

    def forward(self, spins):
        up, down, left, right, nw, ne, sw, se = spins[..., self.neighbors].unbind(-2)
        return torch.stack((spins, (up + down + left + right) * 0.25, (nw + ne + sw + se) * 0.25,
                            (up * down + left * right) * 0.5), dim=-1)


class _OrbitTokens(NoGradLayer):
    """Local spin patterns modulo C4v, optionally also modulo spin inversion."""

    def __init__(self, extent, *, diamond=False):
        super().__init__()
        radius = 2 if diamond else 1
        axis = torch.arange(-radius, radius + 1)
        dr, dc = torch.meshgrid(axis, axis, indexing="ij")
        mask = dr.abs() + dc.abs() <= 2
        sites = torch.arange(extent**2)
        row = (sites[:, None] // extent + dr[mask]) % extent
        col = (sites[:, None] % extent + dc[mask]) % extent
        self.register_buffer("indices", row * extent + col, persistent=False)

        # Choose the smallest of eight binary encodings once, not per sample.
        bits = 1 << torch.arange(row.shape[1])
        codes = torch.arange(1 << len(bits))
        grid = torch.zeros_like(dr)
        grid[mask] = bits
        images = torch.stack([g.rot90(k)[mask] for g in (grid, grid.flip(0)) for k in range(4)])
        if diamond:
            # Complement all bits if the center is down: only relative spins remain.
            codes = torch.where((codes & bits[len(bits) // 2]) == 0, len(codes) - 1 - codes, codes)
        canonical = (((codes[:, None] & bits) != 0)[:, None] * images).sum(-1).amin(1)
        classes, lookup = canonical.unique(sorted=True, return_inverse=True)
        self.vocab_size = len(classes)
        self.register_buffer("lookup", lookup, persistent=False)
        self.register_buffer("bits", bits.to(torch.int32), persistent=False)

    def forward(self, spins):
        code = ((spins[..., self.indices] > 0) * self.bits).sum(-1, dtype=torch.int32)
        return self.lookup[code]


class _PatchFeatures(NoGradLayer):
    def __init__(self, extent):
        super().__init__()
        grid = torch.arange(extent**2).reshape(extent, extent)
        origins = []
        for row, col in ((0, 0), (0, 1), (1, 0), (1, 1)):
            shifted = grid.roll((-row, -col), (0, 1))
            patches = shifted.reshape(extent // 2, 2, extent // 2, 2).transpose(1, 2).reshape(-1, 4)
            origins.append(patches)
        self.register_buffer("indices", torch.stack(origins), persistent=False)

    def forward(self, spins):
        a, b, c, d = spins[..., self.indices].unbind(-1)
        edges = (a * b + a * c + b * d + c * d) * 0.25
        diagonals = (a * d + b * c) * 0.5
        return torch.stack(((a + b + c + d) * 0.25, edges, diagonals), dim=-1)


def _square_extent(name, channels, attention_heads):
    lattice = get_lattice()
    if (not isinstance(lattice, Grid) or lattice.dim != 2
            or lattice.shape[0] != lattice.shape[1] or not lattice.pbc.all()):
        raise ValueError(f"{name} requires a periodic square grid.")
    if is_default_cpl() or is_params_cpl():
        raise ValueError(f"{name} requires real parameters and real wave functions.")
    if channels < 1 or attention_heads < 1:
        raise ValueError(f"{name} requires positive channels and attention_heads, got {channels} and {attention_heads}.")
    if channels % attention_heads:
        raise ValueError(f"{name} channels={channels} is not divisible by attention_heads={attention_heads}.")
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


def Transformer(depth=4, channels=32, use_sinh=True, *, attention_heads=4, built_in_a1=True,
                transformer_input="site", transformer_attention="standard", transformer_ffn_width=None,
                transformer_pool=False, generator=None):
    """A periodic Transformer wave function with site, pattern or plaquette tokens."""
    extent = _square_extent("Transformer", channels, attention_heads)
    if depth < 1 or channels < 2:
        raise ValueError("Transformer requires positive depth and at least two channels.")
    if transformer_input not in TRANSFORMER_INPUTS:
        raise ValueError(f"Unknown Transformer input {transformer_input!r}.")
    if transformer_attention not in TRANSFORMER_ATTENTION:
        raise ValueError(f"Unknown Transformer attention {transformer_attention!r}.")
    if transformer_ffn_width is not None and transformer_ffn_width < 1:
        raise ValueError("Transformer FFN width must be positive.")
    token_extent = extent
    if transformer_input in ("orbit", "diamond"):
        tokens = _OrbitTokens(extent, diamond=transformer_input == "diamond")
        weight = torch.empty(tokens.vocab_size, channels, dtype=get_params_dtype())
        nn.init.normal_(weight, generator=get_generator(weight.device) if generator is None else generator)
        layers = [tokens, nn.Embedding.from_pretrained(weight, freeze=False)]
        readout = Lambda(lambda tokens: tokens.mean(dim=(-2, -1)))
    elif transformer_input == "patch":
        if extent % 2:
            raise ValueError("2 × 2 Transformer patches require an even lattice extent.")
        token_extent = extent // 2
        layers = [_PatchFeatures(extent), Linear(3, channels, key=generator)]
        readout = Lambda(lambda tokens: tokens.mean(dim=(-3, -2, -1)))
    else:
        readout = Lambda(lambda tokens: tokens.mean(dim=(-2, -1)))
        embed = Linear(1, channels, key=generator)
        if transformer_input == "neighbors":
            # Grow the site embedding without advancing the baseline initializer.
            embed.in_features = 4
            embed.weight = nn.Parameter(torch.cat((embed.weight.detach(), embed.weight.new_zeros((channels, 3))), dim=1))
            layers = [_NeighborFeatures(extent), embed]
        else:
            layers = [Lambda(lambda spins: spins.unsqueeze(-1)), embed]
    layers.extend(
        _PeriodicTransformerBlock(channels, attention_heads, token_extent, square_bias=True,
                                  share_square_bias=built_in_a1, factored=transformer_attention == "factored",
                                  ffn_width=transformer_ffn_width, generator=generator)
        for _ in range(depth)
    )
    scale = 1 / math.sqrt(depth)
    if transformer_pool:
        # Sum over sites before the nonlinearity, retaining the patch-origin axis.
        layers.append(Lambda(lambda x: x.sum(dim=-2, keepdim=True)))
        # The pooled channels have a coherent offset. Temper it to avoid
        # random sign changes and a few dominant samples at initialization.
        scale /= 5 * token_extent
    layers.extend([
        Scale(scale),
        SinhShift() if use_sinh else Exp(),
        readout,
    ])
    net = Sequential(layers)
    net.config = dict(depth=depth, channels=channels, use_sinh=use_sinh,
                      architecture="transformer", attention_heads=attention_heads)
    if not built_in_a1:
        net.config["built_in_a1"] = False
    if transformer_input != "site":
        net.config["transformer_input"] = transformer_input
    if transformer_attention != "standard":
        net.config["transformer_attention"] = transformer_attention
    if transformer_ffn_width is not None:
        net.config["transformer_ffn_width"] = transformer_ffn_width
    if transformer_pool:
        net.config["transformer_pool"] = True
    return net
