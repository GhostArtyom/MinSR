import math

import torch
from torch import nn
from torch.nn import functional as F

from .activation import Exp, Scale, SinhShift
from .initializers import he_normal
from .modules import Conv, NoGradLayer, Sequential, _circular_pad
from .nqs_layers import ConvSymmetrize, ReshapeConv
from ..global_defs import get_lattice, get_params_dtype, is_default_cpl, is_params_cpl
from ..symmetry import C4v


class SymmetricSpinInput(ReshapeConv):
    def __init__(self, point_group, spin_even, device):
        super().__init__()
        directions = C4v().get_symm_spins(torch.arange(math.prod(self.shape), device=device)) if point_group else None
        self.register_buffer("directions", directions, persistent=False)
        self.spin_even = spin_even

    def forward(self, spins):
        if self.directions is not None:
            spins = spins[..., self.directions]
        features = super().forward(spins)
        if self.spin_even:
            # Keep one directed bond per axis and site, including across the periodic boundary.
            features = torch.cat(tuple(features * features.roll(-1, axis) for axis in (-1, -2)), dim=-3)
        return features


class DirectionAverage(NoGradLayer):
    def forward(self, amplitudes):
        return amplitudes.mean(dim=-1)


class _SymmetricStem(nn.Module):
    def __init__(self, channels, kernel_size, a1, spin_even, device, generator):
        super().__init__()
        self.conv = Conv(2, 1, channels, kernel_size, use_bias=not spin_even, kernel_init=he_normal,
                         device=device, key=generator)
        self.a1 = a1
        self.spin_even = spin_even
        self.channels = channels

    def forward(self, x):
        if not self.a1:
            features = self.conv(x).abs()
        else:
            # Apply the nonlinearity before averaging the eight filter responses.
            weight = self.conv.weight
            reflected = weight.flip(-1)
            orbit = torch.cat([image.rot90(k, (-2, -1)) for image in (weight, reflected) for k in range(4)])
            bias = self.conv.bias
            padded = _circular_pad(x, self.conv._circular_pads)
            features = F.conv2d(padded, orbit, None if bias is None else bias.repeat(8))
            features = features.abs() if self.spin_even else features.relu()
            features = features.unflatten(-3, (8, self.channels)).mean(dim=-4)
        # Use channels-last storage with operations supported by vmap.
        return features.movedim(-3, -1).contiguous().movedim(-1, -3)


class _SquareConv(nn.Module):
    """A scalar periodic convolution with one parameter per C4v orbit of offsets."""

    def __init__(self, channels, kernel_size, bias, device, generator):
        super().__init__()
        radius = kernel_size // 2
        offsets = torch.arange(-radius, radius + 1, device=device).abs()
        major = torch.maximum(offsets[:, None], offsets)
        minor = torch.minimum(offsets[:, None], offsets)
        self.register_buffer("offset_orbit", major * (major + 1) // 2 + minor, persistent=False)
        self.padding = ((radius, radius),) * 2
        dtype = get_params_dtype()
        count = (radius + 1) * (radius + 2) // 2
        self.coefficients = nn.Parameter(torch.empty(channels, channels, count, device=device, dtype=dtype))
        he_normal(self.coefficients, generator)
        # Equal taps in each orbit add coherently for spatially constant
        # features. Match He variance for that sum using squared orbit sizes.
        squared_orbit_sizes = 1 + 32 * radius**2
        with torch.no_grad():
            self.coefficients.mul_(math.sqrt(count / squared_orbit_sizes))
        self.bias = nn.Parameter(torch.zeros(channels, device=device, dtype=dtype)) if bias else None

    def forward(self, x):
        return F.conv2d(_circular_pad(x, self.padding), self.coefficients[..., self.offset_orbit], self.bias)


def symmetric_res_sum(depth, channels, kernel_size, use_sinh, trans_symm, mode, device, generator, *, version):
    from .sum_nets import ResBlock

    lattice = get_lattice()
    if (lattice.dim != 2 or lattice.shape[0] != lattice.shape[1] or lattice.shape[-1] != 1
            or not all(lattice.pbc) or not torch.equal(torch.as_tensor(lattice.basis_vectors), torch.eye(2))):
        raise ValueError("Built-in ResSum symmetries require a one-site periodic square lattice.")
    if is_default_cpl() or is_params_cpl() or trans_symm is not None:
        raise ValueError("Built-in ResSum symmetries require real values and the default zero momentum.")
    if kernel_size < (3 if version == 1 else 1) or not kernel_size % 2 or kernel_size > 2 * lattice.shape[0] + 1:
        raise ValueError("Built-in ResSum symmetries require a centered odd kernel that fits the lattice padding.")

    a1 = mode in ("a1", "both")
    spin_even = mode in ("spin", "both")
    nblocks = depth // 2
    tail = [Scale(1 / math.sqrt(nblocks)), SinhShift() if use_sinh else Exp(), ConvSymmetrize()]
    if version == 2:
        stem = SymmetricSpinInput(a1, spin_even, device)
        blocks = [ResBlock(lattice, channels, kernel_size, i, nblocks, device=device, generator=generator,
                           bond_input=spin_even and i == 0) for i in range(nblocks)]
        if a1:
            tail.append(DirectionAverage())
        net = Sequential([stem, *blocks, *tail])
        net.direction_count = len(stem.directions) if a1 else 1
        return net

    stem = _SymmetricStem(channels, kernel_size, a1, spin_even, device, generator)

    def square_conv(bias=True):
        return _SquareConv(channels, kernel_size, bias, device, generator)

    refine = (square_conv(nblocks > 1) if a1 else
              Conv(2, channels, channels, kernel_size, use_bias=nblocks > 1, kernel_init=he_normal,
                   device=device, key=generator))
    blocks = []
    for i in range(1, nblocks):
        block = ResBlock(lattice, channels, kernel_size, i, nblocks, device=device, generator=generator)
        if a1:
            block.conv1, block.conv2 = square_conv(), square_conv(i < nblocks - 1)
        blocks.append(block)
    return Sequential([ReshapeConv(), stem, refine, *blocks, *tail])
