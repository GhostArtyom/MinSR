import math

from torch import nn

from .activation import Exp, Scale, SinhShift, pair_cpl
from .initializers import he_normal
from .modules import Conv, Lambda, Sequential
from .nqs_layers import ConvSymmetrize, ReshapeConv
from ..global_defs import get_lattice, is_default_cpl, is_params_cpl
from ..symmetry import Identity


class ResBlock(nn.Module):
    def __init__(self, lattice, channels, kernel_size, nblock, total_blocks, *, device=None, generator=None,
                 bond_input=False):
        super().__init__()
        in_channels = 2 if bond_input else lattice.shape[-1] if nblock == 0 else channels
        self.conv1 = Conv(lattice.dim, in_channels, channels, kernel_size, kernel_init=he_normal,
                          device=device, key=generator)
        self.conv2 = Conv(lattice.dim, channels, channels, kernel_size, kernel_init=he_normal,
                          use_bias=nblock != total_blocks - 1, device=device, key=generator)
        self.nblock = nblock
        self.bond_input = bond_input

    def _residual(self, x):
        return x.mean(dim=-len(self.conv1.kernel_size) - 1, keepdim=True) if self.bond_input else x

    @property
    def _input_scale(self):
        return math.sqrt(2 if self.nblock == 0 else self.nblock + 1)

    def forward(self, x, *, convolve=None):
        # Apply the same block to all directions in one convolution batch.
        batch_shape = x.shape[:2] if x.ndim == self.conv1.weight.ndim + 1 else None
        if batch_shape is not None:
            x = x.flatten(0, 1)
        y = x / self._input_scale
        if self.nblock > 0:
            y = y.relu()
        residual = self._residual(x)
        if convolve is None:
            out = residual + self.conv2(self.conv1(y).relu())
        else:
            out = convolve(self.conv2, convolve(self.conv1, y, relu=True), residual=residual)
        return out if batch_shape is None else out.unflatten(0, batch_shape)


RES_SUM_SYMMETRIES = ("external", "spin", "a1", "both")


def ResSum(depth, channels, kernel_size, use_sinh=False, trans_symm=None, *, device=None, generator=None,
           ressum_symmetry="external", ressum_symmetry_version=2):
    if is_params_cpl() or depth < 2 or depth % 2:
        raise ValueError("ResSum requires real parameters and positive even depth.")
    if ressum_symmetry not in RES_SUM_SYMMETRIES:
        raise ValueError(f"Invalid ResSum symmetry: {ressum_symmetry}.")
    if ressum_symmetry_version not in (1, 2):
        raise ValueError(f"Invalid ResNet symmetry version: {ressum_symmetry_version}.")
    if ressum_symmetry != "external":
        from ._symmetric_res_sum import symmetric_res_sum

        net = symmetric_res_sum(depth, channels, kernel_size, use_sinh, trans_symm,
                                ressum_symmetry, device, generator, version=ressum_symmetry_version)
        net.config = dict(depth=depth, channels=channels, kernel_size=kernel_size,
                          use_sinh=use_sinh, ressum_symmetry=ressum_symmetry)
        if ressum_symmetry_version == 2:
            net.config["ressum_symmetry_version"] = ressum_symmetry_version
        if device is not None:
            net.to(device)
        return net
    lattice = get_lattice()
    blocks = [
        ResBlock(lattice, channels, kernel_size, i, depth // 2, device=device, generator=generator)
        for i in range(depth // 2)
    ]
    layers = [ReshapeConv(), *blocks, Scale(1 / math.sqrt(len(blocks)))]
    if is_default_cpl():
        if channels % 2:
            raise ValueError("Complex ResSum requires an even number of channels.")
        layers.append(Lambda(lambda x: pair_cpl(x, dim=-(lattice.dim + 1))))
    layers.append(SinhShift() if use_sinh else Exp())
    if trans_symm is not Identity():
        layers.append(ConvSymmetrize(trans_symm))
    net = Sequential(layers)
    net.config = dict(depth=depth, channels=channels, kernel_size=kernel_size, use_sinh=use_sinh)
    if device is not None:
        net.to(device)
    return net
