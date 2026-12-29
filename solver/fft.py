import math
from functools import cache

import torch

from solver.poisson import multiply_axis


def apply_fft(cfg, a, odd=False):
    if not cfg.symmetric:
        return torch.fft.rfftn(a, norm="forward")
    waves = compute_waves(cfg.planes, odd, a.dtype, a.device) / (2 * cfg.planes - 2)
    a_hat = torch.fft.rfft2(multiply_axis(a, waves, 0), norm="forward")
    return -1j * a_hat if odd else a_hat


def apply_inverse_fft(cfg, a_hat, odd=False):
    if not cfg.symmetric:
        return torch.fft.irfftn(a_hat, s=cfg.shape, norm="forward")
    a_hat = 1j * a_hat if odd else a_hat
    a = torch.fft.irfft2(a_hat, s=cfg.shape[1:], norm="forward")
    return multiply_axis(a, compute_waves(cfg.planes, odd, a.dtype, a.device), 0)


@cache
def compute_waves(planes, odd, dtype, device):
    index = torch.arange(planes).double()
    angles = math.pi / (planes - 1) * torch.outer(index, index)
    if odd:
        waves = 2 * torch.sin(angles)
    else:
        waves = 2 * torch.cos(angles)
        waves[:, [0, -1]] /= 2
    return waves.to(dtype).to(device)
