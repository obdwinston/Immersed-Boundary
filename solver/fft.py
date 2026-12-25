import torch

from solver.operators import add_mirror_image


def apply_fft(a, symmetric, odd=False):
    if not symmetric:
        return torch.fft.rfftn(a, norm="forward")
    return torch.fft.rfftn(add_mirror_image(a, odd), norm="forward")[: len(a)]


def apply_inverse_fft(a_hat, shape, symmetric, odd=False):
    if not symmetric:
        return torch.fft.irfftn(a_hat, s=shape, norm="forward")
    a_hat = -1j * a_hat if odd else a_hat
    a = torch.fft.irfft2(a_hat, s=shape[1:], norm="forward")
    a_hat = torch.fft.rfft(add_mirror_image(a, odd), dim=0)
    return a_hat.imag.contiguous() if odd else a_hat.real.contiguous()
