import torch

from solver.operators import merge_operations


def apply_fft(cfg, a, odd=False):
    if not cfg.symmetric:
        return torch.fft.rfftn(a, norm="forward")
    return torch.fft.rfftn(add_mirror_image(a, odd), norm="forward")[: cfg.planes]


def apply_inverse_fft(cfg, a_hat, odd=False):
    if not cfg.symmetric:
        return torch.fft.irfftn(a_hat, s=cfg.shape, norm="forward")
    a_hat = -1j * a_hat if odd else a_hat
    a = torch.fft.irfft2(a_hat, s=cfg.shape[1:], norm="forward")
    a_hat = torch.fft.rfft(add_mirror_image(a, odd), dim=0)
    return a_hat.imag.contiguous() if odd else a_hat.real.contiguous()


@merge_operations
def add_mirror_image(a, odd):
    mirror = a[1:-1].flip(0)
    return torch.cat((a, -mirror if odd else mirror))
