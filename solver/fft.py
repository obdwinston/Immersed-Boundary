import torch

ODD_IN_Z = (False, False, True)


def apply_fft(a, symmetric, odd=False):
    if not symmetric:
        return torch.fft.rfftn(a, norm="forward")
    a_hat = apply_mirror_fft(a, odd, norm="forward")
    a_hat = torch.fft.rfft2(a_hat, norm="forward")
    return 1j * a_hat if odd else a_hat


def apply_inverse_fft(a_hat, shape, symmetric, odd=False):
    if not symmetric:
        return torch.fft.irfftn(a_hat, s=shape, norm="forward")
    a_hat = -1j * a_hat if odd else a_hat
    a_hat = torch.fft.irfft2(a_hat, s=shape[1:], norm="forward")
    return apply_mirror_fft(a_hat, odd, norm="backward")


def apply_mirror_fft(a, odd, norm):
    mirror = a[1:-1].flip(0)
    whole = torch.cat((a, -mirror if odd else mirror))
    a_hat = torch.fft.rfft(whole, dim=0, norm=norm)
    return a_hat.imag if odd else a_hat.real
