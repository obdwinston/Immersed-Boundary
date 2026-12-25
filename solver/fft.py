import torch

ODD_IN_Z = (False, False, True)


def apply_fft(a, symmetric, odd=False):
    if not symmetric:
        return torch.fft.rfftn(a, norm="forward")
    whole = merge_operations(a)(add_mirror_image)(a, odd)
    return torch.fft.rfftn(whole, norm="forward")[: len(a)]


def apply_inverse_fft(a_hat, shape, symmetric, odd=False):
    if not symmetric:
        return torch.fft.irfftn(a_hat, s=shape, norm="forward")
    a_hat = -1j * a_hat if odd else a_hat
    a = torch.fft.irfft2(a_hat, s=shape[1:], norm="forward")
    whole = merge_operations(a)(add_mirror_image)(a, odd)
    a_hat = torch.fft.rfft(whole, dim=0)
    return a_hat.imag.contiguous() if odd else a_hat.real.contiguous()


def add_mirror_image(a, odd):
    mirror = a[1:-1].flip(0)
    return torch.cat((a, -mirror if odd else mirror))


compiled = {}


def merge_operations(a):
    def merge(function):
        if a.device.type == "cpu":
            return function
        if function not in compiled:
            compiled[function] = torch.compile(function)
        return compiled[function]

    return merge
