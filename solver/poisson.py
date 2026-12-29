import math

import torch


class PeriodicPoisson:
    def __init__(self, box):
        nz, ny, nx = box.n
        end = "mirror" if box.mirrored or nz == 1 else "periodic"
        self.z, k_z = compute_modes(nz, box.h, end, end, box.field)
        k_y = compute_periodic_eigenvalues(torch.arange(ny), ny, box.h)
        k_x = compute_periodic_eigenvalues(torch.arange(nx // 2 + 1), nx, box.h)
        total = k_z[:, None, None] + k_y[:, None] + k_x
        no_gradient = total > -1e-10 / box.h**2
        self.inverse = (1 / total).masked_fill(no_gradient, 0).to(box.field)

    def solve(self, rhs):
        a = torch.fft.rfft2(multiply_axis(rhs, self.z.T, 0))
        a = torch.fft.irfft2(a * self.inverse, s=rhs.shape[1:])
        return multiply_axis(a, self.z, 0)


class BoxPoisson:
    def __init__(self, box):
        nz, ny, nx = box.n
        self.n = box.n
        low = "mirror" if nz == 1 else "fixed"
        high = "mirror" if box.mirrored or nz == 1 else "fixed"
        self.z, k_z = compute_modes(nz, box.h, low, high, box.field)
        self.y, k_y = compute_modes(ny, box.h, "fixed", "fixed", box.field)
        self.x, k_x = compute_modes(nx, box.h, "fixed", "fixed", box.field)
        self.inverse = (1 / (k_z[:, None, None] + k_y[:, None] + k_x)).to(box.field)

    def solve(self, rhs):
        modes = self.z, self.y, self.x
        for dim, q in enumerate(modes):
            rhs = multiply_axis(rhs, q.T, dim)
        rhs = rhs * self.inverse
        for dim, q in enumerate(modes):
            rhs = multiply_axis(rhs, q, dim)
        return rhs


def compute_periodic_eigenvalues(k, n, h):
    return -((2 * torch.sin(math.pi * k.double() / n) / h) ** 2)


def compute_modes(n, h, low, high, field):
    A = -2 * torch.eye(n).double()
    A += torch.diag(torch.ones(n - 1), 1) + torch.diag(torch.ones(n - 1), -1)
    if low == "periodic":
        A[0, -1] += 1
        A[-1, 0] += 1
    A[0, 0] += low == "mirror"
    A[-1, -1] += high == "mirror"
    k, q = torch.linalg.eigh(A / h**2)
    return q.to(field), k


def multiply_axis(a, w, dim):
    if dim == 2:
        return a @ w.T
    if dim == 1:
        return w @ a
    return (w @ a.flatten(1)).unflatten(1, a.shape[1:])
