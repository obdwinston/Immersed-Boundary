import math

import torch

from solver.operators import ODD_IN_Z


class Stencil:
    def __init__(self, fluid, x_p):
        cfg, field = fluid.cfg, fluid.u[0]
        x, y, z = x_p.T
        ix, wx = find_grid_points(x, cfg.nx, cfg, field)
        iy, wy = find_grid_points(y, cfg.ny, cfg, field)
        iz, wz = find_grid_points(z, cfg.nz, cfg, field)
        past_mirror = iz >= cfg.planes
        iz = torch.where(past_mirror, cfg.nz - iz, iz)
        self.index = (iz[:, None, None] * cfg.ny + iy[:, None]) * cfg.nx + ix
        self.weights = wz[:, None, None] * wy[:, None] * wx
        self.mirror_sign = torch.where(past_mirror, -1.0, 1.0)[:, None, None]
        self.fluid, self.x_p = fluid, x_p

    def interpolate_velocity(self):
        u_p = torch.zeros_like(self.x_p)
        for i, field in enumerate(self.fluid.u):
            values = self.weights * field.take(self.index)
            if ODD_IN_Z[i]:
                values = values * self.mirror_sign
            u_p[:, i] = values.sum((0, 1, 2)).to(u_p.device)
        return u_p

    def spread_forces(self, f_p):
        stored = self.weights * (self.mirror_sign > 0)
        f = [torch.zeros_like(field) for field in self.fluid.u]
        for i, field in enumerate(f):
            field.put_(self.index, stored * f_p[:, i].to(stored), accumulate=True)
        return f


def find_grid_points(x, n, cfg, field):
    if n == 1:
        weights = torch.ones(1, len(x))
        index = torch.zeros(1, len(x), dtype=torch.long)
    else:
        cell = torch.floor(x / cfg.h)
        weights = KERNELS[cfg.kernel](x / cfg.h - cell)
        reach = cfg.kernel // 2
        offsets = torch.arange(1 - reach, 1 + reach, device=x.device)[:, None]
        index = (cell.long() + offsets) % n
    return index.to(field.device), weights.to(field)


def compute_four_point_kernel(r):
    root = torch.sqrt(1 + 4 * r * (1 - r))
    left, right = 3 - 2 * r, 1 + 2 * r
    return torch.stack((left - root, left + root, right + root, right - root)) / 8


def compute_six_point_kernel(r):
    K = 59 / 60 - math.sqrt(29) / 20
    beta = 9 / 4 - 3 / 2 * (K + r**2) + (22 / 3 - 7 * K) * r - 7 / 3 * r**3
    gamma = (161 / 36 - 59 / 6 * K + 5 * K**2) / 8 * r**2
    gamma += (5 * K - 109 / 24) / 12 * r**4 + 5 / 72 * r**6
    last = (torch.sqrt(beta**2 - 112 * gamma) - beta) / 56
    even = (K + r**2) / 8
    slope = (3 * K - 1) * r / 12 + r**3 / 12
    steep = (4 - 3 * K) * r / 6 - r**3 / 6
    return torch.stack(
        (
            last - 1 / 16 + even - slope,
            -3 * last + 1 / 4 - steep,
            2 * last + 5 / 8 - 2 * even,
            2 * last + 1 / 4 + steep,
            -3 * last - 1 / 16 + even + slope,
            last,
        )
    )


KERNELS = {4: compute_four_point_kernel, 6: compute_six_point_kernel}
