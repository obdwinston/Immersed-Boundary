import math

import torch

from solver.operators import ODD_IN_Z


class Stencil:
    def __init__(self, cfg, fluid, x_c, r):
        (ix, wx), (iy, wy), (iz, wz) = (
            find_grid_points(cfg, x_c[axis].item(), r[:, axis], n)
            for axis, n in enumerate((cfg.nx, cfg.ny, cfg.nz))
        )
        past_mirror = iz >= cfg.planes
        iz = torch.where(past_mirror, cfg.nz - iz, iz)
        self.index = (iz[:, None, None] * cfg.ny + iy[:, None]) * cfg.nx + ix
        self.weights = wz[:, None, None] * wy[:, None] * wx
        self.mirror_sign = torch.where(past_mirror, -1.0, 1.0)[:, None, None]
        self.fluid, self.r = fluid, r

    def interpolate_velocity(self):
        u_p = torch.zeros_like(self.r)
        for i, field in enumerate(self.fluid.u):
            values = self.weights * field.take(self.index)
            if ODD_IN_Z[i]:
                values = values * self.mirror_sign
            u_p[:, i] = values.sum((0, 1, 2))
        return u_p

    def spread_forces(self, f_p):
        stored = self.weights * (self.mirror_sign > 0)
        f = [torch.zeros_like(field) for field in self.fluid.u]
        for i, field in enumerate(f):
            field.put_(self.index, stored * f_p[:, i], accumulate=True)
        return f


def find_grid_points(cfg, centre, r, n):
    if n == 1:
        weights = torch.ones_like(r)[None]
        return weights.long() * 0, weights
    first = math.floor(centre / cfg.h)
    x = r / cfg.h + (centre / cfg.h - first)
    cell = torch.floor(x)
    reach = cfg.kernel // 2
    offsets = torch.arange(1 - reach, 1 + reach, device=r.device)[:, None]
    return (first + cell.long() + offsets) % n, KERNELS[cfg.kernel](x - cell)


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


class StaggeredStencil:
    def __init__(self, cfg, box, x_c, r):
        self.box = box
        centre = x_c / box.h - x_c.new_tensor(box.first[::-1])
        self.x = (r / box.h + centre.to(r.dtype).to(r.device)).T.flip(0)
        self.reach = cfg.kernel // 2
        self.kernel = KERNELS[cfg.kernel]
        tables = [
            [self.find_slots(dim, is_face) for is_face in (False, True)]
            for dim in range(3)
        ]
        self.parts = [self.build_part(tables, i) for i in range(len(box.u))]

    def find_slots(self, dim, is_face):
        if self.box.n[dim] == 1:
            weights = torch.ones_like(self.x[:1])
            return weights.long() * 0, weights
        x = self.x[dim] - (0 if is_face else 0.5)
        cell = torch.floor(x)
        offsets = torch.arange(1 - self.reach, 1 + self.reach, device=x.device)
        slots = cell.long() + offsets[:, None] + self.box.ghosts[dim]
        return slots, self.kernel(x - cell)

    def build_part(self, tables, component):
        (iz, wz), (iy, wy), (ix, wx) = (
            tables[dim][dim == 2 - component] for dim in range(3)
        )
        stored = torch.ones_like(wz)
        sign = 1
        if self.box.mirrored:
            is_w = component == 2
            top = self.box.n[0] + self.box.ghosts[0] + is_w
            past = iz >= top
            iz = torch.where(past, 2 * top - 1 - is_w - iz, iz)
            stored = stored.masked_fill(past, 0)
            sign = 2 * stored - 1 if is_w else 1
        _, ny, nx = self.box.shape
        index = (iz[:, None, None] * ny + iy[:, None]) * nx + ix
        plane = wy[:, None] * wx
        weights = (wz * sign)[:, None, None] * plane
        return index, weights, (wz * stored)[:, None, None] * plane

    def interpolate_velocity(self):
        u_p = torch.zeros_like(self.x)
        for i, (field, (index, weights, _)) in enumerate(zip(self.box.u, self.parts)):
            u_p[i] = (weights * field.take(index)).sum((0, 1, 2))
        return u_p.T

    def spread_forces(self, f_p):
        f = [self.box.make_field() for _ in self.box.u]
        for field, (index, _, weights), f_i in zip(f, self.parts, f_p.T):
            field.put_(index, weights * f_i, accumulate=True)
        return f
