import math

import torch

from solver.operators import ODD_IN_Z

GROUP = 2**18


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
    def __init__(self, cfg, level, x_c, r):
        self.level, self.r = level, r
        self.boxes = level.boxes
        owner = find_owners(self.boxes, x_c, r)
        firsts = torch.tensor([box.first for box in self.boxes]).double()
        shifts = (x_c.flip(0) / self.boxes[0].h - firsts).to(r)
        self.x = (r.flip(1) / self.boxes[0].h + shifts[owner]).T
        rows = [
            (box.start, *box.shape[1:], (box.top or 0) + box.ghosts[0])
            for box in self.boxes
        ]
        table = torch.tensor(rows, device=r.device)
        self.table = table[owner].T
        self.groups = [slice(k, k + GROUP) for k in range(0, len(r), GROUP)]
        self.reach = cfg.kernel // 2
        self.kernel = KERNELS[cfg.kernel]

    def find_slots(self, x, dim, is_face):
        if self.boxes[0].n[dim] == 1:
            weights = torch.ones_like(x[:1])
            return weights.long() * 0, weights
        x = x[dim] - (0 if is_face else 0.5)
        cell = torch.floor(x)
        offsets = torch.arange(1 - self.reach, 1 + self.reach, device=x.device)
        slots = cell.long() + offsets[:, None] + self.boxes[0].ghosts[dim]
        return slots, self.kernel(x - cell)

    def find_part(self, group, component, is_stored=False):
        x, (start, ny, nx, top) = self.x[:, group], self.table[:, group]
        (iz, wz), (iy, wy), (ix, wx) = (
            self.find_slots(x, dim, dim == 2 - component) for dim in range(3)
        )
        if self.boxes[0].top is not None:
            is_w = int(component == 2)
            top = top + is_w
            past = iz >= top
            iz = torch.where(past, 2 * top - 1 - is_w - iz, iz)
            if is_stored:
                wz = wz.masked_fill(past, 0)
            elif is_w:
                wz = torch.where(past, -wz, wz)
        index = (iz[:, None, None] * ny + iy[:, None]) * nx + ix + start
        index = index.clamp(max=len(self.level.phi) - 1)
        return index, wz[:, None, None] * wy[:, None] * wx

    def interpolate_velocity(self):
        u_p = torch.zeros_like(self.r)
        for i, field in enumerate(self.level.u):
            for group in self.groups:
                index, weights = self.find_part(group, i)
                u_p[group, i] = (weights * field.take(index)).sum((0, 1, 2))
        return u_p

    def spread_forces(self, f_p):
        f = [torch.zeros_like(u_i) for u_i in self.level.u]
        for i, (field, copies) in enumerate(zip(f, self.level.copies)):
            for group in self.groups:
                index, weights = self.find_part(group, i, is_stored=True)
                field.put_(index, weights * f_p[group, i], accumulate=True)
            copies.add_back(field)
        return f


def find_owners(boxes, x_c, r):
    first = torch.tensor(boxes[0].first).double()
    x = r.flip(1) / boxes[0].h + (x_c.flip(0) / boxes[0].h - first).to(r)
    if boxes[0].top is not None:
        top = boxes[0].top
        x[:, 0] = torch.minimum(x[:, 0], 2 * top - x[:, 0]).clamp(max=top - 0.5)
    if boxes[0].n[0] == 1:
        x[:, 0] = 0
    owner = torch.zeros(len(r), dtype=torch.long, device=r.device)
    for k, box in enumerate(boxes):
        low = x.new_tensor([a - b for a, b in zip(box.first, boxes[0].first)])
        inside = (x >= low) & (x < low + x.new_tensor(box.n))
        owner = torch.where(inside.all(1), k, owner)
    return owner
