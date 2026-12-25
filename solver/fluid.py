import math

import torch
from torch.nn.functional import pad

from solver.fft import ODD_IN_Z, apply_fft, apply_inverse_fft


class Fluid:
    def __init__(self, cfg, device, dtype):
        self.cfg = cfg
        self.planes = cfg.nz // 2 + 1 if cfg.symmetric else cfg.nz
        self.shape = (self.planes, cfg.ny, cfg.nx)
        zeros = torch.zeros(self.shape, device=device, dtype=dtype)
        self.u = [zeros] * (2 if cfg.nz == 1 else 3)
        self.p_hat = apply_fft(zeros, cfg.symmetric)

        kh_x = 2 * math.pi / cfg.nx * torch.arange(cfg.nx // 2 + 1).double()
        kh_y = 2 * math.pi / cfg.ny * torch.arange(cfg.ny).double()[:, None]
        kh_z = 2 * math.pi / cfg.nz * torch.arange(self.planes).double()[:, None, None]
        self.gradient_hat = [
            (1j * torch.sin(kh) / cfg.h).to(self.p_hat) for kh in (kh_x, kh_y, kh_z)
        ]
        self.laplacian_hat = sum(
            (-((2 * torch.sin(kh / 2) / cfg.h) ** 2)).to(zeros)
            for kh in (kh_x, kh_y, kh_z)
        )
        div_grad_hat = sum((g * g).real for g in self.gradient_hat)
        no_gradient = div_grad_hat > -1e-14 / cfg.h**2
        self.inverse_div_grad_hat = (1 / div_grad_hat).masked_fill(no_gradient, 0)

    def advance_fluid(self):
        dt, half_nu_dt = self.cfg.dt, 0.5 * self.cfg.dt * self.cfg.mu / self.cfg.rho
        adv = self.compute_advection(self.compute_half_way_velocity(half_nu_dt))
        for i, odd in enumerate(ODD_IN_Z[: len(self.u)]):
            self.u[i] = (
                self.u[i]
                - dt * adv[i]
                + half_nu_dt * self.compute_laplacian(self.u[i], odd)
            )
        del adv
        self.p_hat = self.solve_stokes(self.u, half_nu_dt)

    def compute_half_way_velocity(self, half_nu_dt):
        adv = self.compute_advection(self.u)
        u_half = [u_i - 0.5 * self.cfg.dt * adv_i for u_i, adv_i in zip(self.u, adv)]
        del adv
        self.solve_stokes(u_half, half_nu_dt)
        return u_half

    def apply_force(self, f):
        divergence = sum(
            self.compute_derivative(f_i, i, ODD_IN_Z[i]) for i, f_i in enumerate(f)
        )
        p_hat = self.inverse_div_grad_hat * apply_fft(divergence, self.cfg.symmetric)
        self.p_hat = self.p_hat + p_hat
        p = apply_inverse_fft(p_hat, self.shape, self.cfg.symmetric)
        for i, f_i in enumerate(f):
            net_force = f_i - self.compute_derivative(p, i)
            self.u[i] = self.u[i] + self.cfg.dt / self.cfg.rho * net_force

    def solve_stokes(self, u, half_nu_dt):
        dt, rho, symmetric = self.cfg.dt, self.cfg.rho, self.cfg.symmetric
        u_hat = u
        for i in range(len(u)):
            u_hat[i] = apply_fft(u[i], symmetric, ODD_IN_Z[i])
        divergence_hat = sum(
            g * u_hat_i for g, u_hat_i in zip(self.gradient_hat, u_hat)
        )
        p_hat = rho / dt * self.inverse_div_grad_hat * divergence_hat
        del divergence_hat
        damping = 1 / (1 - half_nu_dt * self.laplacian_hat)
        for i, g in enumerate(self.gradient_hat[: len(u)]):
            u_hat_i = damping * (u_hat[i] - dt / rho * g * p_hat)
            u[i] = apply_inverse_fft(u_hat_i, self.shape, symmetric, ODD_IN_Z[i])
        return p_hat

    def compute_advection(self, u):
        sides = [self.find_neighbours(u_i, odd) for u_i, odd in zip(u, ODD_IN_Z)]
        adv = [torch.zeros_like(u_i) for u_i in u]
        scale = 1 / (4 * self.cfg.h)
        for axis, carrier in enumerate(u):
            carrier_after, carrier_before = sides[axis][axis]
            flow_after, flow_before = carrier + carrier_after, carrier + carrier_before
            for adv_i, carried in zip(adv, sides):
                after, before = carried[axis]
                adv_i.addcmul_(after, flow_after, value=scale)
                adv_i.addcmul_(before, flow_before, value=-scale)
        return adv

    def compute_laplacian(self, a, odd):
        total = -6 * a
        for after, before in self.find_neighbours(a, odd):
            total += after
            total += before
        return total / self.cfg.h**2

    def compute_velocity_gradient(self, component, axis):
        return self.compute_derivative(self.u[component], axis, ODD_IN_Z[component])

    def compute_derivative(self, a, axis, odd=False):
        after, before = self.find_neighbours(a, odd)[axis]
        return (after - before) / (2 * self.cfg.h)

    def compute_vorticity(self):
        return self.compute_velocity_gradient(1, 0) - self.compute_velocity_gradient(
            0, 1
        )

    def compute_q(self):
        return -0.5 * sum(
            self.compute_velocity_gradient(i, j) * self.compute_velocity_gradient(j, i)
            for i in range(3)
            for j in range(3)
        )

    def compute_pressure(self):
        return apply_inverse_fft(self.p_hat, self.shape, self.cfg.symmetric)

    def find_neighbours(self, a, odd):
        padded = pad(a[None], (1,) * 6, mode="circular")[0]
        if self.cfg.symmetric:
            sign = -1 if odd else 1
            padded[0, 1:-1, 1:-1] = sign * a[1]
            padded[-1, 1:-1, 1:-1] = sign * a[-2]
        here, after, before = slice(1, -1), slice(2, None), slice(None, -2)
        return (
            (padded[here, here, after], padded[here, here, before]),
            (padded[here, after, here], padded[here, before, here]),
            (padded[after, here, here], padded[before, here, here]),
        )
