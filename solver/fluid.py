import math

import torch

from solver.fft import apply_fft, apply_inverse_fft
from solver.operators import (
    ODD_IN_Z,
    add_advection,
    add_force,
    compute_derivative,
    compute_divergence,
    project,
)


class Fluid:
    def __init__(self, cfg, device, dtype):
        self.cfg = cfg
        self.shape = (cfg.planes, cfg.ny, cfg.nx)
        zeros = torch.zeros(self.shape, device=device, dtype=dtype)
        self.u = [zeros] * (2 if cfg.nz == 1 else 3)
        self.p_hat = apply_fft(zeros, cfg.symmetric)

        kh_x = 2 * math.pi / cfg.nx * torch.arange(cfg.nx // 2 + 1).double()
        kh_y = 2 * math.pi / cfg.ny * torch.arange(cfg.ny).double()[:, None]
        kh_z = 2 * math.pi / cfg.nz * torch.arange(cfg.planes).double()[:, None, None]
        self.gradient_hat = [
            (torch.sin(kh) / cfg.h).to(zeros) for kh in (kh_x, kh_y, kh_z)
        ]
        self.laplacian_hat = sum(
            (-((2 * torch.sin(kh / 2) / cfg.h) ** 2)).to(zeros)
            for kh in (kh_x, kh_y, kh_z)
        )
        div_grad_hat = -sum(g * g for g in self.gradient_hat)
        no_gradient = div_grad_hat > -1e-14 / cfg.h**2
        self.inverse_div_grad_hat = (1 / div_grad_hat).masked_fill(no_gradient, 0)

    def advance_fluid(self):
        dt, h, symmetric = self.cfg.dt, self.cfg.h, self.cfg.symmetric
        half_nu_dt = 0.5 * dt * self.cfg.mu / self.cfg.rho
        u_half = add_advection(self.u, self.u, 0.5 * dt, 0, h, symmetric)
        u_half, _ = self.solve_stokes(u_half, half_nu_dt)
        u = add_advection(self.u, u_half, dt, half_nu_dt, h, symmetric)
        del u_half
        self.u, self.p_hat = self.solve_stokes(u, half_nu_dt)

    def apply_force(self, f):
        h, symmetric = self.cfg.h, self.cfg.symmetric
        divergence_hat = apply_fft(compute_divergence(f, h, symmetric), symmetric)
        p_hat = self.inverse_div_grad_hat * divergence_hat
        self.p_hat = self.p_hat + p_hat
        p = apply_inverse_fft(p_hat, self.shape, symmetric)
        self.u = add_force(self.u, f, p, self.cfg.dt / self.cfg.rho, h, symmetric)

    def solve_stokes(self, u, half_nu_dt):
        symmetric = self.cfg.symmetric
        u_hat = [
            torch.view_as_real(apply_fft(u_i, symmetric, odd))
            for u_i, odd in zip(u, ODD_IN_Z)
        ]
        u_hat, p_hat = project(
            u_hat,
            self.gradient_hat,
            self.inverse_div_grad_hat,
            self.laplacian_hat,
            half_nu_dt,
            self.cfg.dt / self.cfg.rho,
        )
        u = [
            apply_inverse_fft(torch.view_as_complex(u_i), self.shape, symmetric, odd)
            for u_i, odd in zip(u_hat, ODD_IN_Z)
        ]
        return u, torch.view_as_complex(p_hat)

    def compute_velocity_gradient(self, i, axis):
        return compute_derivative(
            self.u[i], axis, ODD_IN_Z[i], self.cfg.h, self.cfg.symmetric
        )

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
