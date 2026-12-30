import math

import torch

from solver.fft import apply_fft, apply_inverse_fft
from solver.operators import (
    ODD_IN_Z,
    add_advection,
    add_force,
    compute_derivative,
    compute_divergence,
    project_velocity,
)
from solver.stencil import Stencil


class Fluid:
    def __init__(self, cfg, device, dtype):
        self.cfg = cfg
        zeros = torch.zeros(cfg.shape, device=device, dtype=dtype)
        self.u = [zeros] * (2 if cfg.nz == 1 else 3)
        self.p_hat = apply_fft(cfg, zeros)

        kh_x = 2 * math.pi / cfg.nx * torch.arange(cfg.nx // 2 + 1).double()
        kh_y = 2 * math.pi / cfg.ny * torch.arange(cfg.ny).double()[:, None]
        kh_z = 2 * math.pi / cfg.nz * torch.arange(cfg.planes).double()[:, None, None]
        self.gradient_hat = [
            (torch.sin(kh) / cfg.h).to(zeros) for kh in (kh_x, kh_y, kh_z)
        ]
        laplacian_hat = sum(
            (-((2 * torch.sin(kh / 2) / cfg.h) ** 2)).to(zeros)
            for kh in (kh_x, kh_y, kh_z)
        )
        self.half_nu_dt = 0.5 * cfg.dt * cfg.mu / cfg.rho
        self.viscosity_hat = 1 - self.half_nu_dt * laplacian_hat

        div_grad_hat = -sum(g * g for g in self.gradient_hat)
        no_gradient = div_grad_hat > -1e-14 / cfg.h**2
        self.inverse_div_grad_hat = (1 / div_grad_hat).masked_fill(no_gradient, 0)

    def follow_eel(self, t, eel):
        pass

    def advance_fluid(self):
        cfg = self.cfg
        u_half = add_advection(cfg, self.u, self.u, 0.5 * cfg.dt, 0)
        u_half, _ = self.solve_stokes(u_half)
        u = add_advection(cfg, self.u, u_half, cfg.dt, self.half_nu_dt)
        del u_half
        self.u, self.p_hat = self.solve_stokes(u)

    def solve_stokes(self, u):
        u_hat = [
            torch.view_as_real(apply_fft(self.cfg, u_i, odd))
            for u_i, odd in zip(u, ODD_IN_Z)
        ]
        u_hat, p_hat = project_velocity(
            self.cfg,
            u_hat,
            self.gradient_hat,
            self.inverse_div_grad_hat,
            self.viscosity_hat,
        )
        u = [
            apply_inverse_fft(self.cfg, torch.view_as_complex(u_i), odd)
            for u_i, odd in zip(u_hat, ODD_IN_Z)
        ]
        return u, torch.view_as_complex(p_hat)

    def apply_force(self, f):
        divergence_hat = apply_fft(self.cfg, compute_divergence(self.cfg, f))
        p_hat = self.inverse_div_grad_hat * divergence_hat
        self.p_hat = self.p_hat + p_hat
        p = apply_inverse_fft(self.cfg, p_hat)
        self.u = add_force(self.cfg, self.u, f, p)

    def build_stencil(self, x_c, r):
        return Stencil(self.cfg, self, x_c, r)

    def copy_state(self):
        return {"u": [u_i.clone() for u_i in self.u]}

    def restore_state(self, contents):
        self.u = [field.to(u_i) for field, u_i in zip(contents["u"], self.u)]

    def compute_top_speed(self):
        return sum(u_i.abs() for u_i in self.u).max().item()

    def compute_velocity_gradient(self, i, axis):
        return compute_derivative(self.cfg, self.u[i], axis, ODD_IN_Z[i])

    def compute_vorticity(self):
        dv_dx = self.compute_velocity_gradient(1, 0)
        du_dy = self.compute_velocity_gradient(0, 1)
        return dv_dx - du_dy

    def compute_q(self):
        return -0.5 * sum(
            self.compute_velocity_gradient(i, j) * self.compute_velocity_gradient(j, i)
            for i in range(3)
            for j in range(3)
        )

    def find_box_slots(self):
        return []

    def compute_box_vorticity(self):
        return []

    def compute_box_q(self):
        return []

    def compute_box_velocity(self, i):
        return []

    def compute_box_pressure(self):
        return []

    def compute_pressure(self):
        return apply_inverse_fft(self.cfg, self.p_hat)
