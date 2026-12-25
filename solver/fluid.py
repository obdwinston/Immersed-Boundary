import math

import torch

from solver.fft import ODD_IN_Z, apply_fft, apply_inverse_fft, merge_operations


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
        dt, half_nu_dt = self.cfg.dt, 0.5 * self.cfg.dt * self.cfg.mu / self.cfg.rho
        half = self.solve_stokes(
            self.merge(add_advection)(
                self.u, self.u, 0.5 * dt, 0, self.cfg.h, self.cfg.symmetric
            ),
            half_nu_dt,
        )[0]
        u = self.merge(add_advection)(
            self.u, half, dt, half_nu_dt, self.cfg.h, self.cfg.symmetric
        )
        del half
        self.u, self.p_hat = self.solve_stokes(u, half_nu_dt)

    def merge(self, function):
        return merge_operations(self.u[0])(function)

    def apply_force(self, f):
        h, symmetric = self.cfg.h, self.cfg.symmetric
        divergence = self.merge(compute_divergence)(f, h, symmetric)
        p_hat = self.inverse_div_grad_hat * apply_fft(divergence, symmetric)
        self.p_hat = self.p_hat + p_hat
        p = apply_inverse_fft(p_hat, self.shape, symmetric)
        self.u = self.merge(add_force)(
            self.u, f, p, self.cfg.dt / self.cfg.rho, h, symmetric
        )

    def solve_stokes(self, u, half_nu_dt):
        dt, rho, symmetric = self.cfg.dt, self.cfg.rho, self.cfg.symmetric
        u_hat = [
            torch.view_as_real(apply_fft(u_i, symmetric, odd))
            for u_i, odd in zip(u, ODD_IN_Z)
        ]
        u_hat, p_hat = self.merge(project)(
            u_hat,
            self.gradient_hat,
            self.inverse_div_grad_hat,
            self.laplacian_hat,
            half_nu_dt,
            dt / rho,
        )
        u = [
            apply_inverse_fft(torch.view_as_complex(u_i), self.shape, symmetric, odd)
            for u_i, odd in zip(u_hat, ODD_IN_Z)
        ]
        return u, torch.view_as_complex(p_hat)

    def compute_velocity_gradient(self, component, axis):
        return self.compute_derivative(self.u[component], axis, ODD_IN_Z[component])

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

    def compute_derivative(self, a, axis, odd=False):
        return compute_derivative(a, axis, odd, self.cfg.h, self.cfg.symmetric)


def find_neighbours(a, odd, symmetric):
    if symmetric:
        sign = -1 if odd else 1
        z = torch.cat((a[1:], sign * a[-2:-1])), torch.cat((sign * a[1:2], a[:-1]))
    else:
        z = torch.roll(a, -1, 0), torch.roll(a, 1, 0)
    return (
        (torch.roll(a, -1, 2), torch.roll(a, 1, 2)),
        (torch.roll(a, -1, 1), torch.roll(a, 1, 1)),
        z,
    )


def compute_derivative(a, axis, odd, h, symmetric):
    after, before = find_neighbours(a, odd, symmetric)[axis]
    return (after - before) / (2 * h)


def add_advection(u, carrier, dt, half_nu_dt, h, symmetric):
    sides = [find_neighbours(c, odd, symmetric) for c, odd in zip(carrier, ODD_IN_Z)]
    result = []
    for u_i, sides_i, odd in zip(u, sides, ODD_IN_Z):
        adv = 0
        for axis, c in enumerate(carrier):
            c_after, c_before = sides[axis][axis]
            after, before = sides_i[axis]
            adv = adv + after * (c + c_after) - before * (c + c_before)
        total = u_i - dt / (4 * h) * adv
        if half_nu_dt:
            near = sum(a + b for a, b in find_neighbours(u_i, odd, symmetric))
            total = total + half_nu_dt / h**2 * (near - 6 * u_i)
        result.append(total)
    return result


def compute_divergence(f, h, symmetric):
    return sum(
        compute_derivative(f_i, i, ODD_IN_Z[i], h, symmetric) for i, f_i in enumerate(f)
    )


def add_force(u, f, p, scale, h, symmetric):
    return [
        u_i + scale * (f_i - compute_derivative(p, i, False, h, symmetric))
        for i, (u_i, f_i) in enumerate(zip(u, f))
    ]


def project(
    u_hat, gradient_hat, inverse_div_grad_hat, laplacian_hat, half_nu_dt, scale
):
    flux = sum(g[..., None] * u_i for g, u_i in zip(gradient_hat, u_hat))
    divergence = torch.stack((-flux[..., 1], flux[..., 0]), -1)
    phi = inverse_div_grad_hat[..., None] * divergence
    turned = torch.stack((-phi[..., 1], phi[..., 0]), -1)
    damping = (1 / (1 - half_nu_dt * laplacian_hat))[..., None]
    u_hat = [
        damping * (u_i - g[..., None] * turned) for g, u_i in zip(gradient_hat, u_hat)
    ]
    return u_hat, phi / scale
