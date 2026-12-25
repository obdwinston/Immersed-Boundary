import math

import torch


class Eel:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.k = torch.tensor([0, 0, 1], dtype=torch.float64, device=device)
        n_sections = round(cfg.eel_length / cfg.h) + 1
        self.s = cfg.eel_length / (n_sections - 1) * torch.arange(n_sections).to(self.k)
        self.section, self.n, self.z = self.set_up_sections()
        self.steering = 0.0, 0.0, 0.0
        self.on_midline = ((self.n == 0) & (self.z == 0)).flatten()

        heading = math.radians(cfg.heading)
        self.heading = compute_direction(self.k.new_tensor(heading))
        self.theta = heading - math.pi
        self.x_c = 0 * self.k
        head = self.k.new_tensor([cfg.head_x, cfg.head_y, cfg.nz // 2 * cfg.h])
        self.x_c = head - self.compute_midline(0)[0]

    def set_up_sections(self):
        cfg, s = self.cfg, self.s[:, None, None] / self.cfg.eel_length
        half_width = compute_half_thickness(s, cfg.width) + 1e-9 * cfg.h
        half_height = compute_half_thickness(s, cfg.height) + 1e-9 * cfg.h
        n, z = self.compute_offsets(cfg.width), self.compute_offsets(cfg.height)
        inside = (n[:, None] / half_width) ** 2 + (z / half_height) ** 2 <= 1
        section, i, j = inside.nonzero(as_tuple=True)
        return section, n[i, None], z[j, None]

    def compute_offsets(self, size):
        reach = int(size / 2 / self.cfg.h) + 1
        return self.cfg.h * torch.arange(-reach, reach + 1).to(self.k)

    def compute_curvature(self, t):
        cfg, s = self.cfg, self.s / self.cfg.eel_length
        t_r = min(1, abs(cfg.freq) * t / cfg.ramp_beats) if cfg.ramp_beats > 0 else 1
        ramp = compute_smooth_step(t_r)
        A = cfg.curv_head + (cfg.curv_tail - cfg.curv_head) * s
        phase = 2 * math.pi * (cfg.waves * s - cfg.freq * t) + math.radians(cfg.phase0)
        kappa_0 = self.compute_steering(t)
        return ramp * A * torch.sin(phase) + kappa_0

    def compute_steering(self, t):
        start, before, after = self.steering
        blend = compute_smooth_step(min(1, abs(self.cfg.freq) * (t - start)))
        return before + blend * (after - before)

    def steer_course(self, t, beta):
        kappa_0 = self.cfg.steer_gain * math.radians(beta)
        self.steering = t, self.compute_steering(t), kappa_0

    def compute_shape(self, t):
        psi = self.integrate(compute_midpoints(self.compute_curvature(t)))
        m = self.integrate(compute_direction(compute_midpoints(psi)))
        across = compute_direction(psi + math.pi / 2)
        r_d = m[self.section] + self.n * across[self.section] + self.z * self.k
        return r_d - r_d.mean(0)

    def compute_shape_rate(self, t):
        eps = 0.25 * self.cfg.dt
        return (self.compute_shape(t + eps) - self.compute_shape(t - eps)) / (2 * eps)

    def integrate(self, f):
        ds = self.s[1] - self.s[0]
        return torch.cat((torch.zeros_like(f[:1]), ds * torch.cumsum(f, 0)))

    def compute_rotation(self):
        c, s = math.cos(self.theta), math.sin(self.theta)
        return self.k.new_tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def compute_midline(self, t):
        return (
            self.x_c
            + self.compute_shape(t)[self.on_midline] @ self.compute_rotation().T
        )


def compute_half_thickness(s, size):
    return 0.5 * size * torch.sqrt(s) * (1 - s) / (math.sqrt(1 / 3) * 2 / 3)


def compute_smooth_step(fraction):
    return fraction**2 * (3 - 2 * fraction)


def compute_direction(angle):
    zero = torch.zeros_like(angle)
    return torch.stack((torch.cos(angle), torch.sin(angle), zero), dim=-1)


def compute_midpoints(f):
    return 0.5 * (f[:-1] + f[1:])
