import math

import torch

from solver.profiles import compute_curvature_amplitude, compute_half_thickness

STEER_LIMIT = 45
TIMES_PER_BEAT = 64


class Eel:
    def __init__(self, cfg, device, dtype):
        self.cfg = cfg
        self.k = torch.tensor([0, 0, 1], dtype=dtype, device=device)
        n_sections = round(cfg.eel_length / cfg.h_p) + 1
        self.s = cfg.eel_length / (n_sections - 1) * torch.arange(n_sections).double()
        self.section, self.n, self.z = self.set_up_sections()
        self.share = self.section.bincount().cpu().double() / len(self.section)
        self.steering = 0.0, 0.0, 0.0

        heading = math.radians(cfg.heading)
        self.heading = compute_direction(self.s.new_tensor(heading))
        self.theta = heading - math.pi
        self.x_c = self.s.new_zeros(3)
        head = self.s.new_tensor([cfg.head_x, cfg.head_y, cfg.nz // 2 * cfg.h])
        self.x_c = head - self.compute_midline(0)[0]

    def set_up_sections(self):
        cfg, s = self.cfg, self.s[:, None, None] / self.cfg.eel_length
        half_width = compute_half_thickness(s, cfg.width) + 1e-9 * cfg.h_p
        half_height = compute_half_thickness(s, cfg.height) + 1e-9 * cfg.h_p
        n, z = self.compute_offsets(cfg.width), self.compute_offsets(cfg.height)
        inside = (n[:, None] / half_width) ** 2 + (z / half_height) ** 2 <= 1
        section, i, j = inside.nonzero(as_tuple=True)
        return section.to(self.k.device), n[i, None].to(self.k), z[j, None].to(self.k)

    def compute_offsets(self, size):
        reach = int(size / 2 / self.cfg.h_p) + 1
        return self.cfg.h_p * torch.arange(-reach, reach + 1).double()

    def compute_curvature(self, t):
        cfg, s = self.cfg, self.s / self.cfg.eel_length
        t_r = min(1, abs(cfg.freq) * t / cfg.ramp_beats) if cfg.ramp_beats > 0 else 1
        ramp = compute_smooth_step(t_r)
        A = compute_curvature_amplitude(cfg, s)
        phase = 2 * math.pi * (cfg.waves * s - cfg.freq * t) + math.radians(cfg.phase0)
        kappa_0 = self.compute_steering(t)
        return ramp * A * torch.sin(phase) + kappa_0

    def compute_steering(self, t):
        start, kappa_s, target = self.steering
        t_s = min(1, abs(self.cfg.freq) * (t - start))
        return kappa_s + compute_smooth_step(t_s) * (target - kappa_s)

    def steer_course(self, t, beta):
        beta = max(-STEER_LIMIT, min(STEER_LIMIT, beta))
        target = self.cfg.steer_gain * math.radians(beta)
        self.steering = t, self.compute_steering(t), target

    def compute_sections(self, t):
        psi = self.integrate_from_head(compute_midpoints(self.compute_curvature(t)))
        m = self.integrate_from_head(compute_direction(compute_midpoints(psi)))
        across = compute_direction(psi + math.pi / 2)
        return torch.stack((m - self.share @ m, across))

    def compute_shape(self, t):
        return self.place_points(self.compute_sections(t)) + self.z * self.k

    def compute_shape_rate(self, t):
        return self.place_points(self.compute_section_rates(t, 0.25 * self.cfg.dt))

    def compute_section_rates(self, t, eps):
        after, before = self.compute_sections(t + eps), self.compute_sections(t - eps)
        return (after - before) / (2 * eps)

    def compute_top_speed(self):
        beat = 1 / abs(self.cfg.freq)
        ramp = self.cfg.ramp_beats * beat
        fractions = torch.arange(TIMES_PER_BEAT) / TIMES_PER_BEAT
        times = torch.cat((ramp * fractions, ramp + beat * fractions)).tolist()
        return max(self.compute_midline_speed(t, 1e-4 * beat) for t in times)

    def compute_midline_speed(self, t, eps):
        (m, _), (m_d, _) = self.compute_sections(t), self.compute_section_rates(t, eps)
        spin = self.share @ (m[:, 0] * m_d[:, 1] - m[:, 1] * m_d[:, 0])
        omega_d = spin / (self.share @ (m**2).sum(1))
        u_d = m_d - omega_d * torch.stack((-m[:, 1], m[:, 0], 0 * m[:, 2]), dim=1)
        return (u_d @ self.compute_rotation().T).abs().sum(1).max().item()

    def place_points(self, sections):
        m, across = sections.to(self.k.dtype).to(self.k.device)
        return m[self.section] + self.n * across[self.section]

    def integrate_from_head(self, f):
        ds = self.s[1] - self.s[0]
        return torch.cat((torch.zeros_like(f[:1]), ds * torch.cumsum(f, 0)))

    def compute_rotation(self):
        c, s = math.cos(self.theta), math.sin(self.theta)
        return self.s.new_tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def compute_midline(self, t):
        m, _ = self.compute_sections(t)
        return self.x_c + m @ self.compute_rotation().T

    def compute_extent(self, times):
        x = torch.cat([self.compute_midline(t) for t in times])
        width, height = self.cfg.width, self.cfg.height
        half_size = x.new_tensor([width, width, height]) / 2
        return x.amin(0) - half_size, x.amax(0) + half_size


def compute_smooth_step(fraction):
    return fraction**2 * (3 - 2 * fraction)


def compute_direction(angle):
    zero = torch.zeros_like(angle)
    return torch.stack((torch.cos(angle), torch.sin(angle), zero), dim=-1)


def compute_midpoints(f):
    return 0.5 * (f[:-1] + f[1:])
