import torch


def advance_step(cfg, t, fluid, eel):
    fluid.advance_fluid()

    k = eel.k
    R = eel.compute_rotation().to(k.dtype).to(k.device)
    r = eel.compute_shape(t) @ R.T

    u_d = eel.compute_shape_rate(t) @ R.T
    J = (compute_cross(k, r) ** 2).sum()
    omega_d = k * compute_cross(r, u_d).sum(0) / J
    u_d = u_d - compute_cross(omega_d, r)

    stencil = fluid.build_stencil(eel.x_c, r)
    u_p = stencil.interpolate_velocity()

    u_c = (1 - k) * (u_p - u_d).mean(0)
    omega_b = k * compute_cross(r, u_p - u_d).sum(0) / J
    if cfg.tethered:
        u_c, omega_b = 0 * u_c, 0 * omega_b

    u_b = u_c + compute_cross(omega_b, r) + u_d
    f_p = cfg.rho / cfg.dt * (u_b - u_p)

    f = stencil.spread_forces(f_p)

    fluid.apply_force(f)

    eel.x_c = eel.x_c + cfg.dt * u_c.cpu()
    eel.theta = eel.theta + cfg.dt * (k @ (omega_b - omega_d)).item()

    force = cfg.dV * f_p.sum(0)
    torque = cfg.dV * compute_cross(r, f_p).sum(0)
    return force.cpu().double(), torque.cpu().double()


def compute_cross(a, b):
    return torch.linalg.cross(a.expand_as(b), b)
