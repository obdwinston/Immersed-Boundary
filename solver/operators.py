from functools import cache, wraps

import torch

ODD_IN_Z = (False, False, True)


def merge_operations(function):
    @cache
    def compile_function():
        return torch.compile(function)

    @wraps(function)
    def run_function(*args):
        return compile_function()(*args) if is_on_gpu(args) else function(*args)

    return run_function


def is_on_gpu(args):
    fields = next(arg for arg in args if isinstance(arg, (list, torch.Tensor)))
    return fields[0].device.type != "cpu"


@merge_operations
def add_advection(cfg, u, v, dt, half_nu_dt):
    neighbours = [find_neighbours(cfg, v_i, odd) for v_i, odd in zip(v, ODD_IN_Z)]
    result = []
    for i, u_i in enumerate(u):
        adv = 0
        for j, v_j in enumerate(v):
            v_i_after, v_i_before = neighbours[i][j]
            v_j_after, v_j_before = neighbours[j][j]
            adv = adv + v_i_after * (v_j + v_j_after) - v_i_before * (v_j + v_j_before)
        total = u_i - dt / (4 * cfg.h) * adv
        if half_nu_dt:
            pairs = find_neighbours(cfg, u_i, ODD_IN_Z[i])
            neighbour_sum = sum(after + before for after, before in pairs)
            total = total + half_nu_dt / cfg.h**2 * (neighbour_sum - 6 * u_i)
        result.append(total)
    return result


@merge_operations
def add_force(cfg, u, f, p):
    return [
        u_i + cfg.dt / cfg.rho * (f_i - compute_derivative(cfg, p, axis))
        for axis, (u_i, f_i) in enumerate(zip(u, f))
    ]


@merge_operations
def project_velocity(cfg, u_hat, gradient_hat, inverse_div_grad_hat, viscosity_hat):
    flux = sum(g[..., None] * u_i for g, u_i in zip(gradient_hat, u_hat))
    phi = inverse_div_grad_hat[..., None] * multiply_by_i(flux)
    i_phi = multiply_by_i(phi)
    u_hat = [
        (u_i - g[..., None] * i_phi) / viscosity_hat[..., None]
        for g, u_i in zip(gradient_hat, u_hat)
    ]
    return u_hat, phi / (cfg.dt / cfg.rho)


def multiply_by_i(pairs):
    return torch.stack((-pairs[..., 1], pairs[..., 0]), -1)


@merge_operations
def compute_divergence(cfg, f):
    return sum(
        compute_derivative(cfg, f_i, axis, ODD_IN_Z[axis]) for axis, f_i in enumerate(f)
    )


def compute_derivative(cfg, a, axis, odd=False):
    after, before = find_neighbours(cfg, a, odd)[axis]
    return (after - before) / (2 * cfg.h)


def find_neighbours(cfg, a, odd):
    x = torch.roll(a, -1, 2), torch.roll(a, 1, 2)
    y = torch.roll(a, -1, 1), torch.roll(a, 1, 1)
    if cfg.symmetric:
        sign = -1 if odd else 1
        z = torch.cat((a[1:], sign * a[-2:-1])), torch.cat((sign * a[1:2], a[:-1]))
    else:
        z = torch.roll(a, -1, 0), torch.roll(a, 1, 0)
    return x, y, z
