from functools import cache, wraps

import torch

ODD_IN_Z = (False, False, True)


def merge_operations(function):
    @cache
    def compile_function():
        return torch.compile(function)

    @wraps(function)
    def run(fields, *args):
        on_cpu = fields[0].device.type == "cpu"
        run_function = function if on_cpu else compile_function()
        return run_function(fields, *args)

    return run


@merge_operations
def add_mirror_image(a, odd):
    mirror = a[1:-1].flip(0)
    return torch.cat((a, -mirror if odd else mirror))


@merge_operations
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


@merge_operations
def add_force(u, f, p, dt_over_rho, h, symmetric):
    return [
        u_i + dt_over_rho * (f_i - compute_derivative(p, i, False, h, symmetric))
        for i, (u_i, f_i) in enumerate(zip(u, f))
    ]


@merge_operations
def project(
    u_hat, gradient_hat, inverse_div_grad_hat, laplacian_hat, half_nu_dt, dt_over_rho
):
    flux = sum(g[..., None] * u_i for g, u_i in zip(gradient_hat, u_hat))
    phi = inverse_div_grad_hat[..., None] * multiply_by_i(flux)
    i_phi = multiply_by_i(phi)
    viscosity = (1 - half_nu_dt * laplacian_hat)[..., None]
    u_hat = [
        (u_i - g[..., None] * i_phi) / viscosity for g, u_i in zip(gradient_hat, u_hat)
    ]
    return u_hat, phi / dt_over_rho


def multiply_by_i(pairs):
    return torch.stack((-pairs[..., 1], pairs[..., 0]), -1)


@merge_operations
def compute_divergence(f, h, symmetric):
    return sum(
        compute_derivative(f_i, i, ODD_IN_Z[i], h, symmetric) for i, f_i in enumerate(f)
    )


def compute_derivative(a, axis, odd, h, symmetric):
    after, before = find_neighbours(a, odd, symmetric)[axis]
    return (after - before) / (2 * h)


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
