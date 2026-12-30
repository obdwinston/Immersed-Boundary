import torch

from solver.box import is_face_along
from solver.operators import merge_operations


@merge_operations
def add_momentum(cfg, u, v, dt_h, nu_dt_hh):
    result = []
    for i, (u_i, v_i) in enumerate(zip(u, v)):
        flux, diffusion = 0, 0
        for j, v_j in enumerate(v):
            before, after = find_previous(v_i, j), find_next(v_i, j)
            carried_before, carried_after = 0.5 * (before + v_i), 0.5 * (v_i + after)
            if i == j:
                carrier_before, carrier_after = carried_before, carried_after
            else:
                carrier_before = 0.5 * (v_j + find_previous(v_j, i))
                carrier_after = find_next(carrier_before, j)
            if cfg.scheme == "quick":
                row = find_previous(before, j), before, v_i, after, find_second(v_i, j)
                bend_before = compute_upwind_bend(carrier_before, *row[:4])
                bend_after = compute_upwind_bend(carrier_after, *row[1:])
                carried_before = carried_before - bend_before / 8
                carried_after = carried_after - bend_after / 8
            flux = (
                flux + carrier_after * carried_after - carrier_before * carried_before
            )
            diffusion = diffusion + after + before - 2 * v_i
        result.append(u_i - dt_h * flux + nu_dt_hh * diffusion)
    return result


def compute_upwind_bend(carrier, a, b, c, d):
    return torch.where(carrier > 0, a - 2 * b + c, b - 2 * c + d)


def find_second(a, axis):
    dim = 2 - axis
    after = find_next(a, axis)
    index = torch.arange(a.shape[dim], device=a.device)
    is_inside = (index < a.shape[dim] - 2).view(
        [-1 if k == dim else 1 for k in range(3)]
    )
    return torch.where(is_inside, find_next(after, axis), 2 * after - a)


@merge_operations
def compute_divergence(u, h):
    return sum(find_next(u_i, i) - u_i for i, u_i in enumerate(u)) / h


@merge_operations
def subtract_gradient(u, phi, h):
    return [u_i - (phi - find_previous(phi, i)) / h for i, u_i in enumerate(u)]


def subtract_ghosts(box, rhs):
    n, g = box.n, box.ghosts
    inside = [slice(p, p + m) for m, p in zip(n, g)]
    for dim in range(3):
        if g[dim] == 0:
            continue
        ends = [(0, g[dim] - 1)]
        if not (dim == 0 and box.mirrored):
            ends.append((n[dim] - 1, g[dim] + n[dim]))
        for row, ghost in ends:
            index = [*inside[:dim], ghost, *inside[dim + 1 :]]
            rhs.select(dim, row).sub_(box.phi[tuple(index)] / box.h**2)


def average_neighbours(a, ghosts, face_axis=None):
    for dim, g in enumerate(ghosts):
        if g and not is_face_along(dim, face_axis):
            a = 0.5 * (a + torch.roll(a, 1, dim))
    return a


def compute_node_vorticity(box):
    gradient = compute_node_gradient(box)
    return find_inner_nodes(box, gradient[1][0] - gradient[0][1])


def compute_node_q(box):
    gradient = compute_node_gradient(box)
    total = sum(gradient[i][j] * gradient[j][i] for i in range(3) for j in range(3))
    return find_inner_nodes(box, -0.5 * total)


def compute_node_gradient(box):
    u = [average_neighbours(u_i, box.ghosts, i) for i, u_i in enumerate(box.u)]
    return [
        [
            (find_next(u_i, j) - find_previous(u_i, j)) / (2 * box.h)
            for j in range(len(u))
        ]
        for u_i in u
    ]


def find_inner_nodes(box, a):
    edge = box.ratio
    slots = []
    for dim, (n, g) in enumerate(zip(box.n, box.ghosts)):
        if g == 0:
            slots.append(slice(None))
        elif dim == 0 and box.mirrored:
            slots.append(slice(g + edge, g + n + 1))
        else:
            slots.append(slice(g + edge, g + n + 1 - edge))
    return a[tuple(slots)]


def find_next(a, axis):
    return torch.roll(a, -1, 2 - axis)


def find_previous(a, axis):
    return torch.roll(a, 1, 2 - axis)
