import torch

from solver.box import Box
from solver.fluid import Fluid
from solver.placement import compute_margin, compute_reach, plan_boxes
from solver.poisson import BoxPoisson, PeriodicPoisson
from solver.staggered import (
    add_momentum,
    average_neighbours,
    compute_divergence,
    compute_node_q,
    compute_node_vorticity,
    find_inner_nodes,
    subtract_ghosts,
    subtract_gradient,
)
from solver.stencil import StaggeredStencil
from solver.transfer import Transfer, copy_overlap

CYCLES = 2


class RefinedFluid(Fluid):
    def __init__(self, cfg, device, dtype):
        self.cfg = cfg
        self.field = torch.zeros((), device=device, dtype=dtype)
        self.margin = compute_margin(cfg)
        nz = cfg.nz // 2 if cfg.symmetric else cfg.nz
        base = Box(
            (nz, cfg.ny, cfg.nx),
            cfg.h,
            cfg.ratio,
            None,
            cfg.symmetric,
            self.field,
        )
        self.boxes = [base]
        self.solvers = [PeriodicPoisson(base)]
        self.phi = [base.phi]
        self.transfers = []

    def follow_eel(self, t, eel):
        if len(self.boxes) > 1:
            low, high = eel.compute_extent([t])
            clearance = self.boxes[-1].compute_clearance(low.tolist(), high.tolist())
            if clearance > self.margin / 2:
                return
        old = self.boxes[1:]
        places = plan_boxes(self.cfg, *compute_reach(self.cfg, t, eel), old)
        self.boxes, self.transfers = self.boxes[:1], []
        for level, (first, n) in enumerate(places):
            self.add_box(first, n)
            self.transfers[-1].fill_everything()
            if old:
                copy_overlap(old[level], self.boxes[-1])
        self.phi = self.phi[:1] + [box.phi for box in self.boxes[1:]]
        self.fill_ghosts()

    def add_box(self, first, n):
        cfg, level = self.cfg, len(self.boxes)
        h, ratio = cfg.h / cfg.ratio**level, cfg.ratio
        box = Box(n, h, ratio, first, cfg.symmetric, self.field)
        self.transfers.append(Transfer(self.boxes[-1], box))
        self.boxes.append(box)
        if level == len(self.solvers):
            self.solvers.append(BoxPoisson(box))
        elif self.solvers[level].n != box.n:
            self.solvers[level] = BoxPoisson(box)

    def copy_state(self):
        return {"boxes": [(box.n, box.first, box.u) for box in self.boxes]}

    def restore_state(self, contents):
        self.boxes, self.transfers = self.boxes[:1], []
        for level, (n, first, u) in enumerate(contents["boxes"]):
            if level > 0:
                self.add_box(first, n)
            self.boxes[level].u = [u_i.to(self.field) for u_i in u]

    def fill_ghosts(self):
        self.fill_periodic_ghosts()
        for transfer in self.transfers:
            transfer.fill_velocity()

    def fill_periodic_ghosts(self):
        for i, u_i in enumerate(self.boxes[0].u):
            self.boxes[0].fill_periodic(u_i, i == 2)

    def build_stencil(self, x_c, r):
        return StaggeredStencil(self.cfg, self.boxes[-1], x_c, r)

    def advance_fluid(self):
        dt = self.cfg.dt
        before = [box.u for box in self.boxes]
        self.advance_velocity(before, before, 0.5 * dt)
        self.project_velocity(1)
        self.fill_ghosts()
        half = [box.u for box in self.boxes]
        self.advance_velocity(before, half, dt)
        self.phi = self.project_velocity()

    def advance_velocity(self, start, v, dt):
        nu = self.cfg.mu / self.cfg.rho
        for box, u_s, v_b in zip(self.boxes, start, v):
            scales = dt / box.h, nu * dt / box.h**2
            dt_h, nu_dt_hh = map(self.field.new_tensor, scales)
            box.u = add_momentum(self.cfg, u_s, v_b, dt_h, nu_dt_hh)
            if box.mirrored:
                box.fill_top(box.u[2], is_w=True)
        self.restrict_velocity()

    def restrict_velocity(self):
        for transfer in reversed(self.transfers):
            transfer.restrict_velocity()
        self.fill_periodic_ghosts()

    def project_velocity(self, cycles=CYCLES):
        phi = [0] * len(self.boxes)
        for _ in range(cycles):
            for level, (box, solver) in enumerate(zip(self.boxes, self.solvers)):
                rhs = box.find_interior(compute_divergence(box.u, box.h))
                box.phi = box.make_field()
                if level > 0:
                    self.transfers[level - 1].fill_phi()
                    subtract_ghosts(box, rhs)
                box.find_interior(box.phi).copy_(solver.solve(rhs))
                if level > 0:
                    box.fill_top(box.phi)
                else:
                    box.fill_periodic(box.phi)
                box.u = subtract_gradient(box.u, box.phi, box.h)
                phi[level] = phi[level] + box.phi
            self.restrict_velocity()
        return phi

    def apply_force(self, f):
        box = self.boxes[-1]
        scale = self.cfg.dt / self.cfg.rho
        box.u = [u_i + scale * f_i for u_i, f_i in zip(box.u, f)]
        self.restrict_velocity()
        self.phi = [a + b for a, b in zip(self.phi, self.project_velocity())]
        self.fill_ghosts()

    @property
    def u(self):
        return [self.average_to_nodes(u_i, i) for i, u_i in enumerate(self.boxes[0].u)]

    def compute_pressure(self):
        return self.cfg.rho / self.cfg.dt * self.average_to_nodes(self.phi[0])

    def average_to_nodes(self, a, face_axis=None):
        ghosts = self.boxes[0].ghosts
        a = average_neighbours(a, ghosts, face_axis)
        return a[tuple(slice(g, g + m) for g, m in zip(ghosts, self.cfg.shape))]

    def find_box_slots(self):
        return [(box.first, box.n) for box in self.boxes[1:]]

    def compute_box_vorticity(self):
        return [compute_node_vorticity(box) for box in self.boxes[1:]]

    def compute_box_q(self):
        return [compute_node_q(box) for box in self.boxes[1:]]

    def compute_box_velocity(self, i):
        return [average_box(box, box.u[i], i) for box in self.boxes[1:]]

    def compute_box_pressure(self):
        scale = self.cfg.rho / self.cfg.dt
        pairs = zip(self.boxes[1:], self.phi[1:])
        return [scale * average_box(box, phi) for box, phi in pairs]

    def compute_top_speed(self):
        return max(
            sum(box.find_interior(u_i).abs() for u_i in box.u).max().item()
            for box in self.boxes
        )


def average_box(box, a, face_axis=None):
    return find_inner_nodes(box, average_neighbours(a, box.ghosts, face_axis))
