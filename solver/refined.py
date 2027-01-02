import torch

from solver.box import Box
from solver.fluid import Fluid
from solver.level import Level
from solver.placement import compute_margin, plan_boxes
from solver.poisson import BoxPoisson, PeriodicPoisson
from solver.staggered import (
    add_momentum,
    average_neighbours,
    compute_divergence,
    compute_node_q,
    compute_node_vorticity,
    subtract_ghosts,
    subtract_gradient,
)
from solver.stencil import StaggeredStencil

CYCLES = 2
SWEEPS = 2


class RefinedFluid(Fluid):
    def __init__(self, cfg, device, dtype):
        self.cfg = cfg
        self.field = torch.zeros((), device=device, dtype=dtype)
        self.margin = compute_margin(cfg)
        nz = cfg.nz // 2 if cfg.symmetric else cfg.nz
        n, plane = (nz, cfg.ny, cfg.nx), nz if cfg.symmetric else None
        base = Box(n, cfg.h, cfg.ratio, None, plane, self.field)
        base.solver = PeriodicPoisson(base)
        self.levels = [Level([base])]
        self.phi, self.midline = [self.levels[0].phi], None

    @property
    def boxes(self):
        return [box for level in self.levels for box in level.boxes]

    def follow_eel(self, t, eel):
        midline = eel.compute_midline(t)
        has_boxes = self.midline is not None
        if has_boxes:
            moved = (midline - self.midline).norm(dim=1).max().item()
            if moved < self.margin / 2:
                return
        places = plan_boxes(self.cfg, eel.compute_points(t), has_boxes)
        self.midline = midline
        old, self.levels = self.levels, self.levels[:1]
        solvers = {
            find_key(box): box.solver for level in old[1:] for box in level.boxes
        }
        for number, boxes in enumerate(places, start=1):
            self.add_level(boxes, solvers)
            if has_boxes:
                self.levels[number].copy_from(old[number])
        self.phi = self.phi[:1] + [level.phi for level in self.levels[1:]]

    def add_level(self, places, solvers):
        cfg, number = self.cfg, len(self.levels)
        h, ratio = cfg.h / cfg.ratio**number, cfg.ratio
        plane = cfg.nz // 2 * ratio**number if cfg.symmetric else None
        boxes = []
        for n, first, parent in places:
            box = Box(n, h, ratio, first, plane, self.field, parent)
            key = find_key(box)
            if key not in solvers:
                solvers[key] = BoxPoisson(box)
            box.solver = solvers[key]
            boxes.append(box)
        self.levels.append(Level(boxes, self.levels[-1]))

    def copy_state(self):
        return {
            "u": [level.u for level in self.levels],
            "boxes": [
                [(box.n, box.first, box.parent) for box in level.boxes]
                for level in self.levels[1:]
            ],
            "box_midline": self.midline,
        }

    def restore_state(self, contents):
        self.levels, self.midline = self.levels[:1], contents["box_midline"]
        solvers = {}
        for places in contents["boxes"]:
            self.add_level(places, solvers)
        for level, u in zip(self.levels, contents["u"]):
            level.u = [u_i.to(self.field) for u_i in u]
            level.share_velocity()

    def fill_ghosts(self):
        self.fill_periodic_ghosts()
        for level in self.levels[1:]:
            level.fill_ghosts()

    def fill_periodic_ghosts(self):
        base = self.boxes[0]
        for i, u_i in enumerate(base.u):
            base.fill_periodic(u_i, i == 2)

    def build_stencil(self, x_c, r):
        self.levels[-1].copy_neighbours()
        return StaggeredStencil(self.cfg, self.levels[-1], x_c, r)

    def advance_fluid(self):
        dt = self.cfg.dt
        before = self.list_velocity()
        self.advance_velocity(before, before, 0.5 * dt)
        self.project_velocity(1)
        self.fill_ghosts()
        self.advance_velocity(before, self.list_velocity(), dt)
        self.phi = self.project_velocity()

    def list_velocity(self):
        return [[box.u for box in level.boxes] for level in self.levels]

    def advance_velocity(self, start, v, dt):
        nu = self.cfg.mu / self.cfg.rho
        for level, start_l, v_l in zip(self.levels, start, v):
            h = level.boxes[0].h
            dt_h, nu_dt_hh = map(self.field.new_tensor, (dt / h, nu * dt / h**2))
            u = [
                add_momentum(self.cfg, u_s, v_b, dt_h, nu_dt_hh)
                for u_s, v_b in zip(start_l, v_l)
            ]
            level.set_velocity(u)
        for level in self.levels[1:]:
            level.fill_top()
        self.restrict_velocity()

    def restrict_velocity(self):
        for level in reversed(self.levels[1:]):
            level.restrict_velocity()
        self.fill_periodic_ghosts()

    def project_velocity(self, cycles=CYCLES):
        phi = [0] * len(self.levels)
        for _ in range(cycles):
            for level in self.levels:
                self.solve_pressure(level)
                level.set_velocity(
                    [subtract_gradient(box.u, box.phi, box.h) for box in level.boxes]
                )
            phi = [a + level.phi for a, level in zip(phi, self.levels)]
            self.restrict_velocity()
        return phi

    def solve_pressure(self, level):
        boxes = level.boxes
        rhs = [box.find_interior(compute_divergence(box.u, box.h)) for box in boxes]
        level.clear_phi()
        if level.coarser:
            self.solve_boxes(level, rhs)
        else:
            self.solve_base(*boxes, *rhs)

    def solve_base(self, base, rhs):
        base.find_interior(base.phi).copy_(base.solver.solve(rhs))
        base.fill_periodic(base.phi)

    def solve_boxes(self, level, rhs):
        level.phi_interpolation.apply(level.coarser.phi, level.phi)
        for _ in range(SWEEPS if len(rhs) > 1 else 1):
            for box, rhs_b in zip(level.boxes, rhs):
                phi = box.solver.solve(subtract_ghosts(box, rhs_b.clone()))
                box.find_interior(box.phi).copy_(phi)
                if box.phi_copies:
                    box.phi_copies.apply(level.phi, level.phi)
        level.phi_mirror.apply(level.phi)

    def apply_force(self, f):
        scale, finest = self.cfg.dt / self.cfg.rho, self.levels[-1]
        finest.u = [u_i + scale * f_i for u_i, f_i in zip(finest.u, f)]
        finest.share_velocity()
        self.restrict_velocity()
        self.phi = [a + b for a, b in zip(self.phi, self.project_velocity())]
        self.fill_ghosts()

    @property
    def u(self):
        return [self.average_to_nodes(u_i, i) for i, u_i in enumerate(self.boxes[0].u)]

    def compute_pressure(self):
        phi = self.phi[0].view(self.boxes[0].shape)
        return self.cfg.rho / self.cfg.dt * self.average_to_nodes(phi)

    def average_to_nodes(self, a, face_axis=None):
        ghosts = self.boxes[0].ghosts
        a = average_neighbours(a, ghosts, face_axis)
        return a[tuple(slice(g, g + m) for g, m in zip(ghosts, self.cfg.shape))]

    def list_boxes(self):
        return [
            (number, box.first, box.n)
            for number, level in enumerate(self.levels[1:], start=1)
            for box in level.boxes
        ]

    def compute_box_vorticity(self):
        return [compute_node_vorticity(box) for box in self.boxes[1:]]

    def compute_box_q(self):
        return [compute_node_q(box) for box in self.boxes[1:]]

    def compute_box_velocity(self, i):
        return [average_box(box, box.u[i], i) for box in self.boxes[1:]]

    def compute_box_pressure(self):
        scale = self.cfg.rho / self.cfg.dt
        return [
            scale * average_box(box, phi_b)
            for level, phi in zip(self.levels[1:], self.phi[1:])
            for box, phi_b in zip(level.boxes, level.find_views(phi))
        ]

    def compute_top_speed(self):
        return max(
            sum(box.find_interior(u_i).abs() for u_i in box.u).max().item()
            for box in self.boxes
        )


def find_key(box):
    return box.n, box.mirrored, box.h


def average_box(box, a, face_axis=None):
    return box.find_nodes(average_neighbours(a, box.ghosts, face_axis))
