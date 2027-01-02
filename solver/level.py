import math

import torch

from solver.transfer import Copies, Interpolation, Mirror, Restriction


class Level:
    def __init__(self, boxes, coarser=None):
        self.boxes, self.coarser = boxes, coarser
        self.sizes = [math.prod(box.shape) for box in boxes]
        self.phi = boxes[0].field.new_zeros(sum(self.sizes))
        self.u = [torch.zeros_like(self.phi) for _ in range(boxes[0].dims)]
        numbers = torch.arange(len(self.phi), device=self.phi.device)
        for box, part in zip(boxes, self.find_views(numbers)):
            box.numbers, box.start = part, int(part[0, 0, 0])
        self.share_velocity()
        self.share_phi()
        if coarser:
            self.set_up_transfers()

    def set_up_transfers(self):
        boxes, coarse = self.boxes, self.coarser.boxes
        axes = range(len(self.u))
        self.copies = [Copies(boxes, boxes, i) for i in axes]
        self.mirrors = [Mirror(boxes, i) for i in axes]
        self.restrictions = [Restriction(boxes, coarse, i) for i in axes]
        self.interpolations = []
        for i, copies in enumerate(self.copies):
            pairs = zip(boxes, self.find_free_nodes(copies))
            masks = [box.find_outside(i) & is_free for box, is_free in pairs]
            self.interpolations.append(Interpolation(boxes, coarse, masks, i))
        masks = [box.find_outside() for box in boxes]
        self.phi_interpolation = Interpolation(boxes, coarse, masks)
        self.phi_mirror = Mirror(boxes)
        for box in boxes:
            others = [other for other in boxes if other is not box]
            box.phi_copies = Copies(others, [box]) if others else None

    def set_velocity(self, parts):
        self.u = [join_parts(part) for part in zip(*parts)]
        self.share_velocity()

    def share_velocity(self):
        views = [self.find_views(u_i) for u_i in self.u]
        for box, *u in zip(self.boxes, *views):
            box.u = u

    def clear_phi(self):
        self.phi = torch.zeros_like(self.phi)
        self.share_phi()

    def share_phi(self):
        for box, phi in zip(self.boxes, self.find_views(self.phi)):
            box.phi = phi

    def find_views(self, a):
        return [
            part.view(box.shape) for box, part in zip(self.boxes, a.split(self.sizes))
        ]

    def find_free_nodes(self, copies):
        is_free = torch.ones_like(self.phi, dtype=torch.bool)
        is_free[copies.target] = False
        return self.find_views(is_free)

    def copy_from(self, old):
        for i, u_i in enumerate(self.u):
            copies = Copies(self.boxes, old.boxes, i)
            masks = self.find_free_nodes(copies)
            interpolation = Interpolation(self.boxes, self.coarser.boxes, masks, i)
            interpolation.apply(self.coarser.u[i], u_i)
            copies.apply(old.u[i], u_i)
        self.fill_ghosts()

    def copy_neighbours(self):
        for u_i, copies in zip(self.u, self.copies):
            copies.apply(u_i, u_i)

    def fill_ghosts(self):
        for u_f, u_c, interpolation in zip(self.u, self.coarser.u, self.interpolations):
            interpolation.apply(u_c, u_f)
        self.copy_neighbours()
        self.fill_top()

    def fill_top(self):
        for u_i, mirror in zip(self.u, self.mirrors):
            mirror.apply(u_i)

    def restrict_velocity(self):
        for u_f, u_c, restriction in zip(self.u, self.coarser.u, self.restrictions):
            restriction.apply(u_f, u_c)


def join_parts(parts):
    if len(parts) == 1:
        return parts[0].flatten()
    return torch.cat([part.flatten() for part in parts])
