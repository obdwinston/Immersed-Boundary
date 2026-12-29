import torch

from solver.box import is_face_along


class Transfer:
    def __init__(self, coarse, fine):
        self.coarse, self.fine = coarse, fine
        self.tables = [
            [self.build_table(dim, is_face) for is_face in (False, True)]
            for dim in range(3)
        ]
        self.velocity_edges = [self.find_edges(i) for i in range(len(fine.u))]
        self.phi_edges = self.find_edges(None)

    def build_table(self, dim, is_face):
        fine, count = self.fine, self.fine.shape[dim]
        if fine.n[dim] == 1:
            weights = fine.field.new_tensor([[1, 0, 0, 0]])
            return weights.long() * 0, weights
        x = fine.first[dim] - fine.ghosts[dim] + torch.arange(count).double()
        x = x / fine.ratio if is_face else (x + 0.5) / fine.ratio - 0.5
        cell = torch.floor(x)
        weights = compute_cubic_weights(x - cell)
        slots = cell.long()[:, None] + torch.arange(-1, 3)
        slots = self.find_coarse_slots(dim, slots)
        inside = (slots >= 0) & (slots < self.coarse.shape[dim])
        slots, weights = slots * inside, weights * inside
        return slots.to(fine.field.device), weights.to(fine.field)

    def find_coarse_slots(self, dim, index):
        index = index - self.coarse.first[dim]
        if self.coarse.is_whole and dim > 0:
            index = index % self.coarse.n[dim]
        return index + self.coarse.ghosts[dim]

    def find_edges(self, face_axis):
        fine, whole, ends = self.fine, [], []
        for dim, (n, g) in enumerate(zip(fine.n, fine.ghosts)):
            if g == 0:
                whole.append(slice(0, n))
                continue
            low, high = g - 1, n + g + is_face_along(dim, face_axis)
            ends.append((dim, low))
            if dim == 0 and fine.mirrored:
                whole.append(slice(low, n + g))
            else:
                whole.append(slice(low, high + 1))
                ends.append((dim, high))
        return [(*whole[:dim], slice(k, k + 1), *whole[dim + 1 :]) for dim, k in ends]

    def fill_velocity(self):
        for i, (u_c, u_f) in enumerate(zip(self.coarse.u, self.fine.u)):
            for part in self.velocity_edges[i]:
                self.interpolate(u_c, u_f, part, i)
            self.fine.fill_top(u_f, i == 2)

    def fill_phi(self):
        for part in self.phi_edges:
            self.interpolate(self.coarse.phi, self.fine.phi, part)

    def fill_everything(self):
        everything = tuple(slice(0, n) for n in self.fine.shape)
        for i, (u_c, u_f) in enumerate(zip(self.coarse.u, self.fine.u)):
            self.interpolate(u_c, u_f, everything, i)
            self.fine.fill_top(u_f, i == 2)

    def interpolate(self, coarse, fine, part, face_axis=None):
        a = coarse
        for dim in sorted(range(3), key=lambda dim: part[dim].stop - part[dim].start):
            slots, weights = self.tables[dim][is_face_along(dim, face_axis)]
            shape = [-1 if d == dim else 1 for d in range(3)]
            a = sum(
                a.index_select(dim, slots[part[dim], k])
                * weights[part[dim], k].view(shape)
                for k in range(4)
            )
        fine[part] = a

    def restrict_velocity(self):
        for i, (u_c, u_f) in enumerate(zip(self.coarse.u, self.fine.u)):
            self.restrict(u_c, u_f, i)

    def restrict(self, coarse, fine, face_axis=None):
        ratio = self.fine.ratio
        a = self.fine.find_interior(fine, face_axis)
        for dim in range(3):
            before = (slice(None),) * dim
            if is_face_along(dim, face_axis):
                a = a[(*before, slice(None, None, ratio))]
            elif a.shape[dim] > 1:
                parts = [a[(*before, slice(k, None, ratio))] for k in range(ratio)]
                a = sum(parts) / ratio
        slots = [
            self.find_coarse_slots(dim, first // ratio + torch.arange(count))
            for dim, (first, count) in enumerate(zip(self.fine.first, a.shape))
        ]
        if all(s[-1] - s[0] == len(s) - 1 for s in slots):
            coarse[tuple(slice(int(s[0]), int(s[-1]) + 1) for s in slots)] = a
        else:
            z, y, x = (s.to(a.device) for s in slots)
            coarse[z[:, None, None], y[:, None], x] = a


def compute_cubic_weights(r):
    return torch.stack(
        (
            -r * (r - 1) * (r - 2) / 6,
            (r + 1) * (r - 1) * (r - 2) / 2,
            -(r + 1) * r * (r - 2) / 2,
            (r + 1) * r * (r - 1) / 6,
        ),
        1,
    )


def copy_overlap(old, new):
    for i, (a, b) in enumerate(zip(old.u, new.u)):
        source, target = [], []
        for dim, g in enumerate(old.ghosts):
            low = max(old.first[dim], new.first[dim])
            high = min(box.first[dim] + box.n[dim] for box in (old, new))
            high += is_face_along(dim, i)
            if high <= low:
                return
            source.append(slice(low - old.first[dim] + g, high - old.first[dim] + g))
            target.append(slice(low - new.first[dim] + g, high - new.first[dim] + g))
        b[tuple(target)] = a[tuple(source)]
