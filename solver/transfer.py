import torch

from solver.box import is_face_along
from solver.operators import merge_operations


class Copies:
    def __init__(self, targets, sources, face_axis=None):
        pairs = [
            find_copies(box, sources, face_axis, k if targets is sources else None)
            for k, box in enumerate(targets)
        ]
        self.target, self.source = (torch.cat(numbers) for numbers in zip(*pairs))

    def apply(self, source, target):
        target[self.target] = source[self.source]

    def add_back(self, a):
        a.index_add_(0, self.source, a[self.target])
        self.apply(a, a)


def find_copies(box, sources, face_axis, own_number):
    source = torch.full_like(box.numbers, -1)
    for k, other in reversed(list(enumerate(sources))):
        slots = find_overlap(other, box, face_axis)
        if slots and k == own_number:
            source[slots[1]] = -1
        elif slots:
            source[slots[1]] = other.numbers[slots[0]]
    is_copied = source >= 0
    return box.numbers[is_copied], source[is_copied]


def find_overlap(source, target, face_axis):
    slots = []
    for dim, g in enumerate(source.ghosts):
        start, shift = target.first[dim] - g, source.first[dim] - g
        low = max(source.first[dim], start)
        high = source.first[dim] + source.n[dim] + is_face_along(dim, face_axis)
        high = min(high, start + target.shape[dim])
        if high <= low:
            return None
        slots.append(
            (slice(low - shift, high - shift), slice(low - start, high - start))
        )
    return tuple(zip(*slots))


class Mirror:
    def __init__(self, boxes, face_axis=None):
        is_w = face_axis == 2
        pairs = [self.find_pairs(box, is_w) for box in boxes if box.mirrored]
        self.is_needed = bool(pairs)
        if pairs:
            self.target, self.source = (torch.cat(numbers) for numbers in zip(*pairs))
            self.sign = -(self.target != self.source).to(boxes[0].field) if is_w else 1

    def find_pairs(self, box, is_w):
        top = box.n[0] + box.ghosts[0]
        above = torch.arange(top, box.shape[0], device=box.numbers.device)
        below = 2 * top - 1 + is_w - above
        return box.numbers[above].flatten(), box.numbers[below].flatten()

    def apply(self, a):
        if self.is_needed:
            a[self.target] = self.sign * a[self.source]


class Interpolation:
    def __init__(self, boxes, coarse, masks, face_axis=None):
        self.target = torch.cat([b.numbers[mask] for b, mask in zip(boxes, masks)])
        self.rows, self.slots, self.weights = [], [], []
        places = [mask.nonzero(as_tuple=True) for mask in masks]
        for dim in range(3):
            is_face = is_face_along(dim, face_axis)
            tables = [
                build_table(box, coarse[box.parent], dim, is_face) for box in boxes
            ]
            rows, start = [], 0
            for box, place in zip(boxes, places):
                rows.append(place[dim] + start)
                start += box.shape[dim]
            slots, weights = (torch.cat(part) for part in zip(*tables))
            self.rows.append(torch.cat(rows))
            self.slots.append(slots.to(self.target.device))
            self.weights.append(weights.to(boxes[0].field))

    def apply(self, coarse, fine):
        fine[self.target] = interpolate(coarse, self.rows, self.slots, self.weights)


@merge_operations
def interpolate(coarse, rows, slots, weights):
    (s_z, s_y, s_x), (w_z, w_y, w_x) = (
        [table[row] for table, row in zip(tables, rows)] for tables in (slots, weights)
    )
    total = 0
    for k in range(4):
        for j in range(4):
            start, weight = s_z[:, k] + s_y[:, j], w_z[:, k] * w_y[:, j]
            row = sum(w_x[:, i] * coarse[start + s_x[:, i]] for i in range(4))
            total = total + weight * row
    return total


def build_table(fine, coarse, dim, is_face):
    _, ny, nx = coarse.shape
    stride = (ny * nx, nx, 1)[dim]
    start = coarse.start if dim == 0 else 0
    if fine.n[dim] == 1:
        weights = torch.tensor([[1, 0, 0, 0]]).double()
        return 0 * weights.long() + start, weights
    x = fine.first[dim] - fine.ghosts[dim] + torch.arange(fine.shape[dim]).double()
    x = x / fine.ratio if is_face else (x + 0.5) / fine.ratio - 0.5
    cell = torch.floor(x)
    weights = compute_cubic_weights(x - cell)
    slots = find_slots(coarse, dim, cell.long()[:, None] + torch.arange(-1, 3))
    inside = (slots >= 0) & (slots < coarse.shape[dim])
    return slots * inside * stride + start, weights * inside


def find_slots(box, dim, index):
    index = index - box.first[dim]
    if box.is_base and (dim > 0 or box.top is None):
        index = index % box.n[dim]
    return index + box.ghosts[dim]


class Restriction:
    def __init__(self, boxes, coarse, face_axis):
        pairs = [find_averages(a, b, face_axis) for a in boxes for b in coarse]
        pairs = [pair for pair in pairs if pair]
        self.target, self.source = (torch.cat(numbers) for numbers in zip(*pairs))

    def apply(self, fine, coarse):
        coarse[self.target] = fine[self.source].mean(1)


def find_averages(fine, coarse, face_axis):
    rows, slots = [], []
    spread = fine.numbers.new_zeros(1)
    device = spread.device
    for dim, (first, n, g) in enumerate(zip(fine.first, fine.n, fine.ghosts)):
        is_face, ratio = is_face_along(dim, face_axis), 1 if n == 1 else fine.ratio
        index = torch.arange(n // ratio + is_face)
        slot = find_slots(coarse, dim, first // ratio + index)
        inside = (slot >= 0) & (slot < coarse.shape[dim])
        rows.append((g + ratio * index[inside]).to(device))
        slots.append(slot[inside].to(device))
        if not is_face:
            stride = (fine.shape[1] * fine.shape[2], fine.shape[2], 1)[dim]
            steps = stride * torch.arange(ratio, device=device)
            spread = (spread[:, None] + steps).flatten()
    if not all(len(row) for row in rows):
        return None
    source = pick_numbers(fine, rows)
    return pick_numbers(coarse, slots), source[:, None] + spread


def pick_numbers(box, slots):
    z, y, x = slots
    return box.numbers[z[:, None, None], y[:, None], x].flatten()


def compute_cubic_weights(r):
    return torch.stack(
        (
            -r * (r - 1) * (r - 2) / 6,
            (r + 1) * (r - 1) * (r - 2) / 2,
            -(r + 1) * r * (r - 2) / 2,
            (r + 1) * r * (r - 1) / 6,
        ),
        -1,
    )
