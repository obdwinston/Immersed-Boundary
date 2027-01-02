import numpy as np

SMALLEST = 2


def group_cells(tags, filling):
    waiting, boxes = [((0, 0, 0), tags.shape)], []
    while waiting:
        box = shrink_box(tags, *waiting.pop())
        if box is None:
            continue
        low, high = box
        part = tags[find_slices(low, high)]
        cut = find_cut(part) if part.mean() < filling else None
        if cut is None:
            boxes.append((low, high))
            continue
        dim, place = cut
        middle_high, middle_low = list(high), list(low)
        middle_high[dim] = middle_low[dim] = low[dim] + place
        waiting += [(low, tuple(middle_high)), (tuple(middle_low), high)]
    return boxes


def shrink_box(tags, low, high):
    part = tags[find_slices(low, high)]
    if not part.any():
        return None
    used = [np.flatnonzero(count_along(part, dim)) for dim in range(3)]
    return (
        tuple(int(a + k[0]) for a, k in zip(low, used)),
        tuple(int(a + k[-1] + 1) for a, k in zip(low, used)),
    )


def find_slices(low, high):
    return tuple(slice(a, b) for a, b in zip(low, high))


def count_along(part, dim):
    return part.sum(tuple(other for other in range(3) if other != dim))


def find_cut(part):
    dims = [dim for dim in np.argsort(part.shape)[::-1] if can_cut(part, dim)]
    counts = {dim: count_along(part, dim).astype(int) for dim in dims}
    for dim in dims:
        n = part.shape[dim]
        empty = np.flatnonzero(counts[dim][SMALLEST : n - SMALLEST + 1] == 0)
        if len(empty):
            return dim, int(empty[np.abs(empty + SMALLEST - n / 2).argmin()]) + SMALLEST
    best, cut = 0, None
    for dim in dims:
        bend = np.diff(counts[dim], 2)
        jump = np.abs(np.diff(bend)) * (np.sign(bend[1:]) != np.sign(bend[:-1]))
        place = np.arange(len(jump)) + 2
        jump[(place < SMALLEST) | (place > part.shape[dim] - SMALLEST)] = 0
        if len(jump) and jump.max() > best:
            best, cut = jump.max(), (dim, int(place[jump.argmax()]))
    if cut is None and dims:
        cut = dims[0], part.shape[dims[0]] // 2
    return cut


def can_cut(part, dim):
    return part.shape[dim] >= 2 * SMALLEST
