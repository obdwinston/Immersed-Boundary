GHOSTS = 3


class Box:
    def __init__(self, n, h, ratio, first, mirrored, field):
        self.n, self.h, self.ratio, self.mirrored = n, h, ratio, mirrored
        self.is_base = first is None
        self.first = first or (0, 0, 0)
        self.ghosts = 0 if n[0] == 1 else GHOSTS, GHOSTS, GHOSTS
        self.shape = tuple(m + 2 * g for m, g in zip(n, self.ghosts))
        self.field = field
        self.u = [self.make_field() for _ in range(2 if n[0] == 1 else 3)]
        self.phi = self.make_field()

    def make_field(self):
        return self.field.new_zeros(self.shape)

    def find_interior(self, a, face_axis=None):
        slots = [
            slice(g, g + m + is_face_along(dim, face_axis))
            for dim, (m, g) in enumerate(zip(self.n, self.ghosts))
        ]
        return a[tuple(slots)]

    def find_half_size(self):
        depth = 1 if self.mirrored else 2
        return [n // (d * self.ratio) for n, d in zip(self.n, (depth, 2, 2))]

    def compute_clearance(self, low, high):
        clearances = []
        for axis in range(2):
            first, n = self.first[2 - axis], self.n[2 - axis]
            clearances += low[axis] - first * self.h, (first + n) * self.h - high[axis]
        return min(clearances)

    def fill_top(self, a, is_w=False):
        if not self.mirrored:
            return
        top = self.n[0] + GHOSTS
        if is_w:
            a[top] = 0
            a[top + 1 :] = -a[top + 1 - GHOSTS : top].flip(0)
        else:
            a[top:] = a[top - GHOSTS : top].flip(0)

    def fill_periodic(self, a, is_w=False):
        for dim in range(1 if self.mirrored or self.n[0] == 1 else 0, 3):
            n = self.n[dim]
            a.narrow(dim, 0, GHOSTS).copy_(a.narrow(dim, n, GHOSTS))
            a.narrow(dim, n + GHOSTS, GHOSTS).copy_(a.narrow(dim, GHOSTS, GHOSTS))
        self.fill_top(a, is_w)
        if not self.mirrored:
            return
        if is_w:
            a[GHOSTS] = 0
            a[:GHOSTS] = -a[GHOSTS + 1 : 2 * GHOSTS + 1].flip(0)
        else:
            a[:GHOSTS] = a[GHOSTS : 2 * GHOSTS].flip(0)


def is_face_along(dim, face_axis):
    return face_axis is not None and dim == 2 - face_axis
