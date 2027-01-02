GHOSTS = 3


class Box:
    def __init__(self, n, h, ratio, first, plane, field, parent=0):
        self.n, self.h, self.ratio = n, h, ratio
        self.is_base, self.parent = first is None, parent
        self.first = first or (0, 0, 0)
        self.top = None if plane is None else plane - self.first[0]
        self.mirrored = self.top == n[0]
        self.ghosts = 0 if n[0] == 1 else GHOSTS, GHOSTS, GHOSTS
        self.shape = tuple(m + 2 * g for m, g in zip(n, self.ghosts))
        self.dims = 2 if n[0] == 1 else 3
        self.field = field

    def find_interior(self, a, face_axis=None):
        slots = [
            slice(g, g + m + is_face_along(dim, face_axis))
            for dim, (m, g) in enumerate(zip(self.n, self.ghosts))
        ]
        return a[tuple(slots)]

    def find_nodes(self, a):
        slots = [slice(g, g + m + (g > 0)) for m, g in zip(self.n, self.ghosts)]
        return a[tuple(slots)]

    def find_outside(self, face_axis=None):
        outside = self.numbers >= 0
        self.find_interior(outside, face_axis).fill_(False)
        if self.mirrored:
            outside[self.n[0] + GHOSTS :] = False
        return outside

    def fill_periodic(self, a, is_w=False):
        for dim in range(1 if self.mirrored or self.n[0] == 1 else 0, 3):
            n = self.n[dim]
            a.narrow(dim, 0, GHOSTS).copy_(a.narrow(dim, n, GHOSTS))
            a.narrow(dim, n + GHOSTS, GHOSTS).copy_(a.narrow(dim, GHOSTS, GHOSTS))
        if not self.mirrored:
            return
        top = self.n[0] + GHOSTS
        if is_w:
            a[top] = a[GHOSTS] = 0
            a[top + 1 :] = -a[top + 1 - GHOSTS : top].flip(0)
            a[:GHOSTS] = -a[GHOSTS + 1 : 2 * GHOSTS + 1].flip(0)
        else:
            a[top:] = a[top - GHOSTS : top].flip(0)
            a[:GHOSTS] = a[GHOSTS : 2 * GHOSTS].flip(0)


def is_face_along(dim, face_axis):
    return face_axis is not None and dim == 2 - face_axis
