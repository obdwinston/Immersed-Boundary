import json
from types import SimpleNamespace

import numpy as np

from solver.config import OutputPaths


FINEST_LAYERS = 64


class Results:
    def __init__(self, folder, field):
        paths = OutputPaths(folder)
        self.cfg = cfg = read_settings(paths.settings)
        self.h = cfg.lx / cfg.nx
        self.h_p = self.h / cfg.ratio**cfg.levels
        self.box = np.array([cfg.nx, cfg.ny, cfg.nz]) * self.h

        self.frames = paths.frames
        self.numbers = sorted(path.stem[4:] for path in self.frames.glob("eel_*.npz"))
        if not self.numbers:
            raise SystemExit(f"There are no frames in {self.frames}/ yet")
        eel = [np.load(self.frames / f"eel_{number}.npz") for number in self.numbers]
        self.t = np.array([frame["t"] for frame in eel])
        self.midline = np.array([frame["midline"][:, :2] for frame in eel])
        self.x_c = np.array([frame["x_c"][:2] for frame in eel])
        self.boxes = [frame["boxes"] if cfg.levels else [] for frame in eel]
        self.distance = self.compute_distance(paths.beats)

        self.field = field
        self.volumes = {}
        if field != "none":
            self.read_volumes(field)
        self.has_vortices = cfg.nz > 1 and cfg.save_vorticity
        if self.has_vortices:
            self.vortex_level = find_vortex_level(cfg)
            self.nz_v = cfg.nz * cfg.ratio**self.vortex_level
            self.h_v = self.h / cfg.ratio**self.vortex_level
            self.read_volumes("q")
            self.read_volumes("vorticity")

    def __len__(self):
        return len(self.numbers)

    def compute_distance(self, path):
        beats = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
        before = beats[beats[:, 0] <= self.t[0] * abs(self.cfg.freq), 1:3]
        steps = np.diff(np.concatenate((before, self.x_c)), axis=0)
        return np.cumsum(np.hypot(*steps.T))[len(before) - 1 :]

    def count_cells(self):
        cfg = self.cfg
        volume = cfg.nx * cfg.ny * cfg.nz * cfg.ratio ** (3 * find_vortex_level(cfg))
        return volume + cfg.nx * cfg.ny * cfg.ratio ** (2 * cfg.levels)

    def read_volumes(self, name):
        if not (self.frames / f"{name}_{self.numbers[0]}.npy").exists():
            raise SystemExit(
                f"This run did not save the {name}: "
                f"set save_{name} = true, or use --field none"
            )
        self.volumes[name] = [
            [
                np.load(self.frames / f"{part}_{number}.npy", mmap_mode="r")
                for number in self.numbers
            ]
            for part in [name, *(f"{name}_{k + 1}" for k in range(self.cfg.levels))]
            if (self.frames / f"{part}_{self.numbers[0]}.npy").exists()
        ]

    def compute_background_slice(self, i):
        if self.field == "pressure":
            return self.compute_slice("pressure", i, smooth_field)
        return self.compute_slice(self.field, i)

    def compute_slice(self, name, i, prepare=np.asarray):
        coarse, *fine = (volumes[i] for volumes in self.volumes[name])
        middle, ratio = self.cfg.nz // 2, self.cfg.ratio
        field = prepare(coarse[middle])[None]
        for level in range(1, self.cfg.levels + 1):
            field = increase_resolution(field, ratio, axes=(1, 2))
            if level <= len(fine):
                first, _ = self.boxes[i][level - 1]
                plane = self.find_middle_plane(level, first[0])
                part = fine[level - 1][plane : plane + 1]
                insert_box(field, part, (0, *(first[1:] + ratio)))
        return field[0]

    def find_middle_plane(self, level, first):
        ratio = self.cfg.ratio
        if self.cfg.nz == 1:
            return 0
        return self.cfg.nz // 2 * ratio**level - first - ratio

    def compute_volume(self, name, i):
        coarse, *fine = (volumes[i] for volumes in self.volumes[name])
        field, ratio = np.asarray(coarse), self.cfg.ratio
        for level in range(1, self.vortex_level + 1):
            field = increase_resolution(field, ratio, axes=(1, 2))
            field = increase_resolution(
                field, ratio, axes=(0,), wrap=not self.cfg.symmetric
            )
            first, _ = self.boxes[i][level - 1]
            insert_box(field, fine[level - 1], first + ratio)
        return field

    def find_box_edges(self, i, level):
        first, n = self.boxes[i][level - 1]
        h = self.h / self.cfg.ratio**level
        low, high = first[::-1] * h, (first + n)[::-1] * h
        if self.cfg.symmetric:
            high[2] = self.box[2] - low[2]
        return low, high


def read_settings(path):
    if not path.exists():
        raise SystemExit(f"There is no run in {path.parent}/")
    return SimpleNamespace(**{"levels": 0, "ratio": 2, **json.loads(path.read_text())})


def find_vortex_level(cfg):
    level = 0
    while level < cfg.levels and cfg.nz * cfg.ratio**level < FINEST_LAYERS:
        level += 1
    return level


def increase_resolution(field, ratio, axes, wrap=True):
    for axis in axes:
        after = np.roll(field, -1, axis)
        weights = np.arange(ratio, dtype=field.dtype) / ratio
        parts = [(1 - weight) * field + weight * after for weight in weights]
        shape = list(field.shape)
        shape[axis] *= ratio
        field = np.stack(parts, axis + 1).reshape(shape)
        if not wrap:
            field = field.take(range(shape[axis] - ratio + 1), axis)
    return field


def insert_box(field, part, first):
    slots = [
        (start + np.arange(count)) % size
        for start, count, size in zip(first, part.shape, field.shape)
    ]
    field[np.ix_(*slots)] = part


def smooth_field(field):
    for axis in (0, 1):
        sides = np.roll(field, 1, axis) + np.roll(field, -1, axis)
        field = 0.25 * (sides + 2 * field)
    return field
