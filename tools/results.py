import json
from types import SimpleNamespace

import numpy as np

from solver.config import OutputPaths


class Results:
    def __init__(self, folder, field):
        paths = OutputPaths(folder)
        self.cfg = cfg = read_settings(paths.settings)
        self.h = cfg.lx / cfg.nx
        self.box = np.array([cfg.nx, cfg.ny, cfg.nz]) * self.h
        self.start = read_start(paths.beats)

        self.frames = paths.frames
        self.numbers = sorted(path.stem[4:] for path in self.frames.glob("eel_*.npz"))
        if not self.numbers:
            raise SystemExit(f"There are no frames in {self.frames}/ yet")
        eel = [np.load(self.frames / f"eel_{number}.npz") for number in self.numbers]
        self.t = np.array([frame["t"] for frame in eel])
        self.midline = np.array([frame["midline"][:, :2] for frame in eel])
        self.x_c = np.array([frame["x_c"][:2] for frame in eel])

        self.field = field
        if field != "none":
            self.background = self.read_volumes(field)
        self.has_vortices = cfg.nz > 1 and cfg.save_vorticity
        if self.has_vortices:
            self.q = self.read_volumes("q")
            self.vorticity = self.read_volumes("vorticity")

    def __len__(self):
        return len(self.numbers)

    def read_volumes(self, name):
        if not (self.frames / f"{name}_{self.numbers[0]}.npy").exists():
            raise SystemExit(
                f"This run did not save the {name}: "
                f"set save_{name} = true, or use --field none"
            )
        return [
            np.load(self.frames / f"{name}_{number}.npy", mmap_mode="r")
            for number in self.numbers
        ]

    def compute_background_slice(self, i):
        middle = self.find_middle_slice(self.background[i])
        return smooth_field(middle) if self.field == "pressure" else middle

    def find_middle_slice(self, volume):
        return volume[self.cfg.nz // 2]


def read_settings(path):
    if not path.exists():
        raise SystemExit(f"There is no run in {path.parent}/")
    return SimpleNamespace(**json.loads(path.read_text()))


def read_start(path):
    beats = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return beats[0, 1:3]


def smooth_field(field):
    for axis in (0, 1):
        sides = np.roll(field, 1, axis) + np.roll(field, -1, axis)
        field = 0.25 * (sides + 2 * field)
    return field
