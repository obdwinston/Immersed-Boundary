import math
import tomllib
from copy import copy
from dataclasses import dataclass, fields
from pathlib import Path

import torch

from solver.eel import Eel

MOST_SECTIONS = 512
KINDS = {
    int: "a whole number",
    float: "a number",
    bool: "true or false",
    str: "text in quotes",
}


@dataclass
class Config:
    nx: int
    ny: int
    nz: int
    lx: float
    levels: int
    ratio: int
    margin: float
    gap: int
    kernel: int
    scheme: str
    symmetric: bool

    rho: float
    mu: float

    width: float
    height: float
    eel_length: float
    head_x: float
    head_y: float
    heading: float
    tethered: bool

    curv_head: float
    curv_tail: float
    waves: float
    freq: float
    phase0: float
    ramp_beats: float
    steer_gain: float

    cfl: float
    n_beats: float
    checkpoint_every: float

    out_dir: str
    frames_per_beat: int
    output_start: float
    save_vorticity: bool
    save_velocity: bool
    save_pressure: bool
    log_per_beat: int

    def __post_init__(self):
        self.check_types()
        require(self.nx >= 8 and self.ny >= 8, "nx and ny must be at least 8")
        require(0 <= self.levels <= 4, "levels must be from 0 to 4")
        require(2 <= self.ratio <= 4, "ratio must be from 2 to 4")
        require(0 <= self.margin <= 1, "margin must be from 0 to 1")
        require(self.gap >= 3, "gap must be at least 3")
        require(
            self.scheme in ("quick", "central"), 'scheme must be "quick" or "central"'
        )
        self.set_up_grid()
        self.check_values()
        self.set_up_time_step()
        self.set_up_schedule()
        self.reynolds = self.rho * abs(self.freq) * self.eel_length**2 / self.mu
        self.paths = OutputPaths(self.out_dir)

    def set_up_grid(self):
        self.h = self.lx / self.nx
        self.ly = self.ny * self.h
        self.lz = self.nz * self.h
        self.planes = self.nz // 2 + 1 if self.symmetric else self.nz
        self.shape = self.planes, self.ny, self.nx
        self.h_p = self.h / self.ratio**self.levels
        self.dV = self.h_p**2 if self.nz == 1 else self.h_p**3

    def set_up_time_step(self):
        body = copy(self)
        body.h_p = max(self.h_p, self.eel_length / MOST_SECTIONS)
        speed = Eel(body, "cpu", torch.float64).compute_top_speed()
        steps_per_time = speed / (self.cfl * self.h_p)
        if self.levels > 0:
            viscous = (8 if self.nz == 1 else 12) * self.mu / self.rho / self.h_p**2
            steps_per_time = max(steps_per_time, viscous)
        self.steps_per_beat = max(2, math.ceil(steps_per_time / abs(self.freq)))
        self.dt = 1 / (abs(self.freq) * self.steps_per_beat)

    def set_up_schedule(self):
        self.n_steps = round(self.n_beats * self.steps_per_beat)
        self.start_step = round(self.output_start * self.steps_per_beat)
        self.steps_per_checkpoint = math.inf
        if self.checkpoint_every > 0:
            steps = self.checkpoint_every * self.steps_per_beat
            self.steps_per_checkpoint = max(1, round(steps))
        self.steps_per_log = math.inf
        if self.log_per_beat > 0:
            self.steps_per_log = max(1, round(self.steps_per_beat / self.log_per_beat))

    def check_types(self):
        for field in fields(self):
            value = getattr(self, field.name)
            allowed = (int, float) if field.type is float else (field.type,)
            kind = KINDS[field.type]
            given = "" if value is None else f" = {value!r}"
            require(type(value) in allowed, f"{field.name}{given} must be {kind}")

    def check_values(self):
        h, lz = self.h, self.lz
        require(self.nz >= 1, "nz must be at least 1")
        require(
            not self.symmetric or (self.nz >= 4 and self.nz % 2 == 0),
            "symmetric needs a 3D run with an even nz of at least 4",
        )
        require(self.lx > 0, "lx must be positive")
        require(self.kernel in (4, 6), "kernel must be 4 or 6")
        require(self.rho > 0 and self.mu > 0, "rho and mu must be positive")
        require(self.freq != 0, "freq must not be zero")
        require(0 < self.cfl <= 1, "cfl must be positive, and at most 1")
        require(self.n_beats > 0, "n_beats must be positive")
        require(
            0 < self.eel_length < min(self.lx, self.ly),
            "eel_length must be positive, and shorter than the domain",
        )
        require(
            self.eel_length >= self.h_p,
            "eel_length must be at least the size of the smallest cell",
        )
        require(self.width >= 0, "width must not be negative")
        require(
            max(self.width, self.height) <= self.eel_length,
            "width and height must be at most eel_length",
        )
        require(self.nz > 1 or self.height == 0, "a 2D run needs height = 0")
        require(0 <= self.height < lz, "height must be in [0, lz), lz = nz*lx/nx")
        require(
            self.nz == 1 or self.height + self.kernel * h < lz,
            "in 3D, lz must exceed height + kernel*lx/nx",
        )
        require(self.ramp_beats >= 0, "ramp_beats must not be negative")
        require(self.steer_gain >= 0, "steer_gain must not be negative")
        require(
            self.freq > 0 or self.steer_gain == 0,
            "steer_gain must be 0 when freq is negative",
        )
        require(self.checkpoint_every >= 0, "checkpoint_every must not be negative")
        require(
            0 <= self.output_start <= self.n_beats,
            "output_start must not be negative, and at most n_beats",
        )
        require(self.log_per_beat >= 0, "log_per_beat must not be negative")
        require(self.frames_per_beat >= 1, "frames_per_beat must be at least 1")


class OutputPaths:
    def __init__(self, folder):
        self.frames = Path(folder, "frames")
        self.settings = Path(folder, "settings.json")
        self.beats = Path(folder, "swim.csv")
        self.checkpoint = Path(folder, "checkpoint.pt")


def read_config(path):
    try:
        with open(path, "rb") as file:
            groups = tomllib.load(file)
    except FileNotFoundError:
        raise SystemExit(f"Cannot read {path}: there is no such file")
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise SystemExit(f"Cannot read {path}: {error}")

    given = {}
    for name, value in groups.items():
        given.update(value if isinstance(value, dict) else {name: value})
    names = {field.name for field in fields(Config)}
    unknown, missing = given.keys() - names, names - given.keys()
    require(not unknown, join_names(unknown, "is not a setting"))
    require(not missing, join_names(missing, "is missing"))
    return Config(**given)


def join_names(names, problem):
    return ", ".join(f"{name} {problem}" for name in sorted(names))


def require(condition, message):
    if not condition:
        raise SystemExit(f"Settings: {message}")
