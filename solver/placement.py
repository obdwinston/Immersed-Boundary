import math

import torch

from solver.box import GHOSTS
from solver.config import require
from solver.eel import compute_direction

MARGIN_CELLS = 8
SAMPLES = 16
SPARE = 1 / 64


def compute_reach(cfg, t, eel):
    low, high = eel.compute_extent(list_times(cfg, t))
    return low.tolist()[::-1], high.tolist()[::-1]


def list_times(cfg, t):
    beat = 1 / abs(cfg.freq)
    start = max(t, cfg.ramp_beats * beat)
    return [t] + [start + i * beat / SAMPLES for i in range(SAMPLES)]


def plan_boxes(cfg, low, high, old=()):
    size = [b - a for a, b in zip(low, high)]
    check_domain(cfg, size, has_turned=bool(old))
    ratio = cfg.ratio
    room = [n // 2 - GHOSTS for n in (cfg.nz, cfg.ny, cfg.nx)]
    places = []
    for level in range(1, cfg.levels + 1):
        h = cfg.h / ratio ** (level - 1)
        margin = compute_level_margin(cfg, level)
        middle = [round((a + b) / 2 / h) for a, b in zip(low, high)]
        half = [math.ceil((length / 2 + margin) / h) for length in size]
        if old:
            spare = max(1, round(SPARE * cfg.eel_length / h))
            now = old[level - 1].find_half_size()
            half = [choose_half_size(k, k_old, spare) for k, k_old in zip(half, now)]
        half = list(map(min, half, room))
        first = [ratio * (m - k) for m, k in zip(middle, half)]
        n = [2 * ratio * k for k in half]
        if cfg.symmetric:
            n[0] //= 2
        if cfg.nz == 1:
            first[0], n[0] = 0, 1
        places.append((tuple(first), tuple(n)))
        room = [ratio * k - count_gap_cells(cfg) for k in half]
    return places


def choose_half_size(needed, now, spare):
    return now if needed <= now <= needed + 2 * spare else needed + spare


def check_domain(cfg, size, has_turned):
    nz, ny, nx = (count_needed_cells(cfg, length) for length in size)
    fits = cfg.nx >= nx and cfg.ny >= ny and (cfg.nz == 1 or cfg.nz >= nz)
    if has_turned and not fits:
        raise SystemExit(
            "The eel turned too far for its boxes to fit in the domain: "
            + describe_free_turn(cfg)
        )
    require(
        fits,
        f"the boxes around the eel need at least nx = {nx}, ny = {ny}"
        + (f", nz = {nz}" if cfg.nz > 1 else "")
        + " cells of the same size: enlarge the domain, or reduce levels, margin or gap",
    )


def describe_free_turn(cfg):
    n = count_needed_cells(cfg, cfg.eel_length + cfg.width)
    return f"a free turn needs at least {n} cells of the same size along x and y"


def count_needed_cells(cfg, length):
    ratio = cfg.ratio
    half = (length + compute_margin(cfg)) / 2 / cfg.h_p + ratio / 2
    for _ in range(cfg.levels - 1):
        half = math.ceil(half / ratio) + count_gap_cells(cfg)
    return 2 * (math.ceil(half / ratio) + GHOSTS)


def count_gap_cells(cfg):
    return cfg.gap + (cfg.ratio + 1) // 2


def compute_margin(cfg):
    return max(cfg.margin * cfg.eel_length, MARGIN_CELLS * cfg.h_p)


def compute_level_margin(cfg, level):
    ratio, margin = cfg.ratio, compute_margin(cfg)
    for outer in reversed(range(level, cfg.levels)):
        margin += (cfg.gap + 1.5 + ratio / 2) * cfg.h / ratio**outer
    return margin


def find_turn_limit(cfg, eel):
    x = torch.cat([eel.compute_midline(t) for t in list_times(cfg, 0)])
    limit = 90
    for degrees in range(90, -1, -5):
        for side in (-1, 1):
            angle = x.new_tensor(side * math.radians(degrees))
            across = (
                x @ compute_direction(angle),
                x @ compute_direction(angle + math.pi / 2),
            )
            needed = [
                count_needed_cells(cfg, (a.max() - a.min()).item() + cfg.width)
                for a in across
            ]
            if needed[0] > cfg.nx or needed[1] > cfg.ny:
                limit = degrees - 5
    return limit
