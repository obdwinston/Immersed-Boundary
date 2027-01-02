import math

import numpy as np
import torch
from torch.nn.functional import max_pool1d

from solver.box import GHOSTS
from solver.config import require
from solver.eel import compute_direction
from solver.group import group_cells

BLOCK = 8
FILLING = 0.6
MARGIN_CELLS = 8
SAMPLES = 16


def plan_boxes(cfg, x, has_turned=False):
    tags, start = mark_body(cfg, x)
    levels = [find_places(tags, start)]
    for _ in range(1, cfg.levels):
        tags, start = mark_boxes(cfg, levels[0])
        levels.insert(0, find_places(tags, start))
    check_domain(cfg, levels[0], has_turned)
    return [
        [measure_box(cfg, level, *place) for place in places]
        for level, places in enumerate(split_by_parent(cfg, levels), start=1)
    ]


def find_places(tags, start):
    return [
        [tuple(int(a + b) for a, b in zip(corner, start)) for corner in corners]
        for corners in group_cells(tags, FILLING)
    ]


def mark_body(cfg, x):
    h, block = cfg.h_p * cfg.ratio, find_block(cfg)
    cells = torch.floor(x.flip(1) / h).long()
    if cfg.nz == 1:
        cells[:, 0] = 0
    elif cfg.symmetric:
        k = cells[:, 0] - find_plane(cfg, cfg.levels - 1)
        cells[:, 0] = torch.minimum(k, -1 - k)

    margin = math.ceil(compute_margin(cfg) / h)
    margins = [margin if size > 1 else 0 for size in block]
    low, high = cells.amin(0).tolist(), cells.amax(0).tolist()
    start = [(k - m) // size for k, m, size in zip(low, margins, block)]
    stop = [(k + m) // size + 1 for k, m, size in zip(high, margins, block)]
    if cfg.symmetric:
        stop[0] = 0
    sides = list(zip(start, stop, margins, block))
    first = [a * size - m for a, _, m, size in sides]
    marks = torch.zeros([(b - a) * size + 2 * m for a, b, m, size in sides])
    marks = marks.to(x.device)
    marks[tuple((cells - cells.new_tensor(first)).T)] = 1
    for m, size in reversed(list(zip(margins, block))):
        marks = max_pool1d(marks, size + 2 * m, size).permute(2, 0, 1)
    return marks.cpu().numpy() > 0, start


def mark_boxes(cfg, places):
    spans = np.array(
        [
            [find_outer_span(cfg, *side) for side in zip(low, high, find_block(cfg))]
            for low, high in places
        ]
    )
    if cfg.symmetric:
        spans[:, 0, 1] = 0
    start, stop = spans[..., 0].min(0), spans[..., 1].max(0)
    tags = np.zeros(stop - start, dtype=bool)
    for span in spans - start[:, None]:
        tags[tuple(slice(*side) for side in span)] = True
    return tags, start


def find_outer_span(cfg, low, high, size):
    if size == 1:
        return low, high
    outer = size * cfg.ratio
    return (low * size - cfg.gap) // outer, math.ceil((high * size + cfg.gap) / outer)


def split_by_parent(cfg, levels):
    ratios = 1 if cfg.nz == 1 else cfg.ratio, cfg.ratio, cfg.ratio
    parents, result = [((-math.inf,) * 3, (math.inf,) * 3)], []
    for places in levels:
        parts = []
        for low, high in places:
            for k, (low_c, high_c) in enumerate(parents):
                a, b = tuple(map(max, low, low_c)), tuple(map(min, high, high_c))
                if all(i < j for i, j in zip(a, b)):
                    parts.append((a, b, k))
        result.append(parts)
        parents = [
            [tuple(i * ratio for i, ratio in zip(corner, ratios)) for corner in part]
            for *part, _ in parts
        ]
    return result


def measure_box(cfg, level, low, high, parent):
    sizes = [size * cfg.ratio if size > 1 else 1 for size in find_block(cfg)]
    first = [k * size for k, size in zip(low, sizes)]
    first[0] += find_plane(cfg, level)
    n = [(b - a) * size for a, b, size in zip(low, high, sizes)]
    return tuple(n), tuple(first), parent


def find_block(cfg):
    return 1 if cfg.nz == 1 else BLOCK, BLOCK, BLOCK


def find_plane(cfg, level):
    return cfg.nz // 2 * cfg.ratio**level if cfg.symmetric else 0


def check_domain(cfg, places, has_turned):
    corners = np.array(places)
    size = corners[:, 1].max(0) - corners[:, 0].min(0)
    nz, ny, nx = BLOCK * size + 2 * GHOSTS
    if cfg.symmetric:
        nz = 2 * (nz - GHOSTS)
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
    n = (length + 2 * compute_margin(cfg)) / cfg.h_p - 2 * cfg.gap
    for _ in range(cfg.levels):
        n = BLOCK * (math.ceil((n + 2 * cfg.gap) / cfg.ratio / BLOCK) + 1)
    return n + 2 * GHOSTS


def compute_margin(cfg):
    return max(cfg.margin * cfg.eel_length, MARGIN_CELLS * cfg.h_p)


def plan_first_beat(cfg, eel):
    return [plan_boxes(cfg, eel.compute_points(t)) for t in list_times(cfg)]


def list_times(cfg):
    beat = 1 / abs(cfg.freq)
    start = cfg.ramp_beats * beat
    return [0] + [start + i * beat / SAMPLES for i in range(SAMPLES)]


def find_turn_limit(cfg, eel):
    x = torch.cat([eel.compute_midline(t) for t in list_times(cfg)])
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
                limit = max(0, degrees - 5)
    return limit
