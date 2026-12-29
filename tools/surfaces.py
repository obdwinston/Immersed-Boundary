import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from results import FINEST_LAYERS
from skimage.measure import marching_cubes

from solver.profiles import compute_half_thickness

LIGHT = np.array([-0.35, -0.55, 0.75])
EEL_GREY = 0.42
VORTEX_OPACITY = 0.6


def draw_surfaces(results, i, corner, level, colours):
    vortices, vorticity = compute_vortex_surface(results, i, corner, level)
    eel = compute_eel_surface(results, i, corner)
    vortex_rgb = colours.to_rgba(vorticity)[:, :3] * compute_shading(vortices)[:, None]
    eel_rgb = EEL_GREY * np.ones(3) * compute_shading(eel)[:, None]
    opacity = np.r_[np.full(len(vortices), VORTEX_OPACITY), np.ones(len(eel))]
    rgb = np.clip(np.concatenate((vortex_rgb, eel_rgb)), 0, 1)
    rgba = np.column_stack((rgb, opacity))
    return Poly3DCollection(
        np.concatenate((vortices, eel)),
        facecolors=rgba,
        edgecolors=rgba,
        linewidths=0.1,
        clip_on=False,
    )


def compute_vortex_surface(results, i, corner, level):
    cfg, h = results.cfg, results.h_v
    shift = np.floor(corner / h).astype(int)
    q = compute_whole_volume(results.compute_volume("q", i), shift, cfg.symmetric)
    q = np.pad(q, ((0, 1), (0, 1), (0, 0)), mode="wrap")
    step = max(1, results.nz_v // FINEST_LAYERS)
    if q[::step, ::step, ::step].max() <= level:
        return np.empty((0, 3, 3)), np.empty(0)
    points, faces, _, _ = marching_cubes(q, level, step_size=step)
    vorticity = results.compute_volume("vorticity", i)
    vorticity = compute_whole_volume(vorticity, shift, cfg.symmetric)
    x, y, z = (np.rint(points).astype(int) % vorticity.shape).T
    offset = np.append(shift * h - corner, 0)
    return (points * h + offset)[faces], vorticity[x, y, z][faces].mean(axis=1)


def compute_whole_volume(stored, shift, symmetric):
    volume = np.roll(stored, (-shift[1], -shift[0]), axis=(1, 2))
    if symmetric:
        volume = np.concatenate((volume, volume[-2:0:-1]))
    return volume.T


def compute_eel_surface(results, i, corner):
    cfg, box = results.cfg, results.box[:2]
    midline = results.midline[i] - corner
    s = np.linspace(0, 1, len(midline))
    half_width = compute_half_thickness(s, cfg.width)
    half_height = compute_half_thickness(s, cfg.height)
    around = np.linspace(0, 2 * np.pi, 33)
    sideways = np.outer(half_width, np.cos(around))[..., None]
    upwards = np.outer(half_height, np.sin(around))
    points = np.empty((*upwards.shape, 3))
    points[..., :2] = midline[:, None] + sideways * compute_normals(midline)[:, None]
    points[..., :2] %= box
    points[..., 2] = cfg.nz // 2 * results.h + upwards

    a, b = points[:-1, :-1], points[1:, :-1]
    c, d = points[1:, 1:], points[:-1, 1:]
    triangles = np.concatenate(
        [
            np.stack(corners, axis=-2).reshape(-1, 3, 3)
            for corners in ((a, b, c), (a, c, d))
        ]
    )
    size = np.ptp(triangles[..., :2], axis=1)
    return triangles[(size < box / 2).all(axis=1)]


def compute_eel_outline(midline, width):
    s = np.linspace(0, 1, len(midline))
    across = compute_half_thickness(s, width)[:, None] * compute_normals(midline)
    return np.concatenate((midline + across, (midline - across)[::-1]))


def compute_normals(midline):
    dx, dy = np.gradient(midline, axis=0).T
    return np.column_stack((-dy, dx)) / np.hypot(dx, dy)[:, None]


def compute_shading(triangles):
    a, b, c = triangles.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-30
    return 0.45 + 0.55 * np.abs(normal @ (LIGHT / np.linalg.norm(LIGHT)))
