import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from surfaces import compute_eel_outline, draw_surfaces

mpl.use("Agg")

TEAL, CORAL, BODY, PLANE = "#0b7a83", "#e0552b", "#333333", "#2f6db5"
LEVELS = "#2ca02c", "#f08c00", "#7b4fb3", "#c2408f"
COLOUR_MAP = LinearSegmentedColormap.from_list("eel", [TEAL, "white", CORAL])
LABELS = {"vorticity": "vorticity  ω", "pressure": "pressure  p"}
WIDTH, MARGIN = 6.0, 0.25


class Frame:
    def __init__(self, results, scales, dpi, follow, zen):
        self.results, self.scales = results, scales
        self.follow, self.zen = follow, zen
        self.box = results.box[:2]
        self.set_up_zen_figure(dpi) if zen else self.set_up_figure(dpi)
        self.set_up_flow()
        self.set_up_eel()
        if results.has_vortices:
            self.set_up_vortices()
        self.set_up_boxes()
        self.fix_layout()

    def set_up_figure(self, dpi):
        flow_height = WIDTH * self.box[1] / self.box[0] + 1 + 2 * MARGIN
        vortex_height = 0.6 * WIDTH if self.results.has_vortices else 0
        self.figure = plt.figure(
            figsize=(WIDTH + 2 * MARGIN, flow_height + vortex_height),
            dpi=dpi,
            layout="constrained",
        )
        self.figure.get_layout_engine().set(w_pad=MARGIN, h_pad=MARGIN)
        flow_panel = self.figure
        if self.results.has_vortices:
            heights = (flow_height, vortex_height)
            panels = self.figure.subfigures(2, 1, height_ratios=heights)
            flow_panel, vortex_panel = panels
            self.vortex_axes = vortex_panel.add_axes(
                (-0.05, 0.05, 1, 1), projection="3d", facecolor="none"
            )
        self.axes = flow_panel.subplots()

    def set_up_zen_figure(self, dpi):
        flow_height = WIDTH * self.box[1] / self.box[0]
        square = 0.6 * WIDTH if self.results.has_vortices else 0
        vortex_height = square * 2 / 3
        height = flow_height + vortex_height
        self.figure = plt.figure(figsize=(WIDTH, height), dpi=dpi)
        self.axes = self.figure.add_axes(
            (0, vortex_height / height, 1, flow_height / height)
        )
        self.axes.set_axis_off()
        if self.results.has_vortices:
            bottom = (vortex_height - square) / 2
            self.vortex_axes = self.figure.add_axes(
                (0, bottom / height, 1, square / height),
                projection="3d",
                facecolor="none",
            )

    def set_up_flow(self):
        lx, ly = self.box
        self.axes.set_aspect("equal")
        self.axes.set_xticks([] if self.follow else np.arange(0, lx + 1e-9, 0.5))
        self.axes.set_yticks([] if self.follow else np.arange(0, ly + 1e-9, 0.5))
        self.axes.tick_params(labelsize=9, colors="#666666")
        self.image = None
        if self.results.field == "none":
            return
        limit = self.scales["background"]
        self.image = self.axes.imshow(
            np.zeros((2, 2)),
            origin="lower",
            cmap=COLOUR_MAP,
            vmin=-limit,
            vmax=limit,
            interpolation="bilinear",
        )
        if not self.zen:
            self.figure.colorbar(
                self.image,
                ax=self.axes,
                orientation="horizontal",
                fraction=0.04,
                pad=0.03,
                label=LABELS[self.results.field],
            )

    def set_up_eel(self):
        lx, ly = self.box
        self.copies = [(0, 0)]
        if not self.follow:
            self.copies = [(x, y) for x in (-lx, 0, lx) for y in (-ly, 0, ly)]
        (self.trail,) = self.axes.plot([], [], color="black", lw=0.8)
        self.heads = [
            self.axes.plot([], [], "o", color="black", ms=5)[0] for _ in self.copies
        ]
        self.bodies = [
            self.axes.fill([], [], color=BODY, ec="white", lw=1.2, zorder=3)[0]
            for _ in self.copies
        ]
        self.head_path = self.results.midline[:, 0] % self.box
        crossing = np.abs(np.diff(self.head_path, axis=0)) > self.box / 2
        self.head_path[1:][crossing.any(axis=1), 0] = np.nan
        self.title = self.axes.set_title("")
        for artist in (self.title, self.trail, *self.heads):
            artist.set_visible(not self.zen)
        if not self.follow and not self.zen:
            self.axes.axvline(self.head_path[0, 0], color="grey", ls="--", lw=1)
        self.axes.set(xlim=(0, lx), ylim=(0, ly))

    def set_up_vortices(self):
        axes, (lx, ly, lz) = self.vortex_axes, self.results.box
        limit = self.scales["vorticity"]
        self.colours = ScalarMappable(Normalize(-limit, limit), COLOUR_MAP)
        self.surfaces = None
        axes.set(xlim=(0, lx), ylim=(0, ly), zlim=(0, lz))
        axes.set_box_aspect((lx, ly, lz), zoom=1.6 if self.zen else 1.45)
        axes.view_init(elev=24, azim=-60)
        axes.set_proj_type("ortho")
        if self.zen:
            axes.set_axis_off()
            return
        z = self.results.cfg.nz // 2 * self.results.h
        corners = np.array([(0, 0, z), (lx, 0, z), (lx, ly, z), (0, ly, z)])
        edge = corners[[0, 1, 2, 3, 0]].T
        axes.plot(*edge, color=PLANE, lw=0.8, clip_on=False)
        plane = Poly3DCollection(
            [corners], facecolors=PLANE, alpha=0.12, edgecolors="none", clip_on=False
        )
        axes.add_collection3d(plane)
        axes.set(xlabel="x", ylabel="y", zlabel="z")
        axes.zaxis.labelpad = -3
        axes.tick_params(labelsize=6, colors="#666666")
        if self.follow:
            axes.set(xticks=[], yticks=[])
        for axis in (axes.xaxis, axes.yaxis, axes.zaxis):
            axis.pane.set_facecolor((1, 1, 1, 0))
            axis.pane.set_edgecolor("#cccccc")
            axis._axinfo["grid"]["color"] = (0.9, 0.9, 0.9, 1)

    def set_up_boxes(self):
        self.outlines, self.edges = [], []
        if self.zen or self.results.cfg.levels == 0:
            return
        for level in range(1, self.results.cfg.levels + 1):
            style = {"colors": LEVELS[level - 1], "linewidths": 1}
            outline = LineCollection([], zorder=2, label=f"Level {level}", **style)
            self.outlines.append(self.axes.add_collection(outline, autolim=False))
            if self.results.has_vortices:
                edge = Line3DCollection([], clip_on=False, **style)
                self.edges.append(edge)
                self.vortex_axes.add_collection3d(edge, autolim=False)
        self.axes.legend(loc="upper right", fontsize=8, frameon=False)

    def fix_layout(self):
        self.draw_title(0)
        self.figure.draw_without_rendering()
        self.figure.set_layout_engine("none")

    def draw_frame(self, i):
        x_c = self.results.x_c[i]
        corner = x_c - (self.box / 2 if self.follow else x_c % self.box)
        self.draw_flow(i, corner)
        self.draw_eel(i, corner)
        self.draw_title(i)
        self.draw_boxes(i, corner)
        if self.results.has_vortices:
            self.draw_vortices(i, corner)
        self.figure.canvas.draw()
        return np.asarray(self.figure.canvas.buffer_rgba())[..., :3].tobytes()

    def draw_flow(self, i, corner):
        if self.image is None:
            return
        h, (lx, ly) = self.results.h_p, self.box
        shift_x, shift_y = np.floor(corner / h).astype(int)
        x, y = shift_x * h - corner[0], shift_y * h - corner[1]
        flow = self.results.compute_background_slice(i)
        flow = np.roll(flow, (-shift_y, -shift_x), axis=(0, 1))
        self.image.set_data(np.pad(flow, ((0, 1), (0, 1)), mode="wrap"))
        self.image.set_extent((x - h / 2, x + lx + h / 2, y - h / 2, y + ly + h / 2))

    def draw_eel(self, i, corner):
        midline = self.results.midline[i] - corner
        outline = compute_eel_outline(midline, self.results.cfg.width)
        for copy, body, head in zip(self.copies, self.bodies, self.heads):
            body.set_xy(outline + copy)
            head.set_data(*(midline[:1] + copy).T)
        if not self.follow:
            self.trail.set_data(*self.head_path[: i + 1].T)

    def draw_boxes(self, i, corner):
        shift, middle = np.append(corner, 0), self.results.cfg.nz // 2 * self.results.h
        for level, outline in enumerate(self.outlines, start=1):
            boxes = self.results.find_box_corners(i, level) - shift
            rectangles = [
                compute_rectangle(corners[:, :2])
                for corners in boxes
                if corners[0, 2] <= middle <= corners[1, 2]
            ]
            outline.set_segments([r + copy for r in rectangles for copy in self.copies])
            if self.edges:
                edges = [edge for box in boxes for edge in compute_cuboid_edges(box)]
                self.edges[level - 1].set_segments(edges)

    def draw_title(self, i):
        cfg = self.results.cfg
        beats = self.results.t[i] * abs(cfg.freq)
        distance = self.results.distance[i] / cfg.eel_length
        self.title.set_text(
            f"Tail Beats: {beats:4.1f}     "
            f"Distance Travelled: {distance:5.2f} body lengths"
        )

    def draw_vortices(self, i, corner):
        if self.surfaces:
            self.surfaces.remove()
        self.surfaces = draw_surfaces(
            self.results, i, corner, self.scales["q"], self.colours
        )
        self.vortex_axes.add_collection3d(self.surfaces, autolim=False)


def compute_rectangle(corners):
    (x_a, y_a), (x_b, y_b) = corners
    return np.array([(x_a, y_a), (x_b, y_a), (x_b, y_b), (x_a, y_b), (x_a, y_a)])


def compute_cuboid_edges(corners):
    rectangle = compute_rectangle(corners[:, :2])
    bottom, top = (np.column_stack((rectangle, np.full(5, z))) for z in corners[:, 2])
    return [bottom, top, *np.stack((bottom[:4], top[:4]), axis=1)]
