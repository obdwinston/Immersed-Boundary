import argparse
import json
import math
import re
import sys
import tomllib
import webbrowser
from copy import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import fmean

import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
from solver.config import Config, read_config
from solver.eel import Eel
from solver.output import print_values
from solver.placement import plan_first_beat
from solver.profiles import compute_curvature_amplitude, compute_half_thickness
from solver.simulation import compute_frame_number

PAGE = Path(__file__).with_suffix(".html")
PREVIEW_SECTIONS = 128
PREVIEW_FRAMES = 90
VALUE = r"""("(?:[^"\\]|\\.)*"|'[^']*'|[^\s#]+)"""


def main():
    path = Path(read_arguments().settings)
    read_config(path)
    torch.set_num_threads(1)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.settings_path = path
    address = f"http://127.0.0.1:{server.server_port}"
    print(f"Editing {path} at {address} (press Ctrl+C to stop)")
    webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()


def read_arguments():
    parser = argparse.ArgumentParser(description="Edit the settings in the browser.")
    parser.add_argument(
        "settings",
        nargs="?",
        default="input.toml",
        help="settings file (default: input.toml)",
    )
    return parser.parse_args()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self.send_reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/settings":
            self.send_json(read_groups(self.server.settings_path))
        else:
            self.send_error(404)

    def do_POST(self):
        own_page = f"http://127.0.0.1:{self.server.server_port}"
        if self.headers["Origin"] != own_page:
            self.send_error(403)
            return
        sent = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        values = sent["settings"]
        try:
            cfg = Config(**values)
            if self.path == "/save":
                save_values(self.server.settings_path, values)
                self.send_json({"saved": str(self.server.settings_path)})
            else:
                self.send_json(compute_preview(cfg, sent["off_course"]))
        except SystemExit as error:
            self.send_json({"error": str(error).removeprefix("Settings: ")})

    def send_json(self, contents):
        self.send_reply(json.dumps(contents).encode(), "application/json")

    def send_reply(self, body, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def read_groups(path):
    text = path.read_text()
    return {
        group: [
            {"name": name, "value": value, "hint": find_hint(text, name)}
            for name, value in settings.items()
        ]
        for group, settings in tomllib.loads(text).items()
    }


def find_hint(text, name):
    line = re.search(rf"^{name} *= *{VALUE} *# *(.*)$", text, re.MULTILINE)
    return line[2] if line else ""


def save_values(path, values):
    text = path.read_text()
    changes = {}
    for settings in tomllib.loads(text).values():
        for name, old in settings.items():
            if values[name] != old:
                new = format_value(values[name], old)
                text = replace_value(text, name, new)
                changes[name] = f"{new} (was {format_value(old, old)})"
    saved = {}
    for settings in tomllib.loads(text).values():
        saved.update(settings)
    if saved != values:
        raise SystemExit(f"Cannot save {path}: edit it by hand")
    path.write_text(text)
    print(f"Saved the settings in {path}")
    print_values(changes)


def format_value(value, old):
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    return repr(float(value) if isinstance(old, float) else value)


def replace_value(text, name, value):
    def replace_line(line):
        start, old, gap = line.groups()
        return start + value.ljust(len(old + gap) - 1) + gap[:1]

    return re.sub(
        rf"^({name} *= *){VALUE}( *)", replace_line, text, count=1, flags=re.MULTILINE
    )


def compute_preview(cfg, off_course):
    if max(cfg.width, cfg.height) > cfg.eel_length:
        raise SystemExit("width and height must be at most eel_length for the preview")
    coarse = copy(cfg)
    coarse.h_p = cfg.eel_length / PREVIEW_SECTIONS
    eel = Eel(coarse, "cpu", torch.float64)
    facts = compute_facts(cfg, eel)
    period = 1 / abs(cfg.freq)
    eel.steer_course(-period, off_course)
    kappa_0 = eel.compute_steering(0)
    start = math.ceil(cfg.ramp_beats) * period
    times = [start + i * period / PREVIEW_FRAMES for i in range(PREVIEW_FRAMES)]
    s = eel.s / cfg.eel_length
    A = compute_curvature_amplitude(cfg, s)
    return {
        "box": [cfg.lx, cfg.ly],
        "length": cfg.eel_length,
        "period": period,
        "midline": [round_values(eel.compute_midline(t)[:, :2]) for t in times],
        "curvature": [round_values(eel.compute_curvature(t)) for t in times],
        "steering": kappa_0,
        "amplitude": round_values(A.abs()),
        "strongest": max(abs(cfg.curv_head), abs(cfg.curv_tail)) + abs(kappa_0),
        "half_width": round_values(compute_half_thickness(s, cfg.width)),
        "half_height": round_values(compute_half_thickness(s, cfg.height)),
        "facts": facts,
    }


def round_values(values):
    return (values * 1e5).round().div(1e5).tolist()


def compute_facts(cfg, eel):
    fields = cfg.save_vorticity * (1 if cfg.nz == 1 else 2)
    fields += cfg.save_pressure + 3 * cfg.save_velocity
    cells = cfg.nx * cfg.ny * cfg.planes
    if cfg.levels > 0:
        cells += fmean(count_cells(levels) for levels in plan_first_beat(cfg, eel))
    frames = max(0, compute_frame_number(cfg, cfg.n_steps) + 1)
    size = 4 * fields * cells * frames / 1e9
    return {
        "Reynolds number": f"{cfg.reynolds:,.0f}",
        "Steps per beat": f"{cfg.steps_per_beat:,}",
        "Steps in all": f"{cfg.n_steps:,}",
        "Cells across the eel": f"{cfg.width / cfg.h_p:.0f}",
        "Disk space": f"{size:,.1f} GB",
    }


def count_cells(levels):
    return sum(math.prod(n) for places in levels for n, *_ in places)


if __name__ == "__main__":
    main()
