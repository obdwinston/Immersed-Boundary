import argparse
import math
import os
import subprocess
import sys
from contextlib import suppress
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from frame import Frame
from results import Results

BYTES_PER_CELL = 13


def main():
    args = read_arguments()
    results = Results(args.dir, args.field)
    scales = compute_colour_scales(results, args.clip)
    n_frames = math.ceil(args.partial * len(results))
    options = (args.dir, args.field, scales, args.dpi, args.follow, args.zen)
    width, height = set_up_frame(*options).figure.canvas.get_width_height()

    encoder = set_up_encoder(args.out, width, height, args.fps)
    n_workers = compute_worker_count(results.cfg)
    with Pool(n_workers, initializer=set_up_worker, initargs=options) as pool:
        pictures = pool.imap(draw_frame, range(n_frames), chunksize=2)
        with suppress(BrokenPipeError), encoder.stdin:
            for i, picture in enumerate(pictures, start=1):
                encoder.stdin.write(picture)
                print(f"\r{i}/{n_frames} frames", end="", flush=True)
    print()
    if encoder.wait():
        raise SystemExit(f"Cannot save {args.out}: ffmpeg failed")
    print(f"Saved the video in {args.out}")


def read_arguments():
    parser = argparse.ArgumentParser(description="Animate the eel and the flow.")
    add = parser.add_argument
    add("--dir", default="output", help="folder of the run (default: output)")
    add("--out", default="eel.mp4", help=".mp4 or .gif file (default: eel.mp4)")
    add(
        "--field",
        default="vorticity",
        choices=("vorticity", "pressure", "none"),
        help="background of the 2D view (default: vorticity)",
    )
    add("--fps", type=int, default=24, help="frames per second (default: 24)")
    add("--dpi", type=int, default=120, help="pixels per inch (default: 120)")
    add(
        "--clip",
        type=float,
        default=0.25,
        help="fraction of the largest value where colours saturate (default: 0.25)",
    )
    add("--follow", action="store_true", help="keep the eel centred")
    add("--zen", action="store_true", help="show only the eel and the fluid")
    add(
        "--partial",
        type=float,
        default=1.0,
        help="fraction of the frames to animate (default: 1)",
    )
    args = parser.parse_args()
    if not 0 < args.partial <= 1:
        parser.error("--partial must be above 0 and at most 1")
    return args


def compute_colour_scales(results, clip):
    sample = range(0, len(results), max(1, len(results) // 64))

    def compute_typical_peak(slice_of_frame):
        peaks = [np.nanpercentile(np.abs(slice_of_frame(i)), 99.9) for i in sample]
        return clip * np.median(peaks)

    scales = {}
    if results.field != "none":
        scales["background"] = compute_typical_peak(results.compute_background_slice)
    if results.has_vortices:
        scales["q"] = results.cfg.freq**2
        scales["vorticity"] = compute_typical_peak(
            lambda i: results.find_middle_slice(results.vorticity[i])
        )
    return scales


def set_up_encoder(path, width, height, fps):
    raw = ["-f", "rawvideo", "-pix_fmt", "rgb24"]
    even_size = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
    codec = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18"]
    command = ["ffmpeg", "-y", "-loglevel", "error", *raw]
    command += ["-s", f"{width}x{height}", "-r", str(fps), "-i", "-", *even_size]
    command += [path] if path.endswith(".gif") else [*codec, path]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def compute_worker_count(cfg):
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    memory_per_worker = BYTES_PER_CELL * cfg.nx * cfg.ny * cfg.nz
    return max(1, min(os.cpu_count(), int(0.6 * memory / memory_per_worker)))


def set_up_frame(folder, field, scales, dpi, follow, zen):
    return Frame(Results(folder, field), scales, dpi, follow, zen)


def set_up_worker(*options):
    global frame
    frame = set_up_frame(*options)


def draw_frame(i):
    return frame.draw_frame(i)


if __name__ == "__main__":
    main()
