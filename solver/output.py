import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np


def set_up_output(cfg):
    frames = Path(cfg.out_dir, "frames")
    frames.mkdir(parents=True, exist_ok=True)
    Path(cfg.out_dir, "checkpoint.pt").unlink(missing_ok=True)
    for old in frames.glob("*.np[yz]"):
        old.unlink()


def save_settings(cfg):
    path = Path(cfg.out_dir, "settings.json")
    path.write_text(json.dumps(asdict(cfg), indent=2) + "\n")


def save_frame(cfg, number, t, eel, fluid, force, torque):
    frames = Path(cfg.out_dir, "frames")

    def save(name, field):
        path = frames / f"{name}_{number:05d}.npy"
        np.save(path, field.float().cpu().numpy())

    if cfg.save_vorticity:
        save("vorticity", fluid.compute_vorticity())
    if cfg.save_vorticity and cfg.nz > 1:
        save("q", fluid.compute_q())
    if cfg.save_pressure:
        save("pressure", fluid.compute_pressure())
    if cfg.save_velocity:
        for name, field in zip("uvw", fluid.u):
            save(name, field)

    vectors = {
        "midline": eel.compute_midline(t),
        "x_c": eel.x_c,
        "force": force,
        "torque": torque,
    }
    arrays = {name: vector.cpu().numpy() for name, vector in vectors.items()}
    np.savez(frames / f"eel_{number:05d}.npz", t=t, **arrays)


def save_beats(cfg, beats):
    np.savetxt(
        Path(cfg.out_dir, "swim.csv"),
        beats,
        fmt="%.8g",
        delimiter=",",
        header="beat,x,y,speed,angle,thrust",
        comments="",
    )


class ProgressTable:
    def __init__(self, cfg, first_step):
        self.cfg, self.first_step = cfg, first_step
        self.start_time = time.perf_counter()
        print_row(
            "beat",
            "speed (BL/beat)",
            "angle (deg)",
            "thrust",
            "elapsed",
            "remaining",
            "done",
        )

    def add_step(self, step, speed="-", angle="-", thrust="-"):
        elapsed = time.perf_counter() - self.start_time
        time_per_step = elapsed / (step - self.first_step)
        print_row(
            f"{step / self.cfg.steps_per_beat:.2f}",
            speed,
            angle,
            thrust,
            format_time(elapsed),
            format_time(time_per_step * (self.cfg.n_steps - step)),
            f"{step / self.cfg.n_steps:.1%}",
        )

    def add_beat(self, step, speed, angle, thrust):
        self.add_step(step, f"{speed:.4f}", f"{angle:.1f}", f"{thrust:.3e}")


def print_row(beat, speed, angle, thrust, elapsed, remaining, done):
    row = f"{beat:>6}{speed:>17}{angle:>13}{thrust:>12}"
    print(f"{row}{elapsed:>11}{remaining:>11}{done:>8}", flush=True)


def format_time(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{seconds:02}"
