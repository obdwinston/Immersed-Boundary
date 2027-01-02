import json
import time
from dataclasses import asdict

import numpy as np


def set_up_output(cfg):
    cfg.paths.frames.mkdir(parents=True, exist_ok=True)
    cfg.paths.checkpoint.unlink(missing_ok=True)
    for old in cfg.paths.frames.glob("*.np[yz]"):
        old.unlink()


def print_summary(cfg, device, precision, eel):
    print_values(asdict(cfg))
    print()
    print_values(
        {
            "device": device,
            "precision": precision,
            "reynolds": round(cfg.reynolds),
            "body_points": len(eel.section),
            "dt": f"{cfg.dt:.4g}",
            "n_steps": cfg.n_steps,
        }
    )
    print()


def print_values(values):
    for name, value in values.items():
        print(f"{name:<17}= {value}")


def print_warning(message):
    print(f"Warning: {message}", flush=True)


def print_finish(cfg):
    print(f"Saved the results in {cfg.paths.frames.parent}/")


def save_settings(cfg):
    cfg.paths.settings.write_text(json.dumps(asdict(cfg), indent=2) + "\n")


def save_frame(cfg, number, t, fluid, eel, force, torque):
    if cfg.save_vorticity:
        save_field(cfg, number, "vorticity", fluid.compute_vorticity())
        save_box_fields(cfg, number, "vorticity", fluid.compute_box_vorticity())
    if cfg.save_vorticity and cfg.nz > 1:
        save_field(cfg, number, "q", fluid.compute_q())
        save_box_fields(cfg, number, "q", fluid.compute_box_q())
    if cfg.save_pressure:
        save_field(cfg, number, "pressure", fluid.compute_pressure())
        save_box_fields(cfg, number, "pressure", fluid.compute_box_pressure())
    if cfg.save_velocity:
        for i, (name, u_i) in enumerate(zip("uvw", fluid.u)):
            save_field(cfg, number, name, u_i)
            save_box_fields(cfg, number, name, fluid.compute_box_velocity(i))

    vectors = {
        "midline": eel.compute_midline(t),
        "x_c": eel.x_c,
        "force": force,
        "torque": torque,
    }
    arrays = {name: vector.cpu().numpy() for name, vector in vectors.items()}
    levels, firsts, sizes = zip(*fluid.list_boxes()) if cfg.levels else ((), (), ())
    arrays["box_levels"] = np.array(levels, dtype=int)
    arrays["boxes"] = np.array(list(zip(firsts, sizes)), dtype=int)
    np.savez(cfg.paths.frames / f"eel_{number:05d}.npz", t=t, **arrays)


def save_box_fields(cfg, number, name, fields):
    for k, field in enumerate(fields, start=1):
        save_field(cfg, number, f"{name}_{k}", field)


def save_field(cfg, number, name, field):
    path = cfg.paths.frames / f"{name}_{number:05d}.npy"
    np.save(path, field.float().cpu().numpy())


def save_beats(cfg, beats):
    np.savetxt(
        cfg.paths.beats,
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
        if self.cfg.tethered:
            self.add_step(step, thrust=f"{thrust:.3e}")
        else:
            self.add_step(step, f"{speed:.4f}", f"{angle:.1f}")


def print_row(beat, speed, angle, thrust, elapsed, remaining, done):
    row = f"{beat:>6}{speed:>17}{angle:>13}{thrust:>12}"
    print(f"{row}{elapsed:>11}{remaining:>11}{done:>8}", flush=True)


def format_time(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{seconds:02}"
