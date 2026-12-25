import math
from dataclasses import asdict
from types import SimpleNamespace

import torch

from solver.checkpoint import load_checkpoint, save_checkpoint
from solver.eel import Eel
from solver.fluid import Fluid
from solver.output import (
    ProgressTable,
    save_beats,
    save_frame,
    save_settings,
    set_up_output,
)
from solver.timestep import advance_step


@torch.inference_mode()
def run_simulation(cfg, device, precision, restart=False):
    fluid = Fluid(cfg, device, torch.float32 if precision == 32 else torch.float64)
    eel = Eel(cfg, "cpu" if device == "mps" else device)
    print_summary(cfg, device, precision, eel)

    state = (
        load_checkpoint(cfg, fluid, eel) if restart else set_up_state(cfg, fluid, eel)
    )
    save_settings(cfg)
    table = ProgressTable(cfg, state.step)

    for step in range(state.step + 1, cfg.n_steps + 1):
        t = step * cfg.dt
        force, torque = advance_step(t, cfg, fluid, eel)
        stop_if_unstable(eel, force, torque)
        state.step = step
        state.thrust_sum -= (force @ eel.heading).item()

        if is_frame_due(cfg, step):
            save_frame(
                cfg, compute_frame_number(cfg, step), t, eel, fluid, force, torque
            )

        if step % cfg.steps_per_beat == 0:
            speed, angle, thrust = finish_beat(cfg, state, eel)
            table.add_beat(step, speed, angle, thrust)
            if step >= (cfg.ramp_beats + 1) * cfg.steps_per_beat:
                eel.steer_course(t, angle)
            warn_if_nearly_unstable(cfg, fluid)
        elif step % cfg.steps_per_log == 0:
            table.add_step(step)

        if is_checkpoint_due(cfg, step):
            save_checkpoint(cfg, state, fluid, eel)

    print(f"Done: the results are in {cfg.out_dir}")


def print_summary(cfg, device, precision, eel):
    for name, value in asdict(cfg).items():
        print(f"{name:<17}= {value}")
    print(f"Device: {device}, {precision}-bit")
    print(f"Reynolds number rho*|freq|*eel_length^2/mu: {cfg.reynolds:.0f}")
    print(f"Body points: {len(eel.section)}")
    print(f"Time steps: {cfg.n_steps}")


def set_up_state(cfg, fluid, eel):
    set_up_output(cfg)
    x, y, _ = eel.x_c.tolist()
    state = SimpleNamespace(step=0, beats=[[0, x, y, 0, 0, 0]], thrust_sum=0)
    save_beats(cfg, state.beats)
    if is_frame_due(cfg, 0):
        zero = torch.zeros_like(eel.x_c)
        save_frame(cfg, 0, 0, eel, fluid, force=zero, torque=zero)
    return state


def compute_frame_number(cfg, step):
    return (step - cfg.start_step) * cfg.frames_per_beat // cfg.steps_per_beat


def is_frame_due(cfg, step):
    return compute_frame_number(cfg, step) > max(
        -1, compute_frame_number(cfg, step - 1)
    )


def is_checkpoint_due(cfg, step):
    is_last = step == cfg.n_steps and cfg.checkpoint_every > 0
    return is_last or step % cfg.steps_per_checkpoint == 0


def finish_beat(cfg, state, eel):
    x, y, _ = eel.x_c.tolist()
    speed, angle, thrust = 0, 0, 0
    if cfg.tethered:
        thrust = state.thrust_sum / cfg.steps_per_beat
    else:
        _, x_before, y_before, *_ = state.beats[-1]
        dx, dy = x - x_before, y - y_before
        speed = math.hypot(dx, dy) / cfg.eel_length
        direction = math.degrees(math.atan2(dy, dx))
        angle = math.remainder(direction - cfg.heading, 360)
    beat = state.step // cfg.steps_per_beat
    state.beats.append([beat, x, y, speed, angle, thrust])
    state.thrust_sum = 0
    save_beats(cfg, state.beats)
    return speed, angle, thrust


def stop_if_unstable(eel, force, torque):
    values = [*eel.x_c.tolist(), eel.theta, *force.tolist(), *torque.tolist()]
    if not all(math.isfinite(value) for value in values):
        raise SystemExit(
            "The simulation became unstable: reduce dt, or check rho and mu."
        )


def warn_if_nearly_unstable(cfg, fluid):
    courant = sum(u_i.abs() for u_i in fluid.u).max().item() * cfg.dt / cfg.h
    limit = 1.92 * (cfg.mu / cfg.rho * cfg.dt / cfg.h**2) ** 0.25
    if courant > 0.8 * limit:
        print(
            f"Warning: sum|u| dt/h = {courant:.2f} is near the stability limit "
            f"{limit:.2f}: reduce dt"
        )
