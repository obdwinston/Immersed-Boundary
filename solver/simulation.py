import math
from types import SimpleNamespace

import torch

from solver.checkpoint import read_checkpoint, save_checkpoint
from solver.eel import Eel
from solver.fluid import Fluid
from solver.output import (
    ProgressTable,
    print_finish,
    print_summary,
    print_warning,
    save_beats,
    save_frame,
    save_settings,
    set_up_output,
)
from solver.placement import describe_free_turn, find_turn_limit, plan_first_beat
from solver.refined import RefinedFluid
from solver.timestep import advance_step

STILL_SPEED = 0.001


@torch.inference_mode()
def run_simulation(cfg, device, precision, restart=False):
    kind = RefinedFluid if cfg.levels > 0 else Fluid
    dtype = torch.float32 if precision == 32 else torch.float64
    fluid, eel = kind(cfg, device, dtype), Eel(cfg, device, dtype)
    if cfg.levels > 0:
        plan_first_beat(cfg, eel)
    fluid.follow_eel(0, eel)
    print_summary(cfg, device, precision, eel)
    if cfg.levels > 0 and not cfg.tethered:
        warn_if_turns_are_limited(cfg, eel)

    if restart:
        state = read_checkpoint(cfg, fluid, eel)
    else:
        state = set_up_state(cfg, fluid, eel)
    save_settings(cfg)
    table = ProgressTable(cfg, state.step)

    for step in range(state.step + 1, cfg.n_steps + 1):
        t = step * cfg.dt
        fluid.follow_eel(t, eel)
        x_before = eel.x_c
        force, torque = advance_step(cfg, t, fluid, eel)
        stop_if_unstable(cfg, eel, x_before, force, torque)
        state.step = step
        state.thrust_sum -= (force @ eel.heading).item()

        if is_frame_due(cfg, step):
            number = compute_frame_number(cfg, step)
            save_frame(cfg, number, t, fluid, eel, force, torque)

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

    print_finish(cfg)


def warn_if_turns_are_limited(cfg, eel):
    limit = find_turn_limit(cfg, eel)
    if limit < 90:
        print_warning(
            f"the run stops if the eel turns more than about {limit} degrees: "
            + describe_free_turn(cfg)
        )


def set_up_state(cfg, fluid, eel):
    set_up_output(cfg)
    x, y, _ = eel.x_c.tolist()
    state = SimpleNamespace(step=0, beats=[[0, x, y, 0, 0, 0]], thrust_sum=0)
    save_beats(cfg, state.beats)
    if is_frame_due(cfg, 0):
        zero = torch.zeros_like(eel.x_c)
        save_frame(cfg, 0, 0, fluid, eel, force=zero, torque=zero)
    return state


def compute_frame_number(cfg, step):
    return (step - cfg.start_step) * cfg.frames_per_beat // cfg.steps_per_beat


def is_frame_due(cfg, step):
    if step <= cfg.start_step:
        return step == cfg.start_step
    return compute_frame_number(cfg, step) > compute_frame_number(cfg, step - 1)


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
        if speed > STILL_SPEED:
            direction = math.degrees(math.atan2(dy, dx))
            angle = math.remainder(direction - cfg.heading, 360)
    beat = state.step // cfg.steps_per_beat
    state.beats.append([beat, x, y, speed, angle, thrust])
    state.thrust_sum = 0
    save_beats(cfg, state.beats)
    return speed, angle, thrust


def stop_if_unstable(cfg, eel, x_before, force, torque):
    values = [*eel.x_c.tolist(), eel.theta, *force.tolist(), *torque.tolist()]
    is_finite = all(math.isfinite(value) for value in values)
    if not is_finite or math.dist(eel.x_c, x_before) > cfg.eel_length:
        raise SystemExit("The run became unstable: reduce cfl, or check rho and mu")


def warn_if_nearly_unstable(cfg, fluid):
    courant = fluid.compute_top_speed() * cfg.dt / cfg.h_p
    diffusion = cfg.mu / cfg.rho * cfg.dt / cfg.h_p**2
    if cfg.scheme == "quick":
        limit = 0.79 + 1.45 * diffusion**0.5
        if cfg.levels > 0:
            limit = min(limit, 2 - (8 if cfg.nz == 1 else 12) * diffusion)
    else:
        limit = 1.92 * diffusion**0.25
    if courant > 0.8 * limit:
        print_warning(
            f"sum|u| dt/h = {courant:.2f} is near the stability limit "
            f"{limit:.2f}: reduce cfl"
        )
