import argparse
import contextlib
import io
import tempfile
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import numpy as np

from main import find_device, find_precision
from solver.config import Config
from solver.simulation import run_simulation

COARSE = Config(
    nx=64,
    ny=32,
    nz=16,
    lx=1.0,
    kernel=4,
    symmetric=True,
    rho=1.0,
    mu=0.001,
    width=0.04,
    height=0.04,
    eel_length=0.4,
    head_x=0.3,
    head_y=0.25,
    heading=180.0,
    tethered=False,
    curv_head=4.0,
    curv_tail=16.0,
    waves=1.0,
    freq=1.0,
    phase0=0.0,
    ramp_beats=0.2,
    steer_gain=0.0,
    dt=0.004,
    n_beats=0.4,
    checkpoint_every=0.2,
    out_dir="",
    frames_per_beat=10,
    output_start=0.0,
    save_vorticity=True,
    save_velocity=True,
    save_pressure=True,
    log_per_beat=0,
)
CASES = {
    "free": {},
    "free, 6-point kernel": {"kernel": 6},
    "tethered": {"tethered": True, "heading": 30.0, "head_x": 0.7},
    "steered": {"steer_gain": 3.0, "n_beats": 4.4},
}
POSITION_AFTER_TWO_BEATS = 0.442492, 0.252088
BAD_SETTINGS = {
    "nx": 0,
    "ny": 32.5,
    "nz": 7,
    "lx": "1",
    "kernel": 5,
    "mu": 0.0,
    "dt": 1.0,
    "height": 0.2,
    "tethered": 1,
}


def main():
    parser = argparse.ArgumentParser(description="Check the solver on a coarse grid.")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--precision", type=int, choices=(32, 64))
    args = parser.parse_args()
    device = args.device or find_device()
    precision = args.precision or find_precision(device)
    run_case = partial(run_coarse_case, device, precision)
    tolerance = 2e-3 if precision == 32 else 1e-6

    with tempfile.TemporaryDirectory() as folder:
        for label, changes in CASES.items():
            cfg = replace(COARSE, **changes)
            whole = run_case(replace(cfg, symmetric=False), folder, "whole")
            half = run_case(cfg, folder, "half")
            check_results(f"{label}: symmetric run = full run", whole, half, tolerance)

            run_case(replace(cfg, n_beats=cfg.n_beats / 2), folder, "restarted")
            restarted = run_case(cfg, folder, "restarted", restart=True)
            check_results(
                f"{label}: restarted run = one run", half, restarted, tolerance
            )

        run_case(replace(COARSE, n_beats=2.0), folder, "long")
        swim = np.loadtxt(Path(folder, "long", "swim.csv"), delimiter=",", skiprows=1)
        expected = {"position": np.array(POSITION_AFTER_TWO_BEATS)}
        found = {"position": swim[-1, 1:3]}
        check_results("position after two beats", expected, found, max(tolerance, 1e-5))

    for name, value in BAD_SETTINGS.items():
        check_rejected(name, value)
    print("All checks passed.")


def run_coarse_case(device, precision, cfg, folder, name, restart=False):
    out_dir = Path(folder, name)
    with contextlib.redirect_stdout(io.StringIO()):
        run_simulation(replace(cfg, out_dir=str(out_dir)), device, precision, restart)
    return read_frames(out_dir / "frames", planes=cfg.nz // 2 + 1)


def read_frames(folder, planes):
    results = {}
    for path in sorted(folder.glob("*.npy")):
        results.setdefault(path.stem[:-6], []).append(np.load(path)[:planes])
    for path in sorted(folder.glob("*.npz")):
        for name, value in np.load(path).items():
            results.setdefault(name, []).append(value)
    return {name: np.array(values) for name, values in results.items()}


def check_results(label, expected, found, tolerance):
    assert expected.keys() == found.keys(), label
    difference = max(
        compute_difference(expected[name], found[name]) for name in expected
    )
    print(f"{label:46s} difference {difference:.0e}", flush=True)
    if not difference <= tolerance:
        raise SystemExit(f"Failed: more than {tolerance:.0e}")


def compute_difference(expected, found):
    assert expected.shape == found.shape
    return np.abs(expected - found).max() / max(np.abs(expected).max(), 1e-6)


def check_rejected(name, value):
    try:
        Config(**{**asdict(COARSE), name: value})
    except SystemExit as error:
        print(f"{name} = {value!r} is rejected: {error}")
    else:
        raise SystemExit(f"Failed: {name} = {value!r} was accepted")


if __name__ == "__main__":
    main()
