import argparse

import torch

from solver.config import read_config
from solver.simulation import run_simulation


def main():
    args = read_arguments()
    cfg = read_config(args.settings)
    run_simulation(cfg, args.device, args.precision, args.restart)


def read_arguments():
    parser = argparse.ArgumentParser(description="Simulate a swimming eel.")
    add = parser.add_argument
    add(
        "settings",
        nargs="?",
        default="input.toml",
        help="settings file (default: input.toml)",
    )
    add(
        "--restart",
        action="store_true",
        help="continue from the checkpoint in the output folder",
    )
    add(
        "--device",
        choices=("cpu", "mps", "cuda"),
        help="where to run (default: the GPU, if there is one)",
    )
    add(
        "--precision",
        type=int,
        choices=(32, 64),
        help="bits per number in the fluid (default: 32 on a Mac GPU, 64 elsewhere)",
    )
    args = parser.parse_args()
    args.device = args.device or find_device()
    args.precision = args.precision or find_precision(args.device)
    if args.device == "mps" and args.precision == 64:
        parser.error("a Mac GPU only supports --precision 32")
    return args


def find_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def find_precision(device):
    return 32 if device == "mps" else 64


if __name__ == "__main__":
    main()
