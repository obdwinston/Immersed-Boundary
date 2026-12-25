import argparse

import torch

from solver.config import read_config
from solver.simulation import run_simulation


def main():
    parser = argparse.ArgumentParser(description="Simulate a swimming eel.")
    parser.add_argument(
        "settings",
        nargs="?",
        default="input.toml",
        help="settings file (default: input.toml)",
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="continue from the checkpoint in the output folder",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "mps", "cuda"),
        help="where to run (default: the GPU, if there is one)",
    )
    parser.add_argument(
        "--precision",
        type=int,
        choices=(32, 64),
        help="bits per number in the fluid (default: 32 on a Mac GPU, 64 elsewhere)",
    )
    args = parser.parse_args()
    device = args.device or find_device()
    precision = args.precision or find_precision(device)
    if device == "mps" and precision == 64:
        parser.error("a Mac GPU only supports --precision 32")
    run_simulation(read_config(args.settings), device, precision, args.restart)


def find_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def find_precision(device):
    return 32 if device == "mps" else 64


if __name__ == "__main__":
    main()
