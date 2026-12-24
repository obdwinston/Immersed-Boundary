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
    args = parser.parse_args()
    run_simulation(
        read_config(args.settings), args.device or find_device(), args.restart
    )


def find_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


if __name__ == "__main__":
    main()
