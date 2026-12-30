from dataclasses import asdict
from types import SimpleNamespace

import torch

MAY_CHANGE = ("cfl", "n_beats", "checkpoint_every", "out_dir", "log_per_beat")


def save_checkpoint(cfg, state, fluid, eel):
    unfinished = cfg.paths.checkpoint.with_suffix(".unfinished")
    contents = {
        "settings": {**asdict(cfg), "dt": cfg.dt},
        "state": vars(state),
        **fluid.copy_state(),
        "x_c": eel.x_c,
        "theta": eel.theta,
        "steering": eel.steering,
    }
    torch.save(contents, unfinished)
    unfinished.replace(cfg.paths.checkpoint)


def read_checkpoint(cfg, fluid, eel):
    path = cfg.paths.checkpoint
    if not path.exists():
        raise SystemExit(f"Cannot restart: there is no {path}")
    contents = torch.load(path, map_location="cpu")
    now = {**asdict(cfg), "dt": cfg.dt}
    saved = {"levels": 0, "ratio": 2, "scheme": "central", **contents["settings"]}
    changed = [
        name
        for name, value in saved.items()
        if name not in MAY_CHANGE and value != now[name]
    ]
    if changed:
        raise SystemExit(
            f"Cannot restart: these settings differ from {path}: {', '.join(changed)}"
        )
    fluid.restore_state(contents)
    eel.x_c, eel.theta = contents["x_c"].to(eel.x_c), contents["theta"]
    eel.steering = contents.get("steering", eel.steering)
    return SimpleNamespace(**contents["state"])
