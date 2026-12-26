from dataclasses import asdict
from types import SimpleNamespace

import torch

MAY_CHANGE = ("n_beats", "checkpoint_every", "out_dir", "log_per_beat")


def save_checkpoint(cfg, state, fluid, eel):
    unfinished = cfg.paths.checkpoint.with_suffix(".unfinished")
    contents = {
        "settings": asdict(cfg),
        "state": vars(state),
        "u": [u_i.clone() for u_i in fluid.u],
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
    saved = torch.load(path, map_location="cpu")
    now = asdict(cfg)
    changed = [
        name
        for name, value in saved["settings"].items()
        if name not in MAY_CHANGE and value != now[name]
    ]
    if changed:
        raise SystemExit(
            f"Cannot restart: these settings differ from {path}: {', '.join(changed)}"
        )
    fluid.u = [field.to(u_i) for field, u_i in zip(saved["u"], fluid.u)]
    eel.x_c, eel.theta = saved["x_c"].to(eel.x_c), saved["theta"]
    eel.steering = saved.get("steering", eel.steering)
    return SimpleNamespace(**saved["state"])
