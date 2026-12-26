def compute_half_thickness(s, size):
    return 0.5 * size * s**0.5 * (1 - s) / ((1 / 3) ** 0.5 * 2 / 3)


def compute_curvature_amplitude(cfg, s):
    return cfg.curv_head + (cfg.curv_tail - cfg.curv_head) * s
