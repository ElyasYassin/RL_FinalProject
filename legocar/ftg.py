"""Follow-the-Gap baseline (Sezer & Gokasan 2012), adapted to this car.

Pure NumPy, so the same controller runs in the 2D simulator, in Isaac Sim and on the
Raspberry Pi. A small grid search over these defaults overfit its tuning courses and
did worse on held-out ones (0 % on narrow courses), so they are hand-set. Input is a scan in the car frame (angles CCW from forward, radians).

Steps: keep the forward field of view; put a "bubble" of zeros around the closest
point, sized for the car's half-width; find the widest run of beams whose range
exceeds a threshold; steer toward the deepest point of that gap, blended with the gap
center. Throttle drops as the chosen heading turns sharper or the path ahead shortens.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FTGConfig:
    fov: float = np.deg2rad(200.0)    # field of view used, centered on forward
    bubble_radius: float = 0.20       # m, car half-width (0.095) plus margin
    gap_threshold: float = 0.55       # m, beams farther than this count as free
    max_range: float = 3.0            # m, clip
    center_weight: float = 0.5        # 0 = aim at the deepest point, 1 = gap center
    steer_gain: float = 1.6           # steer command per radian of target heading
    throttle_fast: float = 0.0        # action units in [-1, 1] (maps to 45 % with 30..60)
    throttle_slow: float = -1.0       # used for sharp turns / short free path
    slow_angle: float = np.deg2rad(35.0)
    slow_range: float = 0.8           # m, free range straight ahead below which to slow


def follow_the_gap(angles: np.ndarray, ranges: np.ndarray, cfg: FTGConfig = FTGConfig()) -> tuple[np.ndarray, dict]:
    """Return the action [steer, throttle] in [-1, 1]^2 and debug info."""
    angles = np.asarray(angles, dtype=np.float64)
    r = np.clip(np.nan_to_num(np.asarray(ranges, dtype=np.float64), nan=cfg.max_range), 0.0, cfg.max_range)
    r = np.where(r <= 0.0, cfg.max_range, r)   # invalid returns read as free (as the sensor reports nothing)

    keep = np.abs(angles) <= 0.5 * cfg.fov
    a, r = angles[keep], r[keep].copy()
    order = np.argsort(a)
    a, r = a[order], r[order]

    # safety bubble around the closest obstacle
    i_min = int(np.argmin(r))
    d_min = r[i_min]
    if d_min < cfg.max_range:
        half_angle = np.arctan2(cfg.bubble_radius, max(d_min, 1e-3))
        r[np.abs(a - a[i_min]) <= half_angle] = 0.0

    free = r > cfg.gap_threshold
    if not free.any():
        return np.array([0.0, cfg.throttle_slow]), {"target": 0.0, "gap": None}

    # widest run of free beams (by angular width)
    edges = np.diff(np.concatenate([[0], free.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    widths = a[ends - 1] - a[starts]
    k = int(np.argmax(widths))
    s, e = starts[k], ends[k]
    deepest = a[s + int(np.argmax(r[s:e]))]
    center = 0.5 * (a[s] + a[e - 1])
    target = (1 - cfg.center_weight) * deepest + cfg.center_weight * center

    steer = float(np.clip(cfg.steer_gain * target, -1.0, 1.0))
    ahead = r[np.abs(a) < np.deg2rad(10)]
    ahead_free = float(ahead.min()) if ahead.size else cfg.max_range
    slow = abs(target) > cfg.slow_angle or ahead_free < cfg.slow_range
    throttle = cfg.throttle_slow if slow else cfg.throttle_fast
    return np.array([steer, throttle]), {"target": target, "gap": (a[s], a[e - 1]), "d_min": d_min}
