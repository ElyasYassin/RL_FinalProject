"""Pure-pursuit path follower with a simple obstacle-avoiding path.

Not a baseline for the paper (it knows the map); used to drive demos and to check
that the Isaac Sim car follows the same paths as the 2D model. The path is the course
centerline, shifted toward the free side around each box.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .courses import Course


def planned_path(course: Course, sigma: float = 0.45) -> np.ndarray:
    """Centerline shifted laterally around boxes. Returns (M, 2) points."""
    half = 0.5 * course.width
    offset = np.zeros(len(course.s))
    weight = np.zeros(len(course.s))
    for cx, cy, th, sx, sy in course.boxes:
        i, s_b, l_b = course.project(np.array([cx, cy]))
        b = 0.5 * np.hypot(sx, sy)            # conservative half-extent
        if l_b > 0:
            center = 0.5 * (-half + (l_b - b))
        else:
            center = 0.5 * ((l_b + b) + half)
        w = np.exp(-0.5 * ((course.s - s_b) / sigma) ** 2)
        offset += w * center
        weight += w
    offset = np.where(weight > 1e-3, offset / np.maximum(weight, 1.0), 0.0)
    n = np.stack([-np.sin(course.tangent), np.cos(course.tangent)], axis=1)
    return course.centerline + offset[:, None] * n


@dataclass
class PursuitConfig:
    lookahead: float = 0.45          # m
    max_curvature: float = 1.68      # 1/m, full-lock curvature of the car
    wheelbase: float = 0.24
    throttle_fast: float = 0.0       # action units (45 % with the 30..60 % map)
    throttle_slow: float = -0.6
    slow_curvature: float = 0.9      # 1/m


class PurePursuit:
    def __init__(self, path: np.ndarray, cfg: PursuitConfig = PursuitConfig()):
        self.path = path
        self.s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        self.cfg = cfg
        self._i = 0

    def __call__(self, x: float, y: float, theta: float) -> np.ndarray:
        """Action for a car whose axle midpoint is at (x, y) with heading theta."""
        c = self.cfg
        # rear axle is the pure-pursuit reference point
        rx, ry = x - 0.5 * c.wheelbase * np.cos(theta), y - 0.5 * c.wheelbase * np.sin(theta)
        lo, hi = max(0, self._i - 20), min(len(self.path), self._i + 80)
        d = np.linalg.norm(self.path[lo:hi] - np.array([rx, ry]), axis=1)
        self._i = lo + int(np.argmin(d))
        j = int(np.searchsorted(self.s, self.s[self._i] + c.lookahead + 0.5 * c.wheelbase))
        j = min(j, len(self.path) - 1)
        tx, ty = self.path[j]
        alpha = np.arctan2(ty - ry, tx - rx) - theta
        ld = max(np.hypot(tx - rx, ty - ry), 1e-3)
        kappa = 2.0 * np.sin(alpha) / ld
        steer = float(np.clip(kappa / c.max_curvature, -1.0, 1.0))
        throttle = c.throttle_slow if abs(kappa) > c.slow_curvature else c.throttle_fast
        return np.array([steer, throttle])
