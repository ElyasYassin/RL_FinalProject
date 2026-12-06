"""Moving obstacles: carts that slide back and forth across the corridor.

Each mover is a 0.30 x 0.30 m cart (a cardboard box on a dolly, 0.36 m tall, so the lidar sees
it) that crosses the corridor at one point along the course:

    center(t) = c + n * A * sin(2 pi t / T + phase),    peak speed = 2 pi A / T

Positions are a pure function of time, so every simulator sees the same motion: the 2D
training env (LegoCarEnv(movers=...), off by default), the 2D reference run and Isaac
(isaac/movers.py authors them as kinematic rigid bodies). numpy only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import box_segments

CART = (0.30, 0.30, 0.36)      # along the corridor, across, height (m)
WALL_GAP = 0.04                # closest the cart gets to a wall (m)


@dataclass
class Mover:
    s: float                    # where it crosses, as distance along the centerline (m)
    c: np.ndarray               # crossing center (x, y)
    n: np.ndarray               # unit vector across the corridor
    heading: float              # corridor direction (rad)
    amp: float                  # half the travel (m)
    period: float               # s
    phase: float                # rad

    def center(self, t: float) -> np.ndarray:
        return self.c + self.n * self.amp * np.sin(2 * np.pi * t / self.period + self.phase)

    def segments(self, t: float) -> np.ndarray:
        cx, cy = self.center(t)
        return box_segments(float(cx), float(cy), self.heading, CART[0], CART[1])

    def info(self) -> dict:
        return {"s": round(self.s, 2), "amp_m": round(self.amp, 3), "period_s": round(self.period, 2),
                "peak_speed_mps": round(2 * np.pi * self.amp / self.period, 3), "phase": round(self.phase, 3)}


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _seg_dist(p, segs):
    if len(segs) == 0:
        return np.inf
    a, b = segs[:, 0], segs[:, 1]
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
    return float(np.min(np.linalg.norm(a + t[:, None] * ab - p, axis=1)))


def place_movers(course, n: int, speed: float, rng: np.random.Generator) -> list[Mover]:
    """n crossing points on straight stretches, away from the start, the finish and the static boxes."""
    if n <= 0:
        return []
    L = course.length
    cands = []
    for s in np.arange(1.2, L - 0.8, 0.05):
        i, i0, i1 = (int(np.clip(np.searchsorted(course.s, v), 0, len(course.s) - 1)) for v in (s, s - 0.5, s + 0.5))
        if abs(_wrap(course.tangent[i1] - course.tangent[i0])) > 0.15:
            continue                                    # not straight here
        if _seg_dist(course.centerline[i], course.obstacles) < 0.9:
            continue                                    # too close to a static box
        cands.append((s, i))
    if not cands:
        return []
    picked = []
    for k in range(n):                                  # spread out: nearest candidate to evenly spaced targets
        target = 1.2 + (L - 2.0) * (k + 1) / (n + 1)
        free = [c for c in cands if all(abs(c[0] - p[0]) > 1.0 for p in picked)]
        if not free:
            break
        picked.append(min(free, key=lambda c: abs(c[0] - target)))
    amp = max(0.05, 0.5 * course.width - 0.5 * CART[1] - WALL_GAP)
    movers = []
    for s, i in sorted(picked):
        th = float(course.tangent[i])
        movers.append(Mover(s=float(s), c=course.centerline[i].astype(float), n=np.array([-np.sin(th), np.cos(th)]),
                            heading=th, amp=amp, period=2 * np.pi * amp / speed, phase=float(rng.uniform(0, 2 * np.pi))))
    return movers


def all_segments(movers: list[Mover], t: float) -> np.ndarray:
    return np.concatenate([m.segments(t) for m in movers]) if movers else np.zeros((0, 2, 2))
