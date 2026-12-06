"""Moving obstacles: 0.30 x 0.30 m carts (a cardboard box on a dolly, 0.36 m tall, so the lidar
sees it), of two kinds:

- Mover: crosses the corridor back and forth at one point along the course,
      center(t) = c + n * A * sin(2 pi t / T + phase),    peak speed = 2 pi A / T
- Walker (T20): walks back and forth ALONG the corridor, like a person pacing a hallway: constant
  speed along the centerline between s0 and s1, keeping `offset` to one side (so there is room
  to pass on the other side), turning round at the ends. It follows the curves.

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

    def heading_at(self, t: float) -> float:
        return self.heading

    def segments(self, t: float) -> np.ndarray:
        cx, cy = self.center(t)
        return box_segments(float(cx), float(cy), self.heading, CART[0], CART[1])

    def info(self) -> dict:
        return {"kind": "crossing", "s": round(self.s, 2), "amp_m": round(self.amp, 3), "period_s": round(self.period, 2),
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


@dataclass
class Walker:
    cl: np.ndarray              # course centerline (M, 2)
    cs: np.ndarray              # its arc length (M,)
    tan: np.ndarray             # its heading, unwrapped (M,)
    s0: float                   # one end of the walk (m along the centerline)
    s1: float                   # the other end
    offset: float               # to the left of the centerline (m), negative = right
    speed: float                # m/s
    phase: float                # where in the walk it starts, 0..1 of a round trip

    def _s(self, t: float) -> float:
        L = self.s1 - self.s0
        u = (t * self.speed / (2.0 * L) + self.phase) % 1.0
        return self.s0 + L * (1.0 - abs(2.0 * u - 1.0))      # triangle wave: out and back

    def heading_at(self, t: float) -> float:
        return float(np.interp(self._s(t), self.cs, self.tan))

    def center(self, t: float) -> np.ndarray:
        s = self._s(t)
        th = np.interp(s, self.cs, self.tan)
        p = np.array([np.interp(s, self.cs, self.cl[:, 0]), np.interp(s, self.cs, self.cl[:, 1])])
        return p + self.offset * np.array([-np.sin(th), np.cos(th)])

    def segments(self, t: float) -> np.ndarray:
        cx, cy = self.center(t)
        return box_segments(float(cx), float(cy), self.heading_at(t), CART[0], CART[1])

    def info(self) -> dict:
        return {"kind": "walker", "s0": round(self.s0, 2), "s1": round(self.s1, 2), "offset_m": round(self.offset, 3),
                "speed_mps": round(self.speed, 3), "phase": round(self.phase, 3)}


PASS_GAP = 0.40                # free width left beside a walker for the car (0.19 m, Isaac wheels 0.25 m)


def place_walkers(course, n: int, speed: float, rng: np.random.Generator, span: tuple[float, float] = (1.5, 2.5),
                  start_clear: float = 1.4, end_clear: float = 0.6) -> list[Walker]:
    """n walkers on separate stretches of the course, each 1.5-2.5 m long, starting at least start_clear m
    along the course (the car starts at 0.35 m), keeping to a random side with PASS_GAP free on the other,
    and staying 0.3 m clear of the static boxes. Fewer than n if they don't fit."""
    if n <= 0:
        return []
    L, w = course.length, course.width
    tan = np.unwrap(course.tangent)
    half_free = 0.5 * w - 0.5 * CART[1]                     # centre-to-wall room for the cart's centre
    off_hi = max(0.0, half_free - WALL_GAP)
    off_lo = min(off_hi, max(0.0, PASS_GAP - half_free))      # the other side keeps PASS_GAP
    walkers: list[Walker] = []
    for _ in range(n):
        for _try in range(40):
            length = float(rng.uniform(*span))
            lo_s, hi_s = start_clear + 0.5 * CART[0], L - end_clear - 0.5 * CART[0] - length
            if hi_s <= lo_s:
                break
            s0 = float(rng.uniform(lo_s, hi_s))
            s1 = s0 + length
            if any(s0 < wk.s1 + 0.5 and s1 > wk.s0 - 0.5 for wk in walkers):
                continue                                      # overlaps another walker's stretch
            off = float(rng.uniform(off_lo, off_hi)) * (1 if rng.random() < 0.5 else -1)
            wk = Walker(course.centerline.astype(float), course.s.astype(float), tan, s0, s1, off, float(speed),
                        float(rng.uniform(0, 1)))
            T = 2 * length / speed
            if len(course.obstacles) and min(_seg_dist(wk.center(tt), course.obstacles) for tt in np.linspace(0, T, 40)) < 0.3:
                continue                                      # would walk into a static box
            walkers.append(wk)
            break
    return walkers


def all_segments(movers: list, t: float) -> np.ndarray:
    return np.concatenate([m.segments(t) for m in movers]) if movers else np.zeros((0, 2, 2))
