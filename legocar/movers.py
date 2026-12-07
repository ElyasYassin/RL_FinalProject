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


class PoliteWalker:
    """A Walker that reacts to the car like a person who has noticed it (T21, opt-in).

    It walks the same stretch at the same speed as the Walker it wraps, but its position is state,
    advanced by update() once per control step, so it can react: when the car is ahead of it (in its
    walking direction) within react_dist and roughly in its lane, it steps towards its own wall (up to
    off_max) and slows down linearly, standing still when the car is within stop_dist. It resumes when
    the car has passed or moved away. Only the 2D env uses it (Isaac and eval_guard_2d keep Walker).
    """

    def __init__(self, wk: Walker, off_max: float, react_dist: float, stop_dist: float, side_speed: float = 0.3):
        self.wk, self.off_max = wk, off_max
        self.react_dist, self.stop_dist, self.side_speed = react_dist, stop_dist, side_speed
        L = wk.s1 - wk.s0
        u = wk.phase % 1.0
        self.s = wk.s0 + L * (1.0 - abs(2.0 * u - 1.0))
        self.dir = 1.0 if u < 0.5 else -1.0
        self.offset = wk.offset
        self.yielding = False

    def _frame(self):
        th = float(np.interp(self.s, self.wk.cs, self.wk.tan))
        p = np.array([np.interp(self.s, self.wk.cs, self.wk.cl[:, 0]), np.interp(self.s, self.wk.cs, self.wk.cl[:, 1])])
        n = np.array([-np.sin(th), np.cos(th)])
        return p + self.offset * n, th, n

    def update(self, dt: float, car_xy: np.ndarray) -> None:
        c, th, n = self._frame()
        fwd = self.dir * np.array([np.cos(th), np.sin(th)])
        rel = np.asarray(car_xy, dtype=float) - c
        ahead, lateral = float(rel @ fwd), float(rel @ n)
        self.yielding = 0.0 < ahead < self.react_dist and abs(lateral) < 0.6
        v = self.wk.speed
        if self.yielding:
            v *= float(np.clip((ahead - self.stop_dist) / max(self.react_dist - self.stop_dist, 1e-6), 0.0, 1.0))
            target = np.sign(self.offset or 1.0) * self.off_max          # towards its own wall
            self.offset += float(np.clip(target - self.offset, -self.side_speed * dt, self.side_speed * dt))
        self.s += self.dir * v * dt
        if self.s >= self.wk.s1:
            self.s, self.dir = 2 * self.wk.s1 - self.s, -1.0
        elif self.s <= self.wk.s0:
            self.s, self.dir = 2 * self.wk.s0 - self.s, 1.0

    def center(self, t: float = 0.0) -> np.ndarray:
        return self._frame()[0]

    def heading_at(self, t: float = 0.0) -> float:
        return float(np.interp(self.s, self.wk.cs, self.wk.tan))

    def segments(self, t: float = 0.0) -> np.ndarray:
        cx, cy = self.center()
        return box_segments(float(cx), float(cy), self.heading_at(), CART[0], CART[1])

    def info(self) -> dict:
        return self.wk.info() | {"kind": "polite_walker", "react_dist": round(self.react_dist, 2),
                                 "stop_dist": round(self.stop_dist, 2)}


def make_polite(walkers: list, course, frac: float, rng: np.random.Generator) -> list:
    """Each walker becomes a PoliteWalker with probability frac (the rest stay blind, like someone
    looking at a phone). react_dist 0.8-1.5 m, stop_dist 0.4-0.7 m."""
    off_max = max(0.0, 0.5 * course.width - 0.5 * CART[1] - WALL_GAP)
    out = []
    for wk in walkers:
        if isinstance(wk, Walker) and rng.random() < frac:
            out.append(PoliteWalker(wk, off_max, float(rng.uniform(0.8, 1.5)), float(rng.uniform(0.4, 0.7))))
        else:
            out.append(wk)
    return out
