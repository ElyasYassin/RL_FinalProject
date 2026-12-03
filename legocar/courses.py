"""Random corridor courses with box obstacles.

A course is a smooth centerline (straights joined by circular arcs) with walls offset
by half the corridor width on each side, a wall closing the start, and box obstacles
that block part of the corridor but always leave a gap the car fits through.

Progress is measured as arc length along the centerline.

Feasibility note: the car's minimum turning radius is about 0.6 m. Arcs tighter than
that are only passable by using the corridor width, so the "narrow" preset is meant to
be hard and some of its courses may be impossible for any controller.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import box_segments


@dataclass(frozen=True)
class CourseConfig:
    width: tuple[float, float] = (0.85, 1.5)        # corridor width range, m
    straight: tuple[float, float] = (0.6, 2.0)      # straight length range, m
    arc_radius: tuple[float, float] = (0.45, 1.5)   # centerline arc radius range, m
    arc_angle_deg: tuple[float, float] = (30.0, 110.0)
    length: tuple[float, float] = (8.0, 14.0)       # total centerline length, m
    obstacle_density: float = 0.25                  # boxes per meter
    obstacle_size: tuple[float, float] = (0.15, 0.35)
    obstacle_spacing: float = 1.5                   # min arc distance between boxes, m
    min_gap: float = 0.40                           # free gap next to a box, m (car is 0.19 wide)
    max_heading_deg: float = 160.0                  # cap on accumulated turning, avoids spirals


PRESETS = {
    "train": CourseConfig(),
    "narrow": CourseConfig(width=(0.70, 0.90), straight=(0.5, 1.2), arc_radius=(0.40, 0.75),
                           arc_angle_deg=(70.0, 110.0), length=(7.0, 10.0),
                           obstacle_density=0.1, min_gap=0.40),
    "empty": CourseConfig(obstacle_density=0.0),
}


@dataclass
class Course:
    centerline: np.ndarray      # (M, 2)
    s: np.ndarray               # (M,) cumulative arc length
    tangent: np.ndarray         # (M,) heading of the centerline
    width: float
    walls: np.ndarray           # (S, 2, 2) wall segments
    obstacles: np.ndarray       # (K, 2, 2) obstacle segments
    boxes: list = field(default_factory=list)  # (cx, cy, theta, sx, sy) for rendering

    @property
    def length(self) -> float:
        return float(self.s[-1])

    @property
    def segments(self) -> np.ndarray:
        if len(self.obstacles) == 0:
            return self.walls
        return np.concatenate([self.walls, self.obstacles], axis=0)

    def project(self, xy: np.ndarray, hint: int | None = None, window: int = 40) -> tuple[int, float, float]:
        """Nearest centerline sample to xy: (index, arc length, signed lateral offset).

        With `hint`, only samples near the previous index are searched, so progress
        cannot jump between parts of the course that pass close to each other.
        """
        lo, hi = 0, len(self.s)
        if hint is not None:
            lo, hi = max(0, hint - window), min(len(self.s), hint + window + 1)
        d = np.linalg.norm(self.centerline[lo:hi] - xy, axis=1)
        i = lo + int(np.argmin(d))
        th = self.tangent[i]
        rel = xy - self.centerline[i]
        along = rel[0] * np.cos(th) + rel[1] * np.sin(th)
        lateral = -rel[0] * np.sin(th) + rel[1] * np.cos(th)
        s = float(np.clip(self.s[i] + along, 0.0, self.s[-1]))
        return i, s, float(lateral)


def _centerline(rng: np.random.Generator, cfg: CourseConfig, width: float):
    pts = [np.zeros(2)]
    heads = [0.0]
    pos, th, total = np.zeros(2), 0.0, 0.0
    target = rng.uniform(*cfg.length)
    max_th = np.deg2rad(cfg.max_heading_deg)
    step = 0.05
    piece = 0
    while total < target:
        if piece % 2 == 0:  # straight
            L = rng.uniform(*cfg.straight)
            n = max(1, int(np.ceil(L / step)))
            for _ in range(n):
                pos = pos + (L / n) * np.array([np.cos(th), np.sin(th)])
                pts.append(pos.copy()); heads.append(th)
            total += L
        else:  # arc, turning back toward 0 if heading is near the cap
            r = rng.uniform(max(cfg.arc_radius[0], 0.5 * width + 0.05), max(cfg.arc_radius[1], 0.5 * width + 0.1))
            ang = np.deg2rad(rng.uniform(*cfg.arc_angle_deg))
            sign = rng.choice([-1.0, 1.0])
            if abs(th + sign * ang) > max_th:
                sign = -sign
            if abs(th + sign * ang) > max_th:
                ang = max_th - abs(th)
                sign = -np.sign(th) if th != 0 else 1.0
            L = r * ang
            n = max(2, int(np.ceil(L / step)))
            dth = sign * ang / n
            for _ in range(n):
                # exact chord of an arc step
                pos = pos + 2 * r * np.sin(abs(dth) / 2) * np.array([np.cos(th + dth / 2), np.sin(th + dth / 2)])
                th = th + dth
                pts.append(pos.copy()); heads.append(th)
            total += L
        piece += 1
    pts = np.array(pts)
    heads = np.array(heads)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return pts, s, heads


def _self_clear(pts: np.ndarray, s: np.ndarray, width: float) -> bool:
    """Reject centerlines whose distant parts come close enough for walls to overlap."""
    sub = slice(None, None, 3)
    p, ss = pts[sub], s[sub]
    d = np.linalg.norm(p[:, None] - p[None, :], axis=2)
    far = np.abs(ss[:, None] - ss[None, :]) > (np.pi * 0.5 * width + 1.0)
    return not np.any(far & (d < width + 0.25))


def _walls(pts: np.ndarray, heads: np.ndarray, width: float) -> np.ndarray:
    n = np.stack([-np.sin(heads), np.cos(heads)], axis=1)
    left = pts + 0.5 * width * n
    right = pts - 0.5 * width * n
    segs = [np.stack([left[:-1], left[1:]], axis=1),
            np.stack([right[:-1], right[1:]], axis=1),
            np.array([[left[0], right[0]]])]  # wall closing the start
    walls = np.concatenate(segs, axis=0)
    # merge collinear runs along straights to keep the segment count low
    return _merge_collinear(walls)


def _merge_collinear(segs: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    out = [segs[0].copy()]
    for a, b in segs[1:]:
        p0, p1 = out[-1]
        if np.allclose(p1, a, atol=1e-9):
            d0 = p1 - p0
            d1 = b - a
            if abs(d0[0] * d1[1] - d0[1] * d1[0]) < tol * np.linalg.norm(d0) * np.linalg.norm(d1) and d0 @ d1 > 0:
                out[-1][1] = b
                continue
        out.append(np.array([a, b]))
    return np.array(out)


def _obstacles(rng, cfg: CourseConfig, pts, s, heads, width):
    boxes, segs = [], []
    n = rng.poisson(cfg.obstacle_density * s[-1])
    placed = []
    half = 0.5 * width
    for _ in range(n * 4):
        if len(boxes) >= n:
            break
        s0 = rng.uniform(1.5, s[-1] - 1.0)
        if any(abs(s0 - q) < cfg.obstacle_spacing for q in placed):
            continue
        sx, sy = rng.uniform(*cfg.obstacle_size, size=2)
        b = 0.5 * sy                      # half-extent across the corridor
        lo = b - half + cfg.min_gap       # |offset| needed to leave min_gap on the far side
        hi = half - b                     # box must stay inside the corridor
        if lo > hi:
            continue
        off = rng.uniform(max(lo, 0.0), hi) * rng.choice([-1.0, 1.0])
        i = int(np.searchsorted(s, s0))
        th = heads[i]
        c = pts[i] + off * np.array([-np.sin(th), np.cos(th)])
        box = (c[0], c[1], th, sx, sy)
        boxes.append(box)
        segs.append(box_segments(*box))
        placed.append(s0)
    obs = np.concatenate(segs, axis=0) if segs else np.zeros((0, 2, 2))
    return boxes, obs


def generate_course(rng: np.random.Generator, cfg: CourseConfig | str = "train", max_tries: int = 200) -> Course:
    if isinstance(cfg, str):
        cfg = PRESETS[cfg]
    for _ in range(max_tries):
        width = rng.uniform(*cfg.width)
        pts, s, heads = _centerline(rng, cfg, width)
        if not _self_clear(pts, s, width):
            continue
        walls = _walls(pts, heads, width)
        boxes, obs = _obstacles(rng, cfg, pts, s, heads, width)
        return Course(pts, s, heads, width, walls, obs, boxes)
    raise RuntimeError("could not generate a non-overlapping course")
