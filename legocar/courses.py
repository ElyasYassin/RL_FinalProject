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
    # T25: gates, walls across the corridor with one opening (like a gap between two things in a room). Off by default.
    gate_density: float = 0.0                       # gates per meter
    gate_gap: tuple[float, float] = (0.32, 0.50)    # opening width, m (the car is 0.19 wide)
    gate_spacing: float = 1.8                       # min arc distance between a gate and any other gate or box, m


PRESETS = {
    "train": CourseConfig(),
    "narrow": CourseConfig(width=(0.70, 0.90), straight=(0.5, 1.2), arc_radius=(0.40, 0.75),
                           arc_angle_deg=(70.0, 110.0), length=(7.0, 10.0),
                           obstacle_density=0.1, min_gap=0.40),
    "empty": CourseConfig(obstacle_density=0.0),
    # T22: corridors like the passages at home (0.6-0.85 m measured by the car's lidar), bends of 0.6-0.95 m
    # radius (the car turns at 0.6 m at full lock), small boxes that leave at least 0.32 m (the car is 0.19 m wide).
    # Without boxes the T8 policy already got 97 % here (40 episodes, calibrated sim): narrowness alone is easy.
    "tight": CourseConfig(width=(0.55, 0.75), straight=(0.5, 1.5), arc_radius=(0.6, 0.95), arc_angle_deg=(60.0, 110.0),
                          length=(7.0, 10.0), obstacle_density=0.2, obstacle_size=(0.10, 0.30), obstacle_spacing=1.2,
                          min_gap=0.32),
    # T20: a long hallway (wide, long straights, gentle bends, few boxes) for carts walking along it
    "hallway": CourseConfig(width=(1.0, 1.2), straight=(1.8, 3.0), arc_radius=(0.9, 1.5), arc_angle_deg=(30.0, 80.0),
                            length=(9.0, 12.0), obstacle_density=0.04),
    # T25: like the room at home (2026-12-06 drives): open floor with many small things (cans 6-7 cm up to boxes) to
    # weave between; the car drove straight at a can with room beside it.
    "clutter": CourseConfig(width=(1.0, 1.6), straight=(0.8, 2.0), arc_radius=(0.8, 1.5), arc_angle_deg=(30.0, 90.0),
                            length=(8.0, 12.0), obstacle_density=0.8, obstacle_size=(0.06, 0.20), obstacle_spacing=0.45,
                            min_gap=0.30),
    # T25: walls across the way with one opening 0.32-0.5 m wide (about twice the car's width) anywhere across the
    # corridor; the car backed away from such openings at home.
    "gates": CourseConfig(width=(0.8, 1.4), straight=(1.0, 2.5), arc_radius=(0.8, 1.5), arc_angle_deg=(30.0, 90.0),
                          length=(8.0, 12.0), obstacle_density=0.15, obstacle_size=(0.06, 0.20), obstacle_spacing=1.0,
                          min_gap=0.32, gate_density=0.35, gate_gap=(0.32, 0.50), gate_spacing=1.8),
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
    placed = []
    half = 0.5 * width
    gates = []                            # T25: (s, ...) of each gate; boxes keep gate_spacing from them
    if cfg.gate_density > 0:
        ng = rng.poisson(cfg.gate_density * s[-1])
        for _ in range(ng * 4):
            if len(gates) >= ng:
                break
            s0 = rng.uniform(2.0, s[-1] - 1.5)
            if any(abs(s0 - q) < cfg.gate_spacing for q in gates):
                continue
            g = rng.uniform(*cfg.gate_gap)
            c = rng.uniform(-half + g / 2 + 0.02, half - g / 2 - 0.02)     # opening centre, across the corridor
            i = int(np.searchsorted(s, s0))
            th = heads[i]
            nrm = np.array([-np.sin(th), np.cos(th)])
            for lo, hi in ((c + g / 2, half + 0.02), (-half - 0.02, c - g / 2)):   # the two wall pieces
                if hi - lo < 0.01:
                    continue
                m = pts[i] + 0.5 * (lo + hi) * nrm
                box = (m[0], m[1], th, 0.05, hi - lo)
                boxes.append(box)
                segs.append(box_segments(*box))
            gates.append(s0)
    n = rng.poisson(cfg.obstacle_density * s[-1])
    for _ in range(n * 4):
        if len(placed) >= n:
            break
        s0 = rng.uniform(1.5, s[-1] - 1.0)
        if any(abs(s0 - q) < cfg.obstacle_spacing for q in placed) or any(abs(s0 - q) < cfg.gate_spacing for q in gates):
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
    if isinstance(cfg, str) and cfg in REAL_COURSES:
        return real_course(cfg)   # fixed layout; only the start pose is randomized (in the env)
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


# ---------------------------------------------------------------------------------
# Fixed courses for the real car (held out: evaluated, never trained on).
#
# Every wall is a straight piece that can be laid out with a tape measure on the tile
# floor. Coordinates: origin at the middle of the start wall, x along the first
# straight, y to the left, meters. Turns have a sharp inner corner and a 45-degree
# chamfer piece across the outer corner. Wall material: foam boards (20 x 30 in,
# 0.508 x 0.762 m) standing on the long edge, so walls are 0.508 m tall, well above the
# 140 mm scan plane. One box size (40 x 30 cm footprint), always flush against a wall.
# scripts/draw_course.py turns these specs into a dimensioned build sheet.

BOARD = 0.762          # m, foam board length (30 in)
BOX = (0.40, 0.30)     # m, box footprint used on both courses


@dataclass(frozen=True)
class RealCourseSpec:
    name: str
    width: float                                   # corridor width, wall face to wall face
    vertices: tuple[tuple[float, float], ...]      # centerline corners, start first
    chamfer: float                                 # outer-corner chamfer: distance cut back along each wall
    boxes: tuple[tuple[float, float, float, float, float], ...]  # (cx, cy, theta, sx, sy)
    fillet: float = 0.5                            # radius of the progress centerline at corners (not a wall)
    note: str = ""


REAL_COURSES = {
    # 1.0 m corridor, S-shape: 2.5 m straight, left 90, 2.0 m, right 90, 2.5 m; two boxes.
    "real_a": RealCourseSpec(
        "real_a", width=1.0,
        vertices=((0.0, 0.0), (2.5, 0.0), (2.5, 2.0), (5.0, 2.0)),
        chamfer=BOARD / np.sqrt(2),                # the chamfer piece is exactly one board
        boxes=((1.5, 0.30, 0.0, 0.30, 0.40),       # flush against the left wall: pass on the right
               (3.8, 1.70, 0.0, 0.30, 0.40)),      # flush against the right wall: pass on the left
        note="standard course"),
    # 0.8 m corridor with one right turn and one box.
    "real_b": RealCourseSpec(
        "real_b", width=0.8,
        vertices=((0.0, 0.0), (2.5, 0.0), (2.5, -2.5)),
        chamfer=BOARD / np.sqrt(2),
        boxes=((1.2, -0.25, 0.0, 0.40, 0.30),),    # same box turned 90 deg, flush right: pass on the left
        note="narrow-corner course"),
}


def _offset_polyline(v: np.ndarray, d: float) -> np.ndarray:
    """Offset a polyline by d to the left with mitered corners."""
    dirs = np.diff(v, axis=0)
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    nrm = np.stack([-dirs[:, 1], dirs[:, 0]], axis=1)
    pts = [v[0] + d * nrm[0]]
    for k in range(1, len(v) - 1):
        n1, n2 = nrm[k - 1], nrm[k]
        pts.append(v[k] + d * (n1 + n2) / (1.0 + n1 @ n2))
    pts.append(v[-1] + d * nrm[-1])
    return np.array(pts)


def real_course_walls(spec: RealCourseSpec) -> list[np.ndarray]:
    """Wall polylines (left, right, start wall) after chamfering outer corners."""
    v = np.asarray(spec.vertices, dtype=np.float64)
    h = 0.5 * spec.width
    dirs = np.diff(v, axis=0)
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    walls = []
    for side in (+1.0, -1.0):          # left wall, right wall
        p = _offset_polyline(v, side * h)
        out = [p[0]]
        for k in range(1, len(v) - 1):
            turn = dirs[k - 1, 0] * dirs[k, 1] - dirs[k - 1, 1] * dirs[k, 0]   # >0: left turn
            outer = (turn > 0 and side < 0) or (turn < 0 and side > 0)
            if outer and spec.chamfer > 0:
                out += [p[k] - spec.chamfer * dirs[k - 1], p[k] + spec.chamfer * dirs[k]]
            else:
                out.append(p[k])
        out.append(p[-1])
        walls.append(np.array(out))
    n0 = np.array([-dirs[0, 1], dirs[0, 0]])
    walls.append(np.array([v[0] + h * n0, v[0] - h * n0]))
    return walls


def _filleted_centerline(v: np.ndarray, r: float, step: float = 0.05):
    pts, heads = [], []
    dirs = np.diff(v, axis=0)
    lens = np.linalg.norm(dirs, axis=1)
    dirs = dirs / lens[:, None]
    cur = v[0].copy()
    for k in range(len(dirs)):
        th = np.arctan2(dirs[k, 1], dirs[k, 0])
        # straight part: from cur to the start of the next fillet
        end = v[k + 1].copy()
        if k < len(dirs) - 1:
            ang = np.arctan2(dirs[k, 0] * dirs[k + 1, 1] - dirs[k, 1] * dirs[k + 1, 0], dirs[k] @ dirs[k + 1])
            t = r * np.tan(abs(ang) / 2)
            end = v[k + 1] - t * dirs[k]
        L = np.linalg.norm(end - cur)
        n = max(1, int(np.ceil(L / step)))
        for i in range(n):
            pts.append(cur + (i / n) * (end - cur)); heads.append(th)
        cur = end
        if k < len(dirs) - 1:
            n_arc = max(2, int(np.ceil(r * abs(ang) / step)))
            sgn = np.sign(ang)
            center = cur + sgn * r * np.array([-np.sin(th), np.cos(th)])
            for i in range(n_arc):
                a = th + sgn * ang * 0 + sgn * abs(ang) * i / n_arc
                pts.append(center - sgn * r * np.array([-np.sin(a), np.cos(a)])); heads.append(a)
            cur = center - sgn * r * np.array([-np.sin(th + ang), np.cos(th + ang)])
    pts.append(v[-1].copy()); heads.append(np.arctan2(dirs[-1, 1], dirs[-1, 0]))
    pts, heads = np.array(pts), np.array(heads)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return pts, s, heads


def real_course(name: str) -> Course:
    spec = REAL_COURSES[name]
    pts, s, heads = _filleted_centerline(np.asarray(spec.vertices, dtype=np.float64), spec.fillet)
    walls = np.concatenate([np.stack([w[:-1], w[1:]], axis=1) for w in real_course_walls(spec)])
    boxes = list(spec.boxes)
    obs = np.concatenate([box_segments(*b) for b in boxes]) if boxes else np.zeros((0, 2, 2))
    return Course(pts, s, heads, spec.width, walls, obs, boxes)
