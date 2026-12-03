"""Vectorized 2D geometry: ray casting against segments and footprint collision.

Segments are stored as an (S, 2, 2) array: segs[i, 0] is the start point, segs[i, 1]
the end point.
"""

from __future__ import annotations

import numpy as np


def _cross(ax, ay, bx, by):
    return ax * by - ay * bx


def cull_segments(segs: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray:
    """Keep segments that may come within `radius` of `center` (conservative test)."""
    if len(segs) == 0:
        return segs
    mid = 0.5 * (segs[:, 0] + segs[:, 1])
    half = 0.5 * np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1)
    d = np.linalg.norm(mid - center, axis=1)
    return segs[d - half <= radius]


def raycast(origin: np.ndarray, angles: np.ndarray, segs: np.ndarray, max_range: float) -> np.ndarray:
    """Distance along each ray (world-frame angles) to the nearest segment, capped at max_range."""
    out = np.full(angles.shape, max_range, dtype=np.float64)
    segs = cull_segments(segs, origin, max_range)
    if len(segs) == 0:
        return out
    dx = np.cos(angles)[:, None]
    dy = np.sin(angles)[:, None]
    px = segs[None, :, 0, 0] - origin[0]
    py = segs[None, :, 0, 1] - origin[1]
    ex = (segs[None, :, 1, 0] - segs[None, :, 0, 0])
    ey = (segs[None, :, 1, 1] - segs[None, :, 0, 1])
    denom = _cross(dx, dy, ex, ey)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = _cross(px, py, ex, ey) / denom
        u = _cross(px, py, dx, dy) / denom
    hit = (np.abs(denom) > 1e-12) & (t >= 0.0) & (u >= 0.0) & (u <= 1.0)
    t = np.where(hit, t, np.inf)
    return np.minimum(out, t.min(axis=1))


def rect_corners(cx: float, cy: float, theta: float, length: float, width: float) -> np.ndarray:
    """Corners (4, 2) of an oriented rectangle, counter-clockwise."""
    c, s = np.cos(theta), np.sin(theta)
    hl, hw = 0.5 * length, 0.5 * width
    local = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]])
    return local @ np.array([[c, s], [-s, c]]) + np.array([cx, cy])


def rect_hits_segments(corners: np.ndarray, segs: np.ndarray) -> bool:
    """True if the convex polygon `corners` intersects or contains any segment."""
    if len(segs) == 0:
        return False
    edges = np.stack([corners, np.roll(corners, -1, axis=0)], axis=1)  # (4, 2, 2)
    # segment-segment intersection, edges (E) x segs (S)
    a0 = edges[:, None, 0]
    a1 = edges[:, None, 1]
    b0 = segs[None, :, 0]
    b1 = segs[None, :, 1]

    def orient(p, q, r):
        return _cross(q[..., 0] - p[..., 0], q[..., 1] - p[..., 1],
                      r[..., 0] - p[..., 0], r[..., 1] - p[..., 1])

    o1 = orient(a0, a1, b0)
    o2 = orient(a0, a1, b1)
    o3 = orient(b0, b1, a0)
    o4 = orient(b0, b1, a1)
    if np.any((o1 * o2 <= 0) & (o3 * o4 <= 0)):
        return True
    # segment endpoint fully inside the polygon (CCW: all edge cross products >= 0)
    pts = segs[:, 0]
    ex = edges[:, 1] - edges[:, 0]                       # (4, 2)
    rel = pts[None, :, :] - edges[:, None, 0]            # (4, S, 2)
    inside = _cross(ex[:, None, 0], ex[:, None, 1], rel[..., 0], rel[..., 1]) >= 0
    return bool(np.any(inside.all(axis=0)))


def box_segments(cx: float, cy: float, theta: float, sx: float, sy: float) -> np.ndarray:
    corners = rect_corners(cx, cy, theta, sx, sy)
    return np.stack([corners, np.roll(corners, -1, axis=0)], axis=1)
