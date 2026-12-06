"""What counts as the car touching something in Isaac runs. numpy only, so the 2D evals can use it.

The 2D sim's car is the measured 0.35 x 0.19 m rectangle (tyres included). Isaac's car also
touches things with its wheel colliders: spheres of radius WHEEL_R at (+-WHEELBASE/2, +-TRACK/2)
(isaac/lego_car.py; spheres roll stably), which reach TRACK/2 + WHEEL_R = 0.126 m from the
centreline, 3 cm past the rectangle and past the real tyres. Before this, a wheel could scrape a
box in PhysX and the run still passed.
"""

from __future__ import annotations

import numpy as np

from legocar.geometry import rect_corners, rect_hits_segments
from legocar.params import NOMINAL

# isaac/lego_car.py (it imports pxr, so the values are repeated here; drive_demo.py checks they match)
WHEELBASE, TRACK, WHEEL_R = 0.240, 0.170, 0.08150 / 2
HALF_WIDTH = TRACK / 2 + WHEEL_R          # 0.126 m: how far Isaac's car reaches sideways
WHEEL_BAND = (WHEELBASE / 2 + WHEEL_R, HALF_WIDTH)   # (half length, half width) around the wheels, for the guard

WHEELS = {"front-left": (WHEELBASE / 2, TRACK / 2), "front-right": (WHEELBASE / 2, -TRACK / 2),
          "rear-left": (-WHEELBASE / 2, TRACK / 2), "rear-right": (-WHEELBASE / 2, -TRACK / 2)}


def _seg_dist(p, segs) -> float:
    a, b = segs[:, 0], segs[:, 1]
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
    return float(np.min(np.linalg.norm(a + t[:, None] * ab - p, axis=1)))


def touching(segs, x, y, th, wheels: bool = True):
    """The part of the car (pose x, y, th of the axle midpoint) that touches segs: "body" (the 2D sim's
    rectangle), "<front|rear>-<left|right> wheel" (Isaac's wheel colliders), or None."""
    if not len(segs):
        return None
    if rect_hits_segments(rect_corners(x, y, th, NOMINAL.length, NOMINAL.width), segs):
        return "body"
    if wheels:
        c, s = np.cos(th), np.sin(th)
        for name, (wx, wy) in WHEELS.items():
            if _seg_dist(np.array([x + c * wx - s * wy, y + s * wx + c * wy]), segs) < WHEEL_R:
                return name + " wheel"
    return None
