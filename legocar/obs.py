"""Lidar preprocessing shared by the simulator and the Raspberry Pi.

The Pi must call `bin_scan` with exactly the same arguments as the simulator, or the
policy sees a different observation than it was trained on.

Angle convention: radians, measured counter-clockwise from the car's forward
direction (+x). The STL-19P reports degrees that increase clockwise, so on the car
convert with  angle = -deg2rad(raw_deg - forward_deg)  before calling.
"""

from __future__ import annotations

import numpy as np


def bin_scan(angles: np.ndarray, ranges: np.ndarray, n_beams: int, max_range: float,
             min_valid: float = 0.03) -> np.ndarray:
    """Reduce a raw scan to `n_beams` sectors by taking the minimum range in each.

    Sector k covers angles [-pi + k*w, -pi + (k+1)*w), w = 2*pi/n_beams, so sector 0
    looks straight back and sector n_beams/2 starts straight ahead. Invalid returns
    (0, NaN, below min_valid) are ignored. Empty sectors read max_range. Output is in
    meters, clipped to [0, max_range].
    """
    angles = np.asarray(angles, dtype=np.float64)
    ranges = np.asarray(ranges, dtype=np.float64)
    valid = np.isfinite(ranges) & (ranges >= min_valid)
    a = (angles[valid] + np.pi) % (2 * np.pi)
    idx = np.minimum((a / (2 * np.pi) * n_beams).astype(np.int64), n_beams - 1)
    out = np.full(n_beams, max_range, dtype=np.float64)
    np.minimum.at(out, idx, np.minimum(ranges[valid], max_range))
    return out


def beam_centers(n_beams: int) -> np.ndarray:
    """Center angle of each sector, in the same convention as `bin_scan`."""
    w = 2 * np.pi / n_beams
    return -np.pi + w * (np.arange(n_beams) + 0.5)
