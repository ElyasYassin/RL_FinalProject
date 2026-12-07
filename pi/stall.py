"""Stall check: the hub drives but the wheels don't turn, so something the lidar can't see (below its scan
plane: a cabinet base, a skirting board, a cable) is blocking the car. First floor drive 2026-12-06: the car
pushed at 30 % for 2 s against such a thing with 22 cm of free space in the scan.

StallCheck says when the car has been commanded at least min_pct (and the hub reports that power) while
both drive motors stayed under still_dps for hold_s. StallMemory then remembers a short row of phantom
points just past the bumper that stalled, in world coordinates from Odometry (rear motor speed and the
hub's IMU heading), and adds them to every later scan, so the policy and the guard both steer clear of the
spot. The hub's heading increases clockwise and its yaw rate is positive turning left (checked against the
steering in the 2026-12-06 drive logs), so yaw (counter-clockwise) = -heading.
"""
from __future__ import annotations

import math

import numpy as np

LIDAR_X, NOSE, REAR, HALF_W = 0.14, 0.175, 0.175, 0.095    # m, legocar/params.py (body centred on the origin)


class Odometry:
    def __init__(self):
        self.x = self.y = self.yaw = 0.0
        self.t = None
        self.yaw0 = None

    def update(self, t: float, v_mps: float, heading_deg: float) -> None:
        if heading_deg is not None and np.isfinite(heading_deg):
            h = -math.radians(heading_deg)
            if self.yaw0 is None:
                self.yaw0 = h
            self.yaw = h - self.yaw0
        if self.t is not None and np.isfinite(v_mps):
            dt = min(t - self.t, 0.5)
            self.x += v_mps * dt * math.cos(self.yaw)
            self.y += v_mps * dt * math.sin(self.yaw)
        self.t = t


class StallCheck:
    def __init__(self, min_pct: float = 25.0, still_dps: float = 40.0, hold_s: float = 0.6):
        self.min_pct, self.still_dps, self.hold_s = min_pct, still_dps, hold_s
        self.t_since = None

    def __call__(self, t: float, cmd_pct: float, hub_pct: float, rear_dps: float, front_dps: float) -> int:
        """+1: stalled driving forward, -1: stalled backing up, 0: not stalled (yet)."""
        pushing = (abs(cmd_pct) >= self.min_pct and np.isfinite(hub_pct) and abs(hub_pct) >= self.min_pct
                   and np.sign(hub_pct) == np.sign(cmd_pct))
        still = abs(rear_dps) < self.still_dps and (not np.isfinite(front_dps) or abs(front_dps) < self.still_dps)
        if not (pushing and still):
            self.t_since = None
            return 0
        if self.t_since is None:
            self.t_since = t
        if t - self.t_since >= self.hold_s:
            self.t_since = None            # fires once; it can fire again after another hold_s
            return int(np.sign(cmd_pct))
        return 0


class StallMemory:
    def __init__(self, keep_s: float = 120.0, gap: float = 0.02, spacing: float = 0.02, forward_deg: float = 0.0):
        self.keep_s, self.gap, self.spacing, self.forward_deg = keep_s, gap, spacing, forward_deg
        self.pts = np.zeros((0, 2))
        self.t_pts = np.zeros(0)

    def add(self, odo: Odometry, t: float, direction: int) -> None:
        """A row across the car's width, gap beyond the bumper that stalled (direction +1 nose, -1 rear)."""
        xb = (NOSE + self.gap) if direction > 0 else -(REAR + self.gap)
        ys = np.arange(-HALF_W - 0.02, HALF_W + 0.02 + 1e-9, self.spacing)
        c, s = math.cos(odo.yaw), math.sin(odo.yaw)
        wx = odo.x + c * xb - s * ys
        wy = odo.y + s * xb + c * ys
        self.pts = np.vstack([self.pts, np.c_[wx, wy]])
        self.t_pts = np.r_[self.t_pts, np.full(len(ys), t)]

    def raw_points(self, odo: Odometry, t: float):
        """The remembered points as seen from the lidar now: (raw degrees, ranges m)."""
        keep = t - self.t_pts <= self.keep_s
        self.pts, self.t_pts = self.pts[keep], self.t_pts[keep]
        if not len(self.pts):
            return np.zeros(0), np.zeros(0)
        c, s = math.cos(odo.yaw), math.sin(odo.yaw)
        lx, ly = odo.x + c * LIDAR_X, odo.y + s * LIDAR_X
        dx, dy = self.pts[:, 0] - lx, self.pts[:, 1] - ly
        fx, fy = c * dx + s * dy, -s * dx + c * dy            # lidar frame, x forward, y left
        ang = np.degrees(np.arctan2(fy, fx))                   # counter-clockwise from forward
        return (self.forward_deg - ang) % 360.0, np.hypot(fx, fy)
