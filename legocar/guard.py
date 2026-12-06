"""Front guard: a safety layer between the policy and the motor.

The policy's throttle is 30-60 % (coord/DECISIONS.md #4), so it can slow to 0.21 m/s but never
stop, and it never saw a moving obstacle in training. The guard looks at the lidar points in
the strip the car is about to drive through (the car's width plus a margin on each side, bent
along the commanded steering arc, starting at the front bumper) and measures how far ahead of
the bumper the nearest one is, along that path. Points beside the car don't count: passing a box
or a wall closely is the controller's business, and counting them stopped the car next to them
for good in the first Isaac test.

- nearer than slow_m:  throttle capped at the minimum (30 %, 0.21 m/s);
- nearer than stop_m:  throttle 0, so the car stops (the hub brakes at about 2.6-2.9 m/s^2);
- once stopped, it moves again only when the nearest point is farther than resume_m.

The policy, its observation and its action history are untouched: like the 300 ms watchdog,
the guard only changes the throttle that goes to the motor. Steering always passes through,
so the policy can steer towards a free path while the car waits.

Stopping distance (legocar/params.py): from 0.52 m/s (60 %), about 5 cm of braking plus up to
0.14 s of delay (one 0.1 s control period and 40 ms BLE), about 12 cm in total. stop_m = 0.15 m
leaves a margin. The slow zone brings the car down to 0.21 m/s first, where it stops in about 4 cm.

Pi loop, once per scan, after the policy:

    guard = FrontGuard()
    steer, throttle_pct = to_command(action)
    throttle_pct, info = guard(steer, throttle_pct, raw_to_car_angles(raw_deg, FORWARD_DEG), ranges_m)
    send_ble(steer, throttle_pct)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import NOMINAL, CarParams

THROTTLE_MIN = 30.0   # % (coord/INTERFACES.md: the policy's lowest throttle)


@dataclass(frozen=True)
class GuardConfig:
    margin_m: float = 0.02    # added to the car's half-width on each side
    slow_m: float = 0.45      # free path below this (from the bumper): throttle capped at THROTTLE_MIN
    stop_m: float = 0.15      # below this: throttle 0
    resume_m: float = 0.25    # after a stop, go again above this
    look_m: float = 1.5       # points farther along the path than this are ignored


class FrontGuard:
    def __init__(self, params: CarParams = NOMINAL, cfg: GuardConfig = GuardConfig()):
        self.p, self.cfg = params, cfg
        self.half_w = params.width / 2 + cfg.margin_m
        self.front = params.length / 2          # bumper, ahead of the car's reference point
        self.reset()

    def reset(self) -> None:
        self.stopped = False
        self.n_stops = 0

    def path_distance(self, angles: np.ndarray, ranges: np.ndarray, steer: float) -> float:
        """Distance (m) from the bumper to the nearest lidar point in the car's path; inf if none."""
        return self.nearest(angles, ranges, steer)[0]

    def nearest(self, angles: np.ndarray, ranges: np.ndarray, steer: float) -> tuple[float, int | None]:
        """(distance from the bumper to the nearest lidar point in the car's path, that point's index
        into angles/ranges); (inf, None) if the path is free.

        angles: radians CCW from the car's forward (raw_to_car_angles); ranges: meters, 0 or NaN =
        no return. steer in [-1, 1], +1 = full left: the path follows that arc."""
        r = np.asarray(ranges, dtype=np.float64)
        a = np.asarray(angles, dtype=np.float64)
        ok = np.isfinite(r) & (r > 0.0)
        idx = np.flatnonzero(ok)
        px = self.p.lidar_x + r[ok] * np.cos(a[ok])     # car frame: x forward, y left, origin = reference point
        py = r[ok] * np.sin(a[ok])
        k = float(np.clip(steer, -1, 1)) * self.p.max_curvature * self.p.steer_gain
        if abs(k) < 1e-3:
            inside = (np.abs(py) < self.half_w) & (px >= self.front) & (px < self.front + self.cfg.look_m)
            along = px
        else:
            R = 1.0 / abs(k)
            py = py if k > 0 else -py                    # mirror right turns onto left turns
            dist_c = np.hypot(px, py - R)                # distance to the turning centre (0, R)
            phi = np.mod(np.arctan2(py - R, px) + np.pi / 2, 2 * np.pi)   # angle swept from the car to the point
            along = R * phi
            inside = ((np.abs(dist_c - R) < self.half_w) & (along >= self.front) & (phi < np.pi)
                      & (along < self.front + self.cfg.look_m))
        if not inside.any():
            return float("inf"), None
        j = int(np.argmin(np.where(inside, along, np.inf)))
        return float(along[j] - self.front), int(idx[j])

    def __call__(self, steer: float, throttle_pct: float, angles, ranges) -> tuple[float, dict]:
        """Returns (throttle_pct to send, info). info: "state" ("go", "slow" or "stop"), "d_path" (m), and
        "index" of the scan point that sets d_path (None if the path is free), for logging."""
        d, j = self.nearest(angles, ranges, steer)
        if self.stopped and d > self.cfg.resume_m:
            self.stopped = False
        elif not self.stopped and d < self.cfg.stop_m:
            self.stopped = True
            self.n_stops += 1
        if self.stopped:
            return 0.0, {"d_path": d, "state": "stop", "index": j}
        if d < self.cfg.slow_m:
            return min(float(throttle_pct), THROTTLE_MIN), {"d_path": d, "state": "slow", "index": j}
        return float(throttle_pct), {"d_path": d, "state": "go", "index": j}
