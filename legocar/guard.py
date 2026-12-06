"""Front guard: a safety layer between the policy and the motor.

The policy's throttle is 30-60 % (coord/DECISIONS.md #4), so it can slow to 0.21 m/s but never
stop, and it never saw a moving obstacle in training. The guard looks at the lidar points in
the strip the car is about to drive through (the car's width plus a margin on each side, bent
along the commanded steering arc, starting at the front bumper) and measures how far ahead of
the bumper the nearest one is, along that path. Points beside the car don't count: passing a box
or a wall closely is the controller's business, and counting them stopped the car next to them
for good in the first Isaac test.

FrontGuard (slow and stop):
- nearer than slow_m:  throttle capped at the minimum (30 %, 0.21 m/s);
- nearer than stop_m:  throttle 0, so the car stops (the hub brakes at about 2.6-2.9 m/s^2);
- once stopped, it moves again only when the nearest point is farther than resume_m.

RecoveryGuard (FrontGuard, then chooses what to do once stopped):
- wait:    while the scan in front keeps changing (something moving: a person, a cart), up to
           wait_moving_s; a still blockage gets wait_static_s for the policy to steer away itself;
- go:      as soon as the policy's own arc has route_m of free path;
- around:  if it doesn't but another arc does, drive that arc at 30 % for up to around_s, then
           hand back to the policy;
- back up: if no arc is free and nothing is behind, reverse at 30 % for up to backup_s with the
           nose swinging towards the more open side, then decide again (at most max_backups times
           in a row; after that it waits, state "stuck").
The car's turning centre is on the rear-axle line (legocar/dynamics.py), and the paths here use it.

The policy, its observation and its action history are untouched: like the 300 ms watchdog, the
guard only changes what is sent to the motor. In FrontGuard the steering always passes through.

Stopping distance (legocar/params.py): from 0.52 m/s (60 %), about 5 cm of braking plus up to
0.14 s of delay (one 0.1 s control period and 40 ms BLE), about 12 cm in total. stop_m = 0.15 m
leaves a margin. The slow zone brings the car down to 0.21 m/s first, where it stops in about 4 cm.

Pi loop, once per scan, after the policy (t = time.monotonic()):

    guard = RecoveryGuard()          # or FrontGuard()
    steer, throttle_pct = to_command(action)
    steer, throttle_pct, info = guard(steer, throttle_pct, raw_to_car_angles(raw_deg, FORWARD_DEG), ranges_m, t)
    send_ble(steer, throttle_pct)    # RecoveryGuard sends -30 % to back up

Reverse on the real car is NOT measured yet: the speed at -30 %, and whether the hub brakes the
same way backwards. ReversibleCarModel below mirrors the forward model as a placeholder.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .dynamics import CarModel
from .params import NOMINAL, CarParams

THROTTLE_MIN = 30.0   # % (coord/INTERFACES.md: the policy's lowest throttle)


@dataclass(frozen=True)
class GuardConfig:
    margin_m: float = 0.02    # added to the car's half-width on each side
    slow_m: float = 0.45      # free path below this (from the bumper): throttle capped at THROTTLE_MIN
    stop_m: float = 0.15      # below this: throttle 0
    resume_m: float = 0.25    # after a stop, go again above this
    look_m: float = 1.5       # points farther along the path than this are ignored
    # RecoveryGuard only
    route_m: float = 0.40         # an arc with at least this much free path is a way round
    moving_m: float = 0.05        # a beam whose range changed this much (car standing) shows movement
    moving_beams: int = 2         # ... on at least this many beams in front of the car, within moving_near_m
    moving_near_m: float = 1.5
    moving_hold_s: float = 1.0    # movement seen within this time counts as still moving
    settle_s: float = 0.3         # after stopping, scans this young are not compared (the car is still braking)
    wait_moving_s: float = 5.0    # wait at most this long for something moving to clear
    wait_static_s: float = 0.8    # a still blockage: give the policy this long to steer away first
    around_s: float = 1.5         # drive the free arc at most this long, then hand back to the policy
    backup_s: float = 1.2         # back up at most this long per attempt (about 0.2 m at 30 %)
    rear_stop_m: float = 0.10     # stop backing up when something is this close behind the rear bumper
    reverse_pct: float = 30.0     # reverse throttle, sent as a negative percentage
    max_backups: int = 3          # in a row; then wait ("stuck")
    progress_s: float = 2.0       # driving this long without a stop resets the back-up count
    arcs: int = 9                 # candidate steering values from -1 to 1


class FrontGuard:
    def __init__(self, params: CarParams = NOMINAL, cfg: GuardConfig = GuardConfig()):
        self.p, self.cfg = params, cfg
        self.half_w = params.width / 2 + cfg.margin_m
        self.front = params.length / 2          # each bumper, from the reference point (the body is centred on it)
        self.half_wb = params.wheelbase / 2     # the car turns about a point on the rear-axle line
        self.reset()

    def reset(self) -> None:
        self.stopped = False
        self.n_stops = 0

    # ------------------------------------------------------------------ geometry
    def nearest(self, angles, ranges, steer: float, backward: bool = False) -> tuple[float, int | None]:
        """(distance from the bumper to the nearest lidar point in the car's path, that point's index
        into angles/ranges); (inf, None) if the path is free.

        angles: radians CCW from the car's forward (raw_to_car_angles); ranges: meters, 0 or NaN =
        no return. steer in [-1, 1], +1 = full left: the path follows that arc, forwards from the
        front bumper or, with backward=True, backwards from the rear bumper."""
        r = np.asarray(ranges, dtype=np.float64)
        a = np.asarray(angles, dtype=np.float64)
        ok = np.isfinite(r) & (r > 0.0)
        idx = np.flatnonzero(ok)
        px = self.p.lidar_x + r[ok] * np.cos(a[ok])     # car frame: x forward, y left, origin = reference point
        py = r[ok] * np.sin(a[ok])
        k = float(np.clip(steer, -1, 1)) * self.p.max_curvature * self.p.steer_gain
        if abs(k) < 1e-3:
            along = -px if backward else px
            inside = np.abs(py) < self.half_w
        else:
            R = 1.0 / abs(k)
            y = py if k > 0 else -py                     # mirror right turns onto left turns
            cx, cy = -self.half_wb, R                    # turning centre
            ro = np.hypot(self.half_wb, R)               # radius of the reference point's path
            a0 = np.arctan2(-cy, -cx)                    # the reference point's angle about the centre
            ap = np.arctan2(y - cy, px - cx)
            phi = np.mod(a0 - ap, 2 * np.pi) if backward else np.mod(ap - a0, 2 * np.pi)
            along = ro * phi
            inside = (np.abs(np.hypot(px - cx, y - cy) - ro) < self.half_w) & (phi < np.pi)
        inside &= (along >= self.front) & (along < self.front + self.cfg.look_m)
        if not inside.any():
            return float("inf"), None
        j = int(np.argmin(np.where(inside, along, np.inf)))
        return float(along[j] - self.front), int(idx[j])

    def path_distance(self, angles, ranges, steer: float, backward: bool = False) -> float:
        """Distance (m) from the bumper to the nearest lidar point in the car's path; inf if none."""
        return self.nearest(angles, ranges, steer, backward)[0]

    # ------------------------------------------------------------------ decision
    def __call__(self, steer: float, throttle_pct: float, angles, ranges, t: float | None = None):
        """Returns (steer, throttle_pct, info) to send. info: "state" ("go", "slow" or "stop"), "d_path"
        (m), and "index" of the scan point that sets d_path (None if the path is free), for logging."""
        d, j = self.nearest(angles, ranges, steer)
        if self.stopped and d > self.cfg.resume_m:
            self.stopped = False
        elif not self.stopped and d < self.cfg.stop_m:
            self.stopped = True
            self.n_stops += 1
        if self.stopped:
            return float(steer), 0.0, {"d_path": d, "state": "stop", "index": j}
        if d < self.cfg.slow_m:
            return float(steer), min(float(throttle_pct), THROTTLE_MIN), {"d_path": d, "state": "slow", "index": j}
        return float(steer), float(throttle_pct), {"d_path": d, "state": "go", "index": j}


class RecoveryGuard(FrontGuard):
    """FrontGuard that, once stopped, chooses between waiting, driving round, and backing up."""

    def reset(self) -> None:
        super().reset()
        self.mode = "go"               # go | slow | wait | around | back
        self.t_mode = 0.0
        self.t_go = 0.0
        self.backups = 0
        self.route_steer = 0.0
        self.back_steer = 0.0
        self.t_moved = -np.inf
        self.hist: deque = deque(maxlen=16)
        self.counts = {"wait": 0, "around": 0, "back": 0}

    def _enter(self, mode: str, t: float) -> None:
        self.mode, self.t_mode = mode, t
        if mode in self.counts:
            self.counts[mode] += 1
        if mode == "wait":
            self.hist.clear()
            self.t_moved = -np.inf

    def _moving(self, t: float, angles, ranges) -> bool:
        """Has the scan in front changed in the last moving_hold_s? Only valid with the car standing."""
        r = np.nan_to_num(np.asarray(ranges, dtype=np.float64), nan=0.0)
        if t - self.t_mode >= self.cfg.settle_s:
            self.hist.append((t, r))
            old = [h for h in self.hist if t - h[0] >= 0.45]
            if old:
                r0 = old[-1][1]
                near = np.minimum(r, r0)
                front = (np.cos(np.asarray(angles)) > 0) & (r > 0) & (r0 > 0) & (near < self.cfg.moving_near_m)
                if int((np.abs(r - r0)[front] > self.cfg.moving_m).sum()) >= self.cfg.moving_beams:
                    self.t_moved = t
        return t - self.t_moved <= self.cfg.moving_hold_s

    def best_arc(self, angles, ranges) -> tuple[float, float, int]:
        """(steer, free path) of the freest candidate arc, and the side with more room (+1 left, -1 right)."""
        steers = np.linspace(-1.0, 1.0, self.cfg.arcs)
        d = np.array([min(self.path_distance(angles, ranges, s), self.cfg.look_m) for s in steers])
        k = int(np.argmax(d - 1e-3 * np.abs(steers)))            # ties: the straighter one
        side = 1 if d[steers > 0].max() >= d[steers < 0].max() else -1
        return float(steers[k]), float(d[k]), side

    def __call__(self, steer: float, throttle_pct: float, angles, ranges, t: float | None = None):
        """Returns (steer, throttle_pct, info) to send; throttle is negative while backing up.
        info: "state" (go, slow, wait, around, back), "reason" while waiting (moving, settle, stuck),
        "d_path" along the policy's arc, and "index" of the point that sets it."""
        if t is None:
            raise ValueError("RecoveryGuard needs the time t (s) of each scan")
        c = self.cfg
        d, j = self.nearest(angles, ranges, steer)
        info = {"d_path": d, "index": j, "reason": ""}

        if self.mode in ("go", "slow"):
            if d < c.stop_m:
                self.n_stops += 1
                self._enter("wait", t)
            else:
                self.mode = "slow" if d < c.slow_m else "go"
                if t - self.t_go > c.progress_s:
                    self.backups = 0
                thr = min(float(throttle_pct), THROTTLE_MIN) if self.mode == "slow" else float(throttle_pct)
                return float(steer), thr, {**info, "state": self.mode}

        if self.mode == "around":
            d_r = self.path_distance(angles, ranges, self.route_steer)
            if d_r < c.stop_m:
                self._enter("wait", t)
            elif t - self.t_mode > c.around_s or (d >= c.route_m and t - self.t_mode > 0.3):
                self.mode, self.t_go = "slow", t        # hand back to the policy
                return float(steer), min(float(throttle_pct), THROTTLE_MIN), {**info, "state": "slow"}
            else:
                return self.route_steer, THROTTLE_MIN, {**info, "state": "around"}

        if self.mode == "back":
            d_b = self.path_distance(angles, ranges, self.back_steer, backward=True)
            if d_b < c.rear_stop_m or t - self.t_mode > c.backup_s:
                self._enter("wait", t)                  # then decide again
            else:
                return self.back_steer, -c.reverse_pct, {**info, "state": "back"}

        # waiting: the order below is the guard's choice
        waited = t - self.t_mode
        moving = self._moving(t, angles, ranges)
        if d >= c.route_m:                              # the policy's own way is clear: go
            self.mode, self.t_go = "slow", t
            return float(steer), min(float(throttle_pct), THROTTLE_MIN), {**info, "state": "slow"}
        if waited < c.settle_s or (moving and waited < c.wait_moving_s):
            return float(steer), 0.0, {**info, "state": "wait", "reason": "moving" if moving else "settle"}
        if waited < c.wait_static_s and d <= c.resume_m:
            return float(steer), 0.0, {**info, "state": "wait", "reason": "settle"}
        s_best, d_best, side = self.best_arc(angles, ranges)
        if d_best >= c.route_m:                         # another way is clear: take it for a while
            self.route_steer = s_best
            self._enter("around", t)
            return s_best, THROTTLE_MIN, {**info, "state": "around"}
        if d > c.resume_m:                              # nothing better than the policy's short way: try it slowly
            self.mode, self.t_go = "slow", t
            return float(steer), min(float(throttle_pct), THROTTLE_MIN), {**info, "state": "slow"}
        back_steer = -float(side)                       # backing with the wheels the other way swings the nose to `side`
        if self.backups < c.max_backups and self.path_distance(angles, ranges, back_steer, backward=True) > c.rear_stop_m + 0.05:
            self.backups += 1
            self.back_steer = back_steer
            self._enter("back", t)
            return back_steer, -c.reverse_pct, {**info, "state": "back"}
        return float(steer), 0.0, {**info, "state": "wait", "reason": "stuck"}


class ReversibleCarModel(CarModel):
    """CarModel that also drives backwards: a negative throttle reverses with the forward speed curve,
    lag and braking, mirrored. A command the other way brakes to a stop first. Simulation only, for
    RecoveryGuard's back-up. PLACEHOLDER: the real car's reverse hasn't been measured."""

    def step(self, dt: float) -> None:
        p = self.p
        self.t += dt
        while self._queue and self._queue[0][0] <= self.t + 1e-9:
            _, self.cmd_steer, self.cmd_throttle = self._queue.popleft()
        max_ds = p.steer_rate * dt
        self.steer += float(np.clip(self.cmd_steer - self.steer, -max_ds, max_ds))

        if self.v > 1e-9:
            sgn = 1.0
        elif self.v < -1e-9:
            sgn = -1.0
        else:
            sgn = -1.0 if self.cmd_throttle < 0 else 1.0
        thr = max(sgn * self.cmd_throttle, 0.0)
        spd = abs(self.v)
        v_cmd = p.steady_speed(thr, moving=spd > 0.02)
        if v_cmd >= spd:
            tau = (p.tau_base + p.tau_per_mps * v_cmd) * p.tau_scale
            dv = (v_cmd - spd) * (1.0 - np.exp(-dt / tau))
        else:
            a_coast = (p.coast_c0 + p.coast_c1 * spd) * p.decel_scale
            if v_cmd <= 0.0:
                dv = -a_coast * dt
            else:
                tau = (p.tau_base + p.tau_per_mps * spd) * p.tau_scale
                dv = -min((spd - v_cmd) * (1.0 - np.exp(-dt / tau)), a_coast * dt)
        v0 = self.v
        self.v = sgn * max(0.0, spd + dv)

        v_mid = 0.5 * (v0 + self.v)
        kappa = self.steer * p.max_curvature * p.steer_gain
        ds = v_mid * dt
        dth = ds * kappa
        if abs(dth) < 1e-6:
            self.rx += ds * np.cos(self.theta)
            self.ry += ds * np.sin(self.theta)
        else:
            r = 1.0 / kappa
            self.rx += r * (np.sin(self.theta + dth) - np.sin(self.theta))
            self.ry += -r * (np.cos(self.theta + dth) - np.cos(self.theta))
        self.theta = (self.theta + dth + np.pi) % (2 * np.pi) - np.pi
