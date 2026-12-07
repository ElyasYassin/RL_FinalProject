"""Front guard: a safety layer between the policy and the motor.

The policy's throttle is 30-60 % (coord/DECISIONS.md #4), so it can slow to 0.21 m/s but never
stop, and it never saw a moving obstacle in training. The guard moves the car's whole outline
(its rectangle plus a margin on each side) along the commanded steering arc in 1 cm steps and
measures how far the car can drive before any part of it reaches a lidar point. So it sees
what's ahead of the bumper, and also a box beside the car that the inner rear wheel would clip
when cutting a corner, or that the rear end would sweep into. Points already inside the side
margin are checked against the car without the margin: driving past a wall or a box closely
is fine as long as the car won't touch it (counting them stopped the car next to them for good
in the first Isaac test). Points inside the car itself (self-returns) are ignored.

FrontGuard (slow and stop):
- nearer than slow_m:  throttle capped at the minimum (30 %, 0.21 m/s);
- nearer than stop_m:  throttle 0, so the car stops (the hub brakes at about 2.6-2.9 m/s^2);
- once stopped, it moves again only when the nearest point is farther than resume_m.

RecoveryGuard (FrontGuard, plus steering assist, then chooses what to do once stopped):
- assist:  while moving, if the policy's arc has less than slow_m free (but at least stop_m) and an
           arc within assist_steps of its steering has route_m, drive that one at 30 % instead of
           stopping: opening a turn a little rather than stopping each time the policy cuts a corner;
- wait:    while the scan in front keeps changing (something moving: a person, a cart), up to
           wait_moving_s; a still blockage gets wait_static_s for the policy to steer away itself;
- go:      as soon as the policy's own arc has route_m of free path;
- around:  if it doesn't but another arc does, drive that arc at 30 % for up to around_s, then
           hand back to the policy;
- back up: if no arc is free and nothing is behind, reverse at 30 % for up to backup_s with the
           nose swinging towards where the policy is turning (or the more open side if it isn't), then
           decide again (at most max_backups times in a row; after that it waits, state "stuck").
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

import warnings
from collections import deque
from dataclasses import dataclass

import numpy as np

from .dynamics import CarModel
from .params import NOMINAL, CarParams

THROTTLE_MIN = 30.0   # % (coord/INTERFACES.md: the policy's lowest throttle)


@dataclass(frozen=True)
class GuardConfig:
    margin_m: float = 0.02    # added to the car's half-width on each side
    wheels: tuple[float, float, float] | None = None   # (x, y, radius) of wheel colliders that stick out past
                                                       # the body, at (+-x, +-y) from the reference point: None
                                                       # on the real car (the 0.19 m width includes the tyres);
                                                       # Isaac (0.12, 0.085, 0.04075): spheres reaching 0.126 m
    step_m: float = 0.01      # the outline is moved along the arc in steps of this length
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
    moving_sigmas: float = 3.5    # a beam must change by this many times the lidar's noise (params.lidar_sigma) too
    wait_moving_s: float = 5.0    # wait at most this long for something moving to clear
    wait_static_s: float = 1.0    # a still blockage: give the policy this long to steer away first (the
                                  # movement check needs about 0.9 s of scans after the stop to decide)
    around_s: float = 1.5         # drive the free arc at most this long, then hand back to the policy
    backup_s: float = 1.2         # back up at most this long per attempt (about 0.2 m at 30 %)
    rear_stop_m: float = 0.10     # stop backing up when something is this close behind the rear bumper
    reverse_pct: float = 30.0     # reverse throttle, sent as a negative percentage
    max_backups: int = 3          # in a row; then wait ("stuck")
    progress_s: float = 2.0       # driving this long without a stop resets the back-up count
    arcs: int = 9                 # candidate steering values from -1 to 1
    assist_steps: tuple = (0.15, 0.3, 0.45, 0.6)   # steering assist: try the policy's steer +- these
    back_options: tuple = (1.0,)  # back-up steering, as fractions of the full swing, tried in this order until one
                                  # has room behind (default: full lock only, as in the T18 results)
    after_back_m: float = 0.0     # after a back-up the policy's own way needs route_m + this to take over again
                                  # (else the freest arc first); 0 = as in the T18 results
    open_side_from: int = 99      # from this back-up in a row on, swing the nose towards the more open side
                                  # instead of where the policy steers (99 = never, as in the T18 results)


# The real car (T23, 2026-12-06). It is slower than the speed model the defaults above were set for:
# 0.34 m/s at 60 %, not 0.52 (floor runs, data/real_runs/; legocar/calib.py on T22). From full speed it stops
# in about 9 cm counting 0.2 s of delay (scan age, Pi, BLE, up to one control period) and 2.6 m/s^2 of
# braking; from 30 % (0.17 m/s) in about 4 cm. With the defaults the guard drove 86 % of the time in a first
# drive through a cluttered room (median free path 0.24 m) and the car felt far too careful. 2D sim, calibrated
# car, datasheet lidar noise, T21 policy, 30 courses each of tight/narrow/real_a/real_b: no contact with these
# values or the defaults; guard in charge 25 % vs 30 % of the time on tight, 8 % vs 24 % on real_b.
# back_options: a full-lock back-up swings the nose sideways; with something just beside the nose (2026-12-06
# 21:45: a can 8 cm ahead, a canister 5 cm off the right side, 1.1 m free straight behind) it had no room and the
# guard gave up ("stuck"), so on the car it also tries half lock, straight back, then the other way.
# after_back_m, open_side_from: in the same spot the policy drove straight back at the can after each back-up
# (it had 0.25 m, route_m, again) and the guard swung the nose the way the policy wanted, towards the canister,
# with plenty of room on the left. So after a back-up the policy gets the car back only with 0.45 m free on its
# way, else the guard drives the freest arc first, and from the second back-up in a row it swings to the open side.
# 2026-12-06 23:20: on the car the user found these back-up changes worse than before, so REAL_CAR is back to the
# 21:30 behaviour; the options stay here for tests (REAL_CAR_RECOVERY).
REAL_CAR = GuardConfig(slow_m=0.22, stop_m=0.10, resume_m=0.15, route_m=0.25)
REAL_CAR_RECOVERY = GuardConfig(slow_m=0.22, stop_m=0.10, resume_m=0.15, route_m=0.25,
                                back_options=(1.0, 0.5, 0.0, -0.5, -1.0), after_back_m=0.20, open_side_from=1)


class FrontGuard:
    def __init__(self, params: CarParams = NOMINAL, cfg: GuardConfig = GuardConfig()):
        self.p, self.cfg = params, cfg
        self.hw = params.width / 2
        self.half_w = self.hw + cfg.margin_m
        self.wheels = cfg.wheels                # extra wheel circles (Isaac), or None
        self.front = params.length / 2          # each bumper, from the body centre
        self.bx = params.body_x_offset          # body centre, ahead of the reference point
        self.half_wb = params.wheelbase / 2     # the car turns about a point on the rear-axle line
        self.reset()

    def reset(self) -> None:
        self.stopped = False
        self.n_stops = 0

    # ------------------------------------------------------------------ geometry
    def nearest(self, angles, ranges, steer: float, backward: bool = False) -> tuple[float, int | None]:
        """(how far the car can drive along the arc before any part of it reaches a lidar point, that
        point's index into angles/ranges); (inf, None) if nothing within look_m.

        angles: radians CCW from the car's forward (raw_to_car_angles); ranges: meters, 0 or NaN =
        no return. steer in [-1, 1], +1 = full left. backward=True: driving backwards on that arc.
        Kinematics as in legocar/dynamics.py: the rear axle follows the arc, the heading turns by
        curvature x distance, the body is the length x (2 hw) rectangle around the body centre."""
        r = np.asarray(ranges, dtype=np.float64)
        a = np.asarray(angles, dtype=np.float64)
        ok = np.isfinite(r) & (r > 0.0)
        px = self.p.lidar_x + r[ok] * np.cos(a[ok])     # car frame: x forward, y left, origin = reference point
        py = r[ok] * np.sin(a[ok])
        idx = np.flatnonzero(ok)
        m = self.cfg.margin_m
        in_body = self._inside(px - self.bx, px, py, 0.0)
        in_margin = self._inside(px - self.bx, px, py, m) & ~in_body
        side = max(self.hw, (self.wheels[1] + self.wheels[2]) if self.wheels else 0.0) + m
        reach = self.front + abs(self.bx) + self.cfg.look_m + side
        keep = ~in_body & (px * px + py * py < reach * reach)
        if not keep.any():
            return float("inf"), None
        px, py, idx = px[keep], py[keep], idx[keep]
        mm = np.where(in_margin[keep], 0.0, m)[None, :]     # side margin per point

        k = float(np.clip(steer, -1, 1)) * self.p.max_curvature * self.p.steer_gain
        n = int(np.ceil(self.cfg.look_m / self.cfg.step_m))
        s = (np.arange(1, n + 1) * self.cfg.step_m) * (-1.0 if backward else 1.0)    # rear-axle travel
        th = k * s
        if abs(k) < 1e-9:
            rx, ry = -self.half_wb + s, np.zeros_like(s)
        else:
            rx, ry = -self.half_wb + np.sin(th) / k, (1.0 - np.cos(th)) / k
        c, sn = np.cos(th)[:, None], np.sin(th)[:, None]
        cx = rx[:, None] + c * (self.half_wb + self.bx)                   # body centre after travel s
        cy = ry[:, None] + sn * (self.half_wb + self.bx)
        dx, dy = px[None, :] - cx, py[None, :] - cy
        qx, qy = c * dx + sn * dy, -sn * dx + c * dy             # point in the moved body frame (body centre)
        hit = self._inside(qx, qx + self.bx, qy, mm)
        rows = hit.any(axis=1)
        if not rows.any():
            return float("inf"), None
        i = int(np.argmax(rows))
        cand = np.flatnonzero(hit[i])
        j = int(cand[np.argmin(px[cand] ** 2 + py[cand] ** 2)])
        return float(i * self.cfg.step_m), int(idx[j])

    def _inside(self, x_body, x_ref, y, margin):
        """Inside the car's outline: the body rectangle (x_body from the body centre) or, if set, one of
        the wheel circles (x_ref from the reference point), each widened by margin."""
        inside = (np.abs(x_body) <= self.front) & (np.abs(y) < self.hw + margin)
        if self.wheels:
            wx, wy, wr = self.wheels
            ay = np.abs(y) - wy
            rr = (wr + margin) ** 2
            inside |= ((x_ref - wx) ** 2 + ay * ay < rr) | ((x_ref + wx) ** 2 + ay * ay < rr)
        return inside

    def path_distance(self, angles, ranges, steer: float, backward: bool = False) -> float:
        """How far (m) the car can drive along the arc before touching a lidar point; inf if free."""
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
        self.counts = {"wait": 0, "around": 0, "back": 0, "assist": 0}
        self._assisting = False
        self.after_back = False

    def _enter(self, mode: str, t: float) -> None:
        self.mode, self.t_mode = mode, t
        if mode in self.counts:
            self.counts[mode] += 1
        if mode == "wait":
            self.hist.clear()
            self.t_moved = -np.inf

    def _moving(self, t: float, angles, ranges) -> bool:
        """Has the scan in front changed in the last moving_hold_s? Only valid with the car standing.

        Single scans differ by lidar noise alone (1-2 cm std on the STL-19P), so comparing two of them
        saw movement at nearly every stop. Instead: the median of the last 3 scans against the median
        of 3 scans at least 0.25 s older; a beam counts if it changed by more than moving_m and
        moving_sigmas x the noise at that range, and it takes moving_beams neighbouring beams."""
        r = np.asarray(ranges, dtype=np.float64)
        r = np.where(np.isfinite(r) & (r > 0), r, np.nan)
        if t - self.t_mode >= self.cfg.settle_s:
            self.hist.append((t, r))
        if len(self.hist) >= 5:
            recent = list(self.hist)[-3:]
            old = [h for h in self.hist if h[0] <= recent[0][0] - 0.25][-3:]
            if len(old) >= 2:
                with warnings.catch_warnings():               # all-NaN beams (no return) stay NaN
                    warnings.simplefilter("ignore", RuntimeWarning)
                    r1 = np.nanmedian(np.stack([h[1] for h in recent]), axis=0)
                    r0 = np.nanmedian(np.stack([h[1] for h in old]), axis=0)
                near = np.fmin(r1, r0)
                ok = np.isfinite(r1) & np.isfinite(r0) & (np.cos(np.asarray(angles)) > 0) & (near < self.cfg.moving_near_m)
                thr = np.maximum(self.cfg.moving_m, self.cfg.moving_sigmas * self.p.lidar_sigma(np.nan_to_num(near)))
                ch = ok & (np.abs(r1 - r0) > thr)
                # moving_beams neighbouring beams (the scan wraps around)
                run = ch.copy()
                for k in range(1, self.cfg.moving_beams):
                    run &= np.roll(ch, -k)
                if run.any():
                    self.t_moved = t
        return t - self.t_moved <= self.cfg.moving_hold_s

    def assist(self, angles, ranges, steer: float) -> float | None:
        """The steering nearest to the policy's (within assist_steps) whose arc has route_m free, or None."""
        for dstep in self.cfg.assist_steps:
            for sgn in (1.0, -1.0):
                s_alt = float(np.clip(steer + sgn * dstep, -1.0, 1.0))
                if s_alt != steer and self.path_distance(angles, ranges, s_alt) >= self.cfg.route_m:
                    return s_alt
        return None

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
            if c.stop_m <= d < c.slow_m:
                s_alt = self.assist(angles, ranges, steer)
                if s_alt is not None:
                    if not self._assisting:
                        self.counts["assist"] += 1
                    self._assisting, self.mode = True, "slow"
                    if t - self.t_go > c.progress_s:
                        self.backups = 0
                    return s_alt, THROTTLE_MIN, {**info, "state": "assist"}
            self._assisting = False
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
                self.after_back = True
            else:
                return self.back_steer, -c.reverse_pct, {**info, "state": "back"}

        # waiting: the order below is the guard's choice
        waited = t - self.t_mode
        moving = self._moving(t, angles, ranges)
        if d >= c.route_m + (c.after_back_m if self.after_back else 0.0):   # the policy's own way is clear: go
            self.mode, self.t_go, self.after_back = "slow", t, False
            return float(steer), min(float(throttle_pct), THROTTLE_MIN), {**info, "state": "slow"}
        if waited < c.settle_s or (moving and waited < c.wait_moving_s):
            return float(steer), 0.0, {**info, "state": "wait", "reason": "moving" if moving else "settle"}
        if waited < c.wait_static_s and d <= c.resume_m:
            return float(steer), 0.0, {**info, "state": "wait", "reason": "settle"}
        s_best, d_best, side = self.best_arc(angles, ranges)
        if d_best >= c.route_m:                         # another way is clear: take it for a while
            self.route_steer = s_best
            self.after_back = False
            self._enter("around", t)
            return s_best, THROTTLE_MIN, {**info, "state": "around"}
        if d > c.resume_m:                              # nothing better than the policy's short way: try it slowly
            self.mode, self.t_go, self.after_back = "slow", t, False
            return float(steer), min(float(throttle_pct), THROTTLE_MIN), {**info, "state": "slow"}
        # Back up so the nose swings towards where the policy is trying to turn (it knows where the course
        # goes; a turn that is too tight from here gets room), or towards the more open side if it isn't
        # turning. Backing with the wheels the other way swings the nose to that side.
        want = int(np.sign(steer)) if (abs(steer) >= 0.3 and self.backups < c.open_side_from) else side
        if self.backups < c.max_backups:
            for frac in c.back_options:            # full swing first; then less, straight back, the other way
                back_steer = -float(want) * frac
                if self.path_distance(angles, ranges, back_steer, backward=True) > c.rear_stop_m + 0.05:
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
