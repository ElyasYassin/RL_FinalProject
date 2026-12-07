"""Turn around at a dead end: a multi-point turn, then back to the policy.

The policies were trained on courses that always go on, and RecoveryGuard only backs up a few times and
then waits ("stuck"). For long runs in a room the car has to leave a dead end by itself. TurnAround watches
for one: the guard says "stuck", or over the last trigger_s (15 s) the car got less than min_progress_m
(0.30 m) from where it was while the guard was stopping, backing up or driving round busy_frac (70 %) of the
time. That rule was 10 s / 0.35 m / 60 % until the second long drive (2026-12-06 21:15), where it turned the
car round twice while it was working its way slowly through clutter. Then it turns the car
with legs of at most leg_m (back up with full lock one way, drive forward with full lock the other way, so
both legs turn the car the same way), each leg ending early where the guard's path check (lidar, the
car's outline plus 2 cm a side) sees something within end_m (8 cm: at 30 % the car moves ~0.17 m/s on
carpet and needs about 5 cm to stop, counting the scan, BLE and braking), or on a stall. Before each leg it stands still for
settle_s so the steering reaches full lock first (lock to lock 0.36 s on the car). It turns towards the
side with more room. Done when it has turned target_deg and the way straight ahead is free for exit_m (0.40 m);
it gives up after max_s or 1.5 x target_deg and lets the guard wait. A leg switches only if the other way
has room (otherwise it keeps on the current leg while that has room); with both ways blocked it holds still
and gives up after blocked_s ("blocked"). `fails` counts turns in a row that did not finish: car_loop.py ends
the run at 2 ("stuck, needs help"). First long run 2026-12-06: 13 clean turns, then the car got wedged and
the old version swung the steering to and fro on the spot for 30 s.

Heading comes from the caller (on the car: pi/stall.py Odometry, from the hub's IMU), in radians,
counter-clockwise. Kinematics: yaw rate = v x curvature, so with steer +1 (left) a forward leg turns the
car counter-clockwise and a backward leg with steer -1 does too.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class TurnAround:
    def __init__(self, guard, leg_m: float = 0.30, target_deg: float = 150.0, max_s: float = 45.0,
                 trigger_s: float = 15.0, min_progress_m: float = 0.30, busy_frac: float = 0.7,
                 settle_s: float = 0.45, leg_s: float = 3.0, pct: float = 30.0, end_m: float = 0.08,
                 blocked_s: float = 3.0, exit_m: float = 0.40, unwedge_m: float = 0.15, max_unwedge: int = 0):
        self.g = guard
        self.leg_m, self.target, self.max_s = leg_m, math.radians(target_deg), max_s
        self.trigger_s, self.min_progress_m, self.busy_frac = trigger_s, min_progress_m, busy_frac
        self.settle_s, self.leg_s, self.pct, self.end_m, self.blocked_s = settle_s, leg_s, pct, end_m, blocked_s
        self.exit_m = exit_m                # done needs this much free path straight ahead (its own, not the guard's route_m)
        self.unwedge_m, self.max_unwedge = unwedge_m, max_unwedge
        self.fails = 0                     # turns in a row that did not finish ("gave up", "blocked")
        self.active = False
        self.hist: deque = deque()          # (t, x, y, busy)
        self.count = 0
        self.t_done = -math.inf

    # ------------------------------------------------------------------ when
    def watch(self, t: float, x: float, y: float, state: str, reason: str = "") -> bool:
        """Feed every step (not while active). True = start turning now."""
        busy = state in ("wait", "back", "around", "slow", "assist") and reason != "moving"
        self.hist.append((t, x, y, busy))
        while self.hist and self.hist[0][0] < t - self.trigger_s:
            self.hist.popleft()
        if t - self.t_done < 3.0:
            return False
        if state == "wait" and reason == "stuck":
            return True
        if t - self.t_done < self.trigger_s or self.hist[-1][0] - self.hist[0][0] < 0.95 * self.trigger_s:
            return False
        xs = np.array([(h[1], h[2]) for h in self.hist])
        spread = float(np.max(np.hypot(xs[:, 0] - xs[-1, 0], xs[:, 1] - xs[-1, 1])))
        busy = float(np.mean([h[3] for h in self.hist]))
        return spread < self.min_progress_m and busy >= self.busy_frac

    # ------------------------------------------------------------------ how
    def start(self, t: float, x: float, y: float, yaw: float, angles, ranges) -> None:
        g = self.g
        room = {d: g.path_distance(angles, ranges, -d, backward=True) + g.path_distance(angles, ranges, d)
                for d in (1, -1)}
        self.dir = 1 if room[1] >= room[-1] else -1          # +1: turn counter-clockwise (left)
        self.active, self.t0, self.yaw0, self.yaw_prev, self.turned = True, t, yaw, yaw, 0.0
        self.t_blocked = None
        self.unwedges = 0
        self.count += 1
        self._leg("back", t, x, y)

    def _leg(self, kind: str, t: float, x: float, y: float) -> None:
        self.kind, self.t_leg, self.leg_xy = kind, t, (x, y)
        self.steer = 0.0 if kind == "unwedge" else (-self.dir if kind == "back" else self.dir)

    def on_stall(self, t: float, x: float, y: float) -> None:
        if self.active:
            self._leg("fwd" if self.kind == "back" else "back", t, x, y)

    def step(self, t: float, x: float, y: float, yaw: float, angles, ranges):
        """(steer, throttle_pct, info) while turning; None once done (the policy and the guard take over)."""
        g = self.g
        self.turned += _wrap(yaw - self.yaw_prev) * self.dir
        self.yaw_prev = yaw
        info = {"state": "turn", "reason": f"{math.degrees(self.turned):.0f} deg", "d_path": np.inf}
        if self.turned >= self.target and g.path_distance(angles, ranges, 0.0) >= self.exit_m:
            return self._finish(t, "turned")
        if t - self.t0 > self.max_s or self.turned > 1.5 * self.target:
            return self._finish(t, "gave up")
        back = self.kind in ("back", "unwedge")
        d = g.path_distance(angles, ranges, self.steer, backward=back)
        info["d_path"] = d
        if t - self.t_leg < self.settle_s:                     # steer first, standing still
            return float(self.steer), 0.0, info
        moved = math.hypot(x - self.leg_xy[0], y - self.leg_xy[1])
        if self.kind == "unwedge":                             # straight back, then choose the side again
            if moved >= self.unwedge_m or d < self.end_m or t - self.t_leg > self.leg_s:
                if abs(self.turned) < math.radians(45):
                    room = {k: g.path_distance(angles, ranges, -k, backward=True) + g.path_distance(angles, ranges, k)
                            for k in (1, -1)}
                    new = 1 if room[1] >= room[-1] else -1
                    if new != self.dir:
                        self.dir, self.turned = new, -self.turned
                self._leg("fwd", t, x, y)
                return float(self.steer), 0.0, info
            return 0.0, -self.pct, info
        if moved >= self.leg_m or d < self.end_m or t - self.t_leg > self.leg_s:
            # switch to the other leg only if it has room; never swing the steering to and fro on the spot
            d_other = g.path_distance(angles, ranges, -self.steer, backward=not back)
            if d_other >= self.end_m:
                self.t_blocked = None
                self._leg("fwd" if back else "back", t, x, y)
                return float(self.steer), 0.0, info
            if d >= self.end_m:                                # the other way is blocked: keep on this one
                self.t_blocked = None
                return float(self.steer), (-self.pct if back else self.pct), info
            # both blocked: a full-lock leg swings the nose or the tail sideways; with room straight behind, back
            # out straight and choose the side again (2026-12-06 21:45: can ahead, canister beside the nose)
            if self.unwedges < self.max_unwedge and g.path_distance(angles, ranges, 0.0, backward=True) >= self.end_m + 0.05:
                self.unwedges += 1
                self.t_blocked = None
                self._leg("unwedge", t, x, y)
                return 0.0, 0.0, info
            if self.t_blocked is None:                         # both blocked: hold still
                self.t_blocked = t
            if t - self.t_blocked > self.blocked_s:
                return self._finish(t, "blocked")
            info["reason"] = "blocked both ways"
            return float(self.steer), 0.0, info
        self.t_blocked = None
        return float(self.steer), (-self.pct if back else self.pct), info

    def _finish(self, t: float, why: str):
        self.active, self.t_done, self.last = False, t, why
        self.fails = 0 if why == "turned" else self.fails + 1
        self.hist.clear()
        self.g.reset()
        return None
