"""Car model: BLE latency queue, steering rate limit, first-order drivetrain, coasting.

Kinematics are integrated at the rear axle (heading rate = v * curvature), which is
the reference the full-lock turning test measures. The pose reported to the rest of
the code is the origin (axle midpoint).
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .params import CarParams


class CarModel:
    def __init__(self, params: CarParams, rng: np.random.Generator | None = None):
        self.p = params
        self.rng = rng if rng is not None else np.random.default_rng()
        self.reset(0.0, 0.0, 0.0)

    # ------------------------------------------------------------------ state
    def reset(self, x: float, y: float, theta: float, v: float = 0.0) -> None:
        """Place the car with its origin (axle midpoint) at (x, y)."""
        half_l = 0.5 * self.p.wheelbase
        self.rx = x - half_l * np.cos(theta)   # rear axle
        self.ry = y - half_l * np.sin(theta)
        self.theta = theta
        self.v = v
        self.steer = 0.0          # applied normalized steering in [-1, 1]
        self.t = 0.0
        self._queue: deque[tuple[float, float, float]] = deque()
        self._last_apply = 0.0
        self.cmd_steer = 0.0      # command currently reaching the hub
        self.cmd_throttle = 0.0   # percent

    @property
    def pose(self) -> tuple[float, float, float]:
        half_l = 0.5 * self.p.wheelbase
        return (self.rx + half_l * np.cos(self.theta),
                self.ry + half_l * np.sin(self.theta),
                self.theta)

    # --------------------------------------------------------------- commands
    def send(self, steer: float, throttle_pct: float) -> None:
        """Send a command over the (simulated) BLE link. It arrives after the latency.

        BLE delivers in order, so a command never overtakes an earlier one.
        """
        p = self.p
        delay = p.latency
        if p.latency_jitter > 0 and p.latency > 0:
            # lognormal with the configured mean and std (the measured delays are right-skewed)
            s2 = np.log1p((p.latency_jitter / p.latency) ** 2)
            delay = self.rng.lognormal(np.log(p.latency) - 0.5 * s2, np.sqrt(s2))
            delay = float(np.clip(delay, p.latency_min_ratio * p.latency, p.latency_max_ratio * p.latency))
        t_apply = max(self.t + max(delay, 0.0), self._last_apply)
        self._last_apply = t_apply
        self._queue.append((t_apply, float(np.clip(steer, -1, 1)), float(throttle_pct)))

    # ---------------------------------------------------------------- physics
    def step(self, dt: float) -> None:
        p = self.p
        self.t += dt
        while self._queue and self._queue[0][0] <= self.t + 1e-9:
            _, self.cmd_steer, self.cmd_throttle = self._queue.popleft()

        # steering servo: rate limited toward the command
        max_ds = p.steer_rate * dt
        self.steer += float(np.clip(self.cmd_steer - self.steer, -max_ds, max_ds))

        # drivetrain
        moving = self.v > 0.02
        v_cmd = p.steady_speed(self.cmd_throttle, moving=moving)
        if v_cmd >= self.v:
            tau = (p.tau_base + p.tau_per_mps * v_cmd) * p.tau_scale
            dv = (v_cmd - self.v) * (1.0 - np.exp(-dt / tau))
        else:
            # slowing down is limited by the measured coasting deceleration
            a_coast = (p.coast_c0 + p.coast_c1 * self.v) * p.decel_scale
            if v_cmd <= 0.0:
                dv = -a_coast * dt   # motor off: coast to a stop (finite stop time)
            else:
                tau = (p.tau_base + p.tau_per_mps * self.v) * p.tau_scale
                dv = -min((self.v - v_cmd) * (1.0 - np.exp(-dt / tau)), a_coast * dt)
        v0 = self.v
        self.v = max(0.0, self.v + dv)

        # kinematic bicycle at the rear axle, exact arc integration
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
