"""Fault injection for the "robust" training mode and the fault evaluation cells.

Faults are things that go wrong on a real car beyond the smooth parameter spread of
legocar.params (which the "all" mode already randomizes):

  steer_bias      misaligned front wheels: added to the steering command (+ = left)
  steer_asym      left and right steering lock differ: left scaled by (1 + a), right by (1 - a)
  understeer      the car turns less at speed: steering scaled by 1 / (1 + u * v^2)
  stick_*         a wheel sticks or drags: events (per second) during which speed is
                  capped at (1 - depth) of the commanded steady speed; depth 1 = stopped
  glare_*         light on the lidar: a sector fixed in the world (the light source), so
                  it moves across the scan as the car turns. Its beams read no return
                  ("drop": the sector looks open) or, with mode "phantom", some beams
                  read false short ranges. Comes and goes as a Markov chain per scan.
  scan_stale      probability that a scan is missed and the previous one is reused
  cmd_drop        probability that a command is lost over BLE (the car keeps the last one)

All faults act through the commands the car receives and the scan the policy sees, so
the car model (legocar/dynamics.py) and the observation layout are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import NOMINAL, CarParams, sample_params


@dataclass(frozen=True)
class Faults:
    steer_bias: float = 0.0
    steer_asym: float = 0.0
    understeer: float = 0.0
    stick_rate: float = 0.0                       # events per second
    stick_dur: tuple[float, float] = (0.2, 1.5)   # s
    stick_depth: tuple[float, float] = (0.3, 1.0)
    glare_on: float = 0.0                         # per-scan probability a glare episode starts
    glare_persist: float = 0.8                    # per-scan probability it continues
    glare_width_deg: float = 40.0
    glare_mode: str = "drop"                      # "drop" or "phantom"
    glare_phantom_frac: float = 0.3
    scan_stale: float = 0.0
    cmd_drop: float = 0.0

    @property
    def any(self) -> bool:
        return any([self.steer_bias, self.steer_asym, self.understeer, self.stick_rate,
                    self.glare_on, self.scan_stale, self.cmd_drop])


NO_FAULTS = Faults()


def sample_faults(rng: np.random.Generator) -> Faults:
    """Each fault is present in about half the episodes, so clean episodes stay common."""
    on = lambda: rng.random() < 0.5  # noqa: E731
    return Faults(
        steer_bias=rng.uniform(-0.15, 0.15) if on() else 0.0,
        steer_asym=rng.uniform(-0.2, 0.2) if on() else 0.0,
        understeer=rng.uniform(0.0, 0.5) if on() else 0.0,
        stick_rate=rng.uniform(0.02, 0.10) if on() else 0.0,
        glare_on=rng.uniform(0.03, 0.15) if on() else 0.0,
        glare_width_deg=rng.uniform(20.0, 60.0),
        glare_mode="phantom" if rng.random() < 0.3 else "drop",
        scan_stale=rng.uniform(0.0, 0.10) if on() else 0.0,
        cmd_drop=rng.uniform(0.0, 0.10) if on() else 0.0,
    )


def sample_robust(rng: np.random.Generator, nominal: CarParams = NOMINAL) -> tuple[CarParams, Faults]:
    """'robust' mode: everything 'all' randomizes, wider lidar mount and dropout, plus faults."""
    p = sample_params(rng, "all", nominal)
    p = p.with_(lidar_yaw=rng.uniform(-np.deg2rad(5.0), np.deg2rad(5.0)),
                lidar_dropout=rng.uniform(0.0, 0.20))
    return p, sample_faults(rng)


class FaultState:
    """Per-episode state of the faults (stick events, glare, last scan and command)."""

    def __init__(self, f: Faults, rng: np.random.Generator):
        self.f, self.rng = f, rng
        self.stick_left, self.stick_depth = 0.0, 0.0
        self.glare = False
        self.glare_dir = rng.uniform(-np.pi, np.pi)   # world direction of the light
        self.last_cmd: tuple[float, float] | None = None
        self.last_scan: np.ndarray | None = None

    # ---------------------------------------------------------------- actuation
    def command(self, steer: float, throttle_pct: float, v: float) -> tuple[float, float] | None:
        """The command the car actually receives, or None if it is lost."""
        f = self.f
        if self.last_cmd is not None and f.cmd_drop > 0 and self.rng.random() < f.cmd_drop:
            return None
        s = steer * (1.0 + f.steer_asym if steer > 0 else 1.0 - f.steer_asym)
        s = s / (1.0 + f.understeer * v * v) + f.steer_bias
        self.last_cmd = (float(np.clip(s, -1.0, 1.0)), throttle_pct)
        return self.last_cmd

    def physics(self, car, dt: float) -> None:
        """Called after every physics substep: applies a stuck or dragging wheel."""
        f = self.f
        if self.stick_left <= 0 and f.stick_rate > 0 and self.rng.random() < f.stick_rate * dt:
            self.stick_left = self.rng.uniform(*f.stick_dur)
            self.stick_depth = self.rng.uniform(*f.stick_depth)
        if self.stick_left > 0:
            self.stick_left -= dt
            cap = (1.0 - self.stick_depth) * car.p.steady_speed(car.cmd_throttle, moving=True)
            car.v = min(car.v, max(cap, 0.0))

    # ------------------------------------------------------------------- sensing
    def scan(self, raw: np.ndarray, world_angles: np.ndarray) -> np.ndarray:
        """Apply glare to one raw scan (meters at the given world angles)."""
        f = self.f
        if f.glare_on > 0:
            self.glare = self.rng.random() < (f.glare_persist if self.glare else f.glare_on)
        if not self.glare:
            return raw
        d = (world_angles - self.glare_dir + np.pi) % (2 * np.pi) - np.pi
        hit = np.abs(d) < np.deg2rad(f.glare_width_deg) / 2
        raw = raw.copy()
        if f.glare_mode == "phantom":
            ph = hit & (self.rng.random(raw.shape) < f.glare_phantom_frac)
            raw[hit & ~ph] = 0.0
            raw[ph] = self.rng.uniform(0.05, 1.0, int(ph.sum()))
        else:
            raw[hit] = 0.0
        return raw

    def stale(self) -> bool:
        return self.last_scan is not None and self.f.scan_stale > 0 and self.rng.random() < self.f.scan_stale
