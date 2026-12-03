"""Calibrated car parameters and domain-randomization ranges.

Values marked MEASURED come from the real-car tests (9/28 data and the measurement
checklist). Values marked PLACEHOLDER must be replaced once measured; see README.
Origin convention: midpoint between the axles, on the car's centerline, x forward,
y left.
"""

from __future__ import annotations

from dataclasses import dataclass, replace, asdict

import numpy as np


@dataclass(frozen=True)
class CarParams:
    # --- geometry ---------------------------------------------------------------
    wheelbase: float = 0.240        # m, MEASURED
    length: float = 0.350           # m, MEASURED (overall body)
    width: float = 0.190            # m, MEASURED (overall, outer tire to outer tire)
    body_x_offset: float = 0.0      # m, body center relative to origin. ASSUMED
    lidar_x: float = 0.140          # m, MEASURED
    lidar_y: float = 0.0            # m. Checklist says 85 mm, but photos show the lidar centered
                                    # (the arrow in the photo starts at an off-center piece)
    lidar_yaw: float = 0.0          # rad, mounting yaw error (randomized under "sensor")

    # --- steering ------------------------------------------------------------------
    # Full lock: 38.8 deg heading change over 402.6 mm of travel -> 1.68 1/m.
    max_curvature: float = 1.68     # 1/m, MEASURED (left/right symmetric within 0.3%)
    steer_gain: float = 1.0         # multiplier on curvature (understeer / slip)
    steer_rate: float = 4.0         # normalized steer units per s (2 = full range); lock to lock in 0.5 s. PLACEHOLDER

    # --- drivetrain ----------------------------------------------------------------
    # Steady speed v = slope*u + offset, u = throttle in percent. Fit to 20..100 %.
    speed_slope: float = 0.0102     # m/s per %, MEASURED
    speed_offset: float = -0.094    # m/s, MEASURED
    start_throttle: float = 25.0    # %, needed to start from rest (20 % did not move)
    motor_gain: float = 1.0         # multiplier on steady speed
    # First-order lag toward commanded speed: tau = tau_base + tau_per_mps * v_cmd.
    # Fit to time to 90 % of steady speed: 0.30 s (20 %) .. 0.44 s (100 %).
    tau_base: float = 0.13          # s, FIT
    tau_per_mps: float = 0.065      # s per (m/s), FIT
    tau_scale: float = 1.0
    # Deceleration with the motor at zero, a = c0 + c1*v. Stop distances at 40..100 %
    # fit v^2/(2a) with a nearly constant 2.6..2.9 m/s^2 (the hub appears to brake).
    # The logged "decel" column is v/stop_time; stop times exceed v/a by a constant
    # ~0.17 s, consistent with a fixed delay in the timing, so they are not used.
    coast_c0: float = 2.74          # m/s^2, FIT to stop distances
    coast_c1: float = 0.0           # 1/s
    decel_scale: float = 1.0

    # --- BLE actuation latency -------------------------------------------------------
    # Measured: mean 40 ms, min 15, max 150, std 18 (right-skewed). Each command's delay
    # is drawn from a lognormal with this mean and std, clipped to the measured
    # min/max (stored as ratios of the mean so they scale under randomization).
    latency: float = 0.040          # s, mean. MEASURED
    latency_jitter: float = 0.018   # s, std. MEASURED
    latency_min_ratio: float = 0.375  # 15 / 40 ms
    latency_max_ratio: float = 3.75   # 150 / 40 ms

    # --- other -------------------------------------------------------------------------
    mass: float = 1.93              # kg, MEASURED; not used by the kinematic model

    # --- sensing -----------------------------------------------------------------------
    # STL-19P datasheet: range 0.03-12 m (white, 80 %), 0.03-8 m (black, 4 %);
    # accuracy 10 mm up to 0.5 m, 20 mm for 0.5-2 m, 30 mm beyond. We use the
    # accuracy figures as the noise std (conservative), scaled by lidar_noise_scale.
    lidar_max_range: float = 12.0   # m, DATASHEET
    lidar_min_range: float = 0.03   # m, DATASHEET
    lidar_noise_scale: float = 1.0  # multiplier on the datasheet accuracy curve
    lidar_dropout: float = 0.0      # fraction of raw beams lost. NOT IN DATASHEET; measure
    speed_obs_noise: float = 0.02   # m/s, noise on the speed reading. PLACEHOLDER

    def steady_speed(self, throttle_pct: float, moving: bool = True) -> float:
        """Steady-state speed (m/s) for a throttle command in percent."""
        if throttle_pct <= 0.0 or (not moving and throttle_pct < self.start_throttle):
            return 0.0
        v = self.speed_slope * throttle_pct + self.speed_offset
        return max(0.0, v * self.motor_gain)

    def lidar_sigma(self, r: np.ndarray) -> np.ndarray:
        """Range noise std (m) at range r, from the datasheet accuracy table."""
        base = np.where(r <= 0.5, 0.010, np.where(r <= 2.0, 0.020, 0.030))
        return base * self.lidar_noise_scale

    def with_(self, **kwargs) -> "CarParams":
        return replace(self, **kwargs)

    def as_dict(self) -> dict:
        return asdict(self)


NOMINAL = CarParams()


# Ranges per randomization group. ("scale", lo, hi) multiplies the nominal value,
# ("abs", lo, hi) samples the value directly. Multipliers keep the ranges valid once
# placeholders are replaced by measurements.
DR_GROUPS: dict[str, dict[str, tuple[str, float, float]]] = {
    "sensor": {
        "lidar_noise_scale": ("abs", 0.0, 3.0),
        "lidar_dropout": ("abs", 0.0, 0.10),
        "lidar_yaw": ("abs", -np.deg2rad(2.0), np.deg2rad(2.0)),
        "speed_obs_noise": ("abs", 0.0, 0.05),
    },
    "dynamics": {
        "latency": ("scale", 0.5, 3.0),       # 20..120 ms mean
        "latency_jitter": ("scale", 0.5, 2.0),  # 9..36 ms std
        "motor_gain": ("abs", 0.8, 1.2),
        "tau_scale": ("abs", 0.7, 1.6),
        "decel_scale": ("abs", 0.75, 1.25),
        "steer_gain": ("abs", 0.9, 1.1),
        "start_throttle": ("abs", 20.0, 30.0),
        "steer_rate": ("scale", 0.6, 1.5),
    },
}

DR_MODES = {
    "none": (),
    "sensor": ("sensor",),
    "dynamics": ("dynamics",),
    "all": ("sensor", "dynamics"),
}


def sample_params(rng: np.random.Generator, mode: str, nominal: CarParams = NOMINAL) -> CarParams:
    """Sample one episode's parameters for a randomization mode."""
    if mode not in DR_MODES:
        raise ValueError(f"unknown dr_mode {mode!r}; expected one of {list(DR_MODES)}")
    updates = {}
    for group in DR_MODES[mode]:
        for name, (kind, lo, hi) in DR_GROUPS[group].items():
            x = rng.uniform(lo, hi)
            updates[name] = getattr(nominal, name) * x if kind == "scale" else x
    return nominal.with_(**updates)
