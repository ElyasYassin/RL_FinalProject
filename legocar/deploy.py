"""Policy-side pipeline for the car: raw STL-19P scan -> observation -> ONNX -> command.

Implements coord/INTERFACES.md in one place, so the Raspberry Pi and the simulator check
(scripts/eval_onnx_sim.py) run the same code. NumPy only, plus onnxruntime for the
policy. Typical Pi loop, once per lidar scan (10 Hz):

    policy = OnnxPolicy("policies/ppo_all_seed0_nospeed.onnx")
    obs_builder = ObsBuilder(include_speed=policy.include_speed, forward_deg=FORWARD_DEG)
    obs_builder.reset()
    for raw_deg, ranges_m in scans():                     # one full revolution each
        obs = obs_builder.build(raw_deg, ranges_m, speed_mps=None)
        action = policy(obs)                               # [steer, throttle] in [-1, 1]
        obs_builder.record(action)                         # the action history is part of obs
        steer, throttle_pct = to_command(action)           # steer in [-1, 1] (+1 = full left)
        send_ble(steer, throttle_pct)

Stop the car (throttle 0) if no scan arrives for 300 ms or anything raises.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .obs import bin_scan

N_BEAMS = 36
MAX_RANGE = 3.0
N_HIST = 3
THROTTLE_RANGE = (30.0, 60.0)


def raw_to_car_angles(raw_deg: np.ndarray, forward_deg: float) -> np.ndarray:
    """STL-19P angles (degrees, increasing clockwise) -> radians CCW from the car's forward."""
    return -np.deg2rad(np.asarray(raw_deg, dtype=np.float64) - forward_deg)


def car_to_raw_degrees(angles: np.ndarray, forward_deg: float) -> np.ndarray:
    """Inverse of raw_to_car_angles, wrapped to [0, 360). Used by the sim check."""
    return (forward_deg - np.rad2deg(np.asarray(angles, dtype=np.float64))) % 360.0


class ObsBuilder:
    """Builds the observation vector of INTERFACES.md and keeps the action history."""

    def __init__(self, include_speed: bool, forward_deg: float, n_beams: int = N_BEAMS):
        self.include_speed = include_speed
        self.forward_deg = forward_deg
        self.n_beams = n_beams          # T22: 72 for policies trained with --n-beams 72 (OnnxPolicy.n_beams)
        self.reset()

    def reset(self):
        self.hist = [[0.0, -1.0] for _ in range(N_HIST)]

    def build(self, raw_deg, ranges_m, speed_mps: float | None = None) -> np.ndarray:
        """raw_deg: STL-19P angles in degrees; ranges_m: meters (0 or NaN = no return)."""
        ang = raw_to_car_angles(raw_deg, self.forward_deg)
        parts = [bin_scan(ang, ranges_m, self.n_beams, MAX_RANGE) / MAX_RANGE]
        if self.include_speed:
            if speed_mps is None:
                raise ValueError("this policy needs the measured speed (m/s)")
            parts.append([float(np.clip(speed_mps, 0.0, 2.0))])
        parts.append(np.asarray(self.hist, dtype=np.float64).ravel())
        return np.concatenate(parts).astype(np.float32)

    def record(self, action) -> None:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.hist = self.hist[1:] + [[float(a[0]), float(a[1])]]


def to_command(action) -> tuple[float, float]:
    """Action in [-1, 1]^2 -> (steer in [-1, 1], +1 = full left; throttle in percent)."""
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    lo, hi = THROTTLE_RANGE
    return float(a[0]), float(lo + (a[1] + 1.0) * 0.5 * (hi - lo))


class OnnxPolicy:
    """Loads policies/<name>.onnx and its .json; checks the observation length."""

    def __init__(self, onnx_path: str | Path):
        import onnxruntime as ort
        onnx_path = Path(onnx_path)
        self.meta = json.loads(onnx_path.with_suffix(".json").read_text())
        self.include_speed = bool(self.meta["include_speed"])
        self.obs_len = int(self.meta["obs_len"])
        self.n_beams = int(self.meta.get("n_beams", N_BEAMS))       # T22; policies before it have 36
        expected = self.n_beams + int(self.include_speed) + 2 * N_HIST
        if self.obs_len != expected:
            raise ValueError(f"{onnx_path.name}: obs_len {self.obs_len}, expected {expected}")
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if obs.shape != (self.obs_len,):
            raise ValueError(f"observation has shape {obs.shape}, policy expects ({self.obs_len},)")
        return self.sess.run(["action"], {"obs": obs[None].astype(np.float32)})[0][0]
