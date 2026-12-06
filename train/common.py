"""Shared pieces for training and evaluation.

Seed ranges keep training, validation and test courses apart. Courses are drawn from
the same generator, so "held out" means different random courses, never the same ones:
  training:   each worker's own RNG stream, seeded from the run seed
  validation: reset seeds 50_000 + i (used to pick the best checkpoint)
  test:       reset seeds 100_000 + i (only used by scripts/eval_policy.py)
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import gymnasium as gym
import numpy as np

import legocar  # noqa: F401  (registers LegoCar-v0)
from legocar.faults import Faults
from legocar.params import NOMINAL, CarParams

ROOT = Path(__file__).resolve().parents[1]
VAL_SEED0 = 50_000
TEST_SEED0 = 100_000


def make_env(dr_mode: str = "none", course: str = "train", include_speed: bool = True, **kw) -> gym.Env:
    return gym.make("LegoCar-v0", dr_mode=dr_mode, course=course, include_speed=include_speed, **kw)


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "legocar", "train", "scripts"],
                                             cwd=ROOT, text=True).strip())
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


# Shifted parameter sets for the transfer stand-in (T9). Each is a plausible way the
# real car could differ from the calibrated sim. They stay inside or just past the
# "dynamics" randomization ranges, so they test robustness, not impossible cars.
SHIFTS: dict[str, CarParams] = {
    "nominal": NOMINAL,
    "latency_100ms": NOMINAL.with_(latency=0.100, latency_jitter=0.036),
    "latency_150ms": NOMINAL.with_(latency=0.150, latency_jitter=0.045),
    "weak_motor": NOMINAL.with_(motor_gain=0.8, tau_scale=1.5, start_throttle=30.0),
    "slow_steer": NOMINAL.with_(steer_rate=NOMINAL.steer_rate * 0.5),
    "lidar_noisy": NOMINAL.with_(lidar_noise_scale=3.0, lidar_dropout=0.10, lidar_yaw=np.deg2rad(2.0)),
    "combined": NOMINAL.with_(latency=0.100, latency_jitter=0.036, motor_gain=0.85, tau_scale=1.4,
                              steer_rate=NOMINAL.steer_rate * 0.6, lidar_noise_scale=2.0, lidar_dropout=0.05),
}


# Fault conditions (legocar/faults.py): things breaking rather than parameters drifting.
# Magnitudes sit at or just past the edge of the "robust" training ranges. Policies
# trained without "robust" never saw any of these.
FAULTS: dict[str, tuple[CarParams, Faults]] = {
    "misaligned": (NOMINAL, Faults(steer_bias=0.15, steer_asym=0.2)),
    "understeer": (NOMINAL, Faults(understeer=0.6)),
    "stuck_wheel": (NOMINAL, Faults(stick_rate=0.08, stick_depth=(0.5, 1.0))),
    "glare": (NOMINAL, Faults(glare_on=0.10, glare_width_deg=45.0)),
    "glare_phantom": (NOMINAL, Faults(glare_on=0.10, glare_width_deg=45.0, glare_mode="phantom")),
    "missed_scans": (NOMINAL, Faults(scan_stale=0.10, cmd_drop=0.10)),
    "faults_all": (SHIFTS["combined"], Faults(steer_bias=0.08, steer_asym=0.1, understeer=0.3,
                                              stick_rate=0.05, glare_on=0.05, scan_stale=0.05, cmd_drop=0.05)),
}


def condition(name: str) -> tuple[CarParams, Faults | None]:
    """Evaluation condition by name: a parameter shift (SHIFTS) or a fault (FAULTS)."""
    return FAULTS[name] if name in FAULTS else (SHIFTS[name], None)


def run_episodes(policy_fn, n: int, course: str = "train", params: CarParams | None = None,
                 include_speed: bool = True, seed0: int = TEST_SEED0, env_kwargs: dict | None = None,
                 faults: Faults | None = None) -> dict:
    """Roll out a deterministic policy `policy_fn(obs) -> action` on n fixed courses.

    Returns success / collision / timeout rates, mean progress, mean speed and the
    per-episode outcomes. With params=None the car uses NOMINAL (no randomization).
    env_kwargs go to the env (e.g. movers=(0, 2), collision_margin=0.03 for T19 runs).
    """
    env = make_env("none", course, include_speed, **(env_kwargs or {})).unwrapped
    p = params if params is not None else NOMINAL
    out = {"success": [], "collision": [], "progress": [], "speed": [], "steps": []}
    for i in range(n):
        obs, _ = env.reset(seed=seed0 + i, options={"params": p, "faults": faults})
        done, speeds, steps = False, [], 0
        while not done:
            obs, _, term, trunc, info = env.step(policy_fn(obs))
            speeds.append(info["speed"])
            steps += 1
            done = term or trunc
        out["success"].append(bool(info["success"]))
        out["collision"].append(bool(info["collision"]))
        out["progress"].append(float(min(info["progress"], 1.0)))
        out["speed"].append(float(np.mean(speeds)))
        out["steps"].append(steps)
    env.close()
    s, c = np.array(out["success"]), np.array(out["collision"])
    return {
        "episodes": n,
        "success_rate": float(s.mean()),
        "collision_rate": float(c.mean()),
        "timeout_rate": float((~s & ~c).mean()),
        "mean_progress": float(np.mean(out["progress"])),
        "mean_speed": float(np.mean(out["speed"])),
        "per_episode": out,
    }
