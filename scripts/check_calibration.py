"""Compare the simulated car against the real-car measurements, then smoke-test the env.

Run from the repository root:  python scripts/check_calibration.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gymnasium as gym  # noqa: E402
from gymnasium.utils.env_checker import check_env  # noqa: E402

import legocar  # noqa: E402,F401
from legocar.dynamics import CarModel  # noqa: E402
from legocar.params import NOMINAL  # noqa: E402

DT = 0.01
NO_LATENCY = NOMINAL.with_(latency=0.0, latency_jitter=0.0)

# measured on smooth tile, 9/28/2026
SPEED = {20: 0.110, 40: 0.314, 60: 0.515, 80: 0.717, 100: 0.928}          # m/s, rolling start
T90 = {20: 0.30, 40: 0.34, 60: 0.34, 80: 0.43, 100: 0.43}                  # s, from rest
STOP = {40: (0.287, 0.017), 60: (0.393, 0.051), 80: (0.430, 0.097), 100: (0.483, 0.150)}  # (s, m)
TURN_DEG, TURN_DIST = 38.8, 0.4026


def run(car: CarModel, seconds: float, steer: float, throttle: float):
    car.send(steer, throttle)
    for _ in range(int(round(seconds / DT))):
        car.step(DT)


def check_speed():
    print("\nSteady speed (rolling start)        measured   sim")
    for u, v_meas in SPEED.items():
        car = CarModel(NO_LATENCY)
        car.reset(0, 0, 0, v=0.1)
        run(car, 3.0, 0.0, u)
        print(f"  {u:3d}%                              {v_meas:6.3f}   {car.v:6.3f}")


def check_accel():
    print("\nTime to 90% of steady speed (rest) measured   sim")
    for u, t_meas in T90.items():
        car = CarModel(NO_LATENCY)
        car.reset(0, 0, 0)
        car.send(0.0, u)
        v_ss = NO_LATENCY.steady_speed(u, moving=True)
        t = None
        for k in range(300):
            car.step(DT)
            if t is None and car.v >= 0.9 * v_ss:
                t = (k + 1) * DT
        note = "  (did not start: matches '20% did not move')" if t is None else ""
        print(f"  {u:3d}%                              {t_meas:6.2f}   {t if t else float('nan'):6.2f}{note}")


def check_stop():
    print("\nStop after throttle -> 0            measured (s, mm)   sim (s, mm)")
    print("  (calibrated to distance; measured times include a ~0.17 s offset, see params.py)")
    for u, (t_meas, d_meas) in STOP.items():
        car = CarModel(NO_LATENCY)
        car.reset(0, 0, 0, v=0.1)
        run(car, 3.0, 0.0, u)
        x0 = car.pose[0]
        car.send(0.0, 0.0)
        t = 0.0
        while car.v > 0 and t < 3:
            car.step(DT)
            t += DT
        print(f"  {u:3d}%                              {t_meas:5.2f}, {d_meas*1000:5.0f}      {t:5.2f}, {(car.pose[0]-x0)*1000:5.0f}")


def check_turn():
    print("\nFull-lock heading change over 402.6 mm   measured   sim")
    for side, steer in (("left", 1.0), ("right", -1.0)):
        car = CarModel(NO_LATENCY)
        car.reset(0, 0, 0, v=0.1)
        car.send(steer, 40)
        for _ in range(200):          # let speed and steering settle
            car.step(DT)
        th0 = car.theta
        rx, ry = car.rx, car.ry
        dist = 0.0
        while dist < TURN_DIST:
            car.step(DT)
            dist += np.hypot(car.rx - rx, car.ry - ry)
            rx, ry = car.rx, car.ry
        dth = np.rad2deg((car.theta - th0 + np.pi) % (2 * np.pi) - np.pi)
        print(f"  {side:5s}                                  {TURN_DEG:5.1f}    {abs(dth):5.1f}")


def check_latency():
    print("\nLatency: a steering command should start moving the wheels after p.latency")
    car = CarModel(NOMINAL.with_(latency_jitter=0.0))
    car.reset(0, 0, 0, v=0.3)
    car.send(1.0, 40)
    t = 0.0
    while car.steer == 0.0:
        car.step(DT)
        t += DT
    print(f"  configured {NOMINAL.latency*1000:.0f} ms, observed {t*1000:.0f} ms")


def check_env_api():
    print("\nGymnasium API check")
    for mode in ("none", "sensor", "dynamics", "all"):
        env = gym.make("LegoCar-v0", dr_mode=mode).unwrapped
        check_env(env, skip_render_check=True)
        print(f"  dr_mode={mode:9s} ok, obs dim {env.observation_space.shape[0]}")


def rollout_stats(n_episodes: int = 20):
    print("\nRandom-policy rollouts (train courses)")
    env = gym.make("LegoCar-v0", dr_mode="all")
    steps, t0 = 0, time.perf_counter()
    outcomes = {"collision": 0, "success": 0, "truncated": 0}
    prog = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep)
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            steps += 1
            done = term or trunc
        outcomes["collision" if info["collision"] else "success" if info["success"] else "truncated"] += 1
        prog.append(info["progress"])
    dt = time.perf_counter() - t0
    print(f"  {steps} steps in {dt:.1f} s -> {steps/dt:.0f} steps/s (single process)")
    print(f"  outcomes {outcomes}, mean progress {np.mean(prog):.1%}")

    print("\nStraight-ahead policy on empty courses (expects collisions at the first bend)")
    env = gym.make("LegoCar-v0", course="empty")
    obs, info = env.reset(seed=0)
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(np.array([0.0, 0.0]))
        done = term or trunc
    print(f"  collision={info['collision']} progress={info['progress']:.1%} s={info['s']:.2f} m")


if __name__ == "__main__":
    check_speed()
    check_accel()
    check_stop()
    check_turn()
    check_latency()
    check_env_api()
    rollout_stats()
