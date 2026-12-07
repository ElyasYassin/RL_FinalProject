"""pi/turnaround.py in the 2D simulator: policy + RecoveryGuard + TurnAround in dead-end corridors.

    python pi/test_turnaround_2d.py policies/ppo_all_seed0_nospeed.onnx

A corridor (0.6-1.0 m wide) closed at x = 2 m, open 3 m behind the start; the car starts at x = 0 facing
the closed end (5 start poses per width). ReversibleCarModel at nominal parameters, no lidar noise. "out" =
the car turned round (heading within 45 deg of backwards) and got 0.5 m back past the start without
touching a wall (the 0.35 x 0.19 m rectangle, isaac/footprint.py). Heading for TurnAround is the sim's exact
yaw (on the car: the hub's IMU).
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p_ in (ROOT, ROOT / "pi", ROOT / "isaac"):
    sys.path.insert(0, str(p_))
from legocar.deploy import ObsBuilder, OnnxPolicy, car_to_raw_degrees, to_command
from legocar.geometry import raycast, cull_segments
from legocar.guard import REAL_CAR, RecoveryGuard, ReversibleCarModel
from legocar.params import NOMINAL
import footprint
from turnaround import TurnAround

def seg(a, b): return [[a, b]]
def world(width=0.8, end=2.0, start=-3.0, pocket=None):
    w = width / 2
    s = seg((start, w), (end, w)) + seg((start, -w), (end, -w)) + seg((end, -w), (end, w))
    return np.array(s, dtype=float)

N_RAW = 180
OFF = -np.pi + (np.arange(N_RAW) + 0.5) * (2 * np.pi / N_RAW)
RAW_DEG = car_to_raw_degrees(OFF, 0.0)

def run(policy_path, width, seconds=60, seed=0, y0=0.0, th0=0.0, verbose=False):
    p = NOMINAL.with_(latency_jitter=0.0)
    car = ReversibleCarModel(p, np.random.default_rng(seed)); car.reset(0.0, y0, th0)
    segs = world(width)
    pol = OnnxPolicy(policy_path); ob = ObsBuilder(pol.include_speed, 0.0)
    g = RecoveryGuard(p, REAL_CAR); ta = TurnAround(g)
    x, y, th = car.pose; states = []; t_out = None; minx_after = None
    for k in range(int(seconds / 0.1)):
        t = k * 0.1
        o = np.array([x + math.cos(th) * p.lidar_x, y + math.sin(th) * p.lidar_x])
        r = raycast(o, th + OFF, segs, p.lidar_max_range)
        a = pol(ob.build(RAW_DEG, r, None)); ob.record(a)
        st, thr = to_command(a)
        if ta.active:
            out = ta.step(t, x, y, th, OFF, r)
            if out is None:
                st, thr, info = g(st, thr, OFF, r, t)
                if verbose: print(f"{t:5.1f} turn done ({ta.last}), x {x:.2f} heading {math.degrees(th):.0f}")
            else:
                st, thr, info = out
        else:
            st, thr, info = g(st, thr, OFF, r, t)
            if ta.watch(t, x, y, info["state"], info.get("reason", "")):
                ta.start(t, x, y, th, OFF, r)
                if verbose: print(f"{t:5.1f} turnaround start (dir {ta.dir:+d}), x {x:.2f} heading {math.degrees(th):.0f}, guard {info['state']} {info.get('reason','')}")
                st, thr, info = ta.step(t, x, y, th, OFF, r)
        states.append(info["state"])
        car.send(st, thr)
        for i in range(10):
            car.step(0.01); x, y, th = car.pose
            part = footprint.touching(cull_segments(segs, np.array([x, y]), 0.3), x, y, th, False)
            if part:
                return dict(result="collision", t=round(t, 1), x=round(x, 2), heading=round(math.degrees(th)), turns=ta.count, part=part)
        if ta.count and math.cos(th) < -0.7 and x < -0.5 and t_out is None:
            t_out = t
            return dict(result="out", t=round(t, 1), x=round(x, 2), heading=round(math.degrees(th)), turns=ta.count)
    return dict(result="timeout", t=seconds, x=round(x, 2), heading=round(math.degrees(th)), turns=ta.count,
                states={s: states.count(s) for s in set(states)})

if __name__ == "__main__":
    pol = sys.argv[1]
    print(run(pol, 0.8, verbose=True))
    for w in (0.6, 0.7, 0.8, 1.0):
        res = [run(pol, w, seed=s, y0=y0, th0=th0) for s, (y0, th0) in enumerate([(0, 0), (0.1, 0.1), (-0.1, -0.15), (0.05, -0.05), (-0.05, 0.2)])]
        print(f"width {w}: " + ", ".join(f"{r['result']}@{r['t']}s/turns{r['turns']}" for r in res))


def run_boxed(policy_path, gap=0.05, seconds=60):
    """Car in a box only `gap` bigger than it on every side: no turn can work. It must not swing the steering
    to and fro, and TurnAround.fails must reach 2 (car_loop.py then ends the run) without touching anything."""
    p = NOMINAL.with_(latency_jitter=0.0)
    car = ReversibleCarModel(p, np.random.default_rng(0)); car.reset(0.0, 0.0, 0.0)
    hx, hy = p.length / 2 + gap, p.width / 2 + gap
    segs = np.array([[(-hx, -hy), (hx, -hy)], [(hx, -hy), (hx, hy)], [(hx, hy), (-hx, hy)], [(-hx, hy), (-hx, -hy)]], float)
    pol = OnnxPolicy(policy_path); ob = ObsBuilder(pol.include_speed, 0.0)
    g = RecoveryGuard(p, REAL_CAR); ta = TurnAround(g)
    x, y, th = car.pose; flips, last_st = 0, None
    for k in range(int(seconds / 0.1)):
        t = k * 0.1
        o = np.array([x + math.cos(th) * p.lidar_x, y + math.sin(th) * p.lidar_x])
        r = raycast(o, th + OFF, segs, p.lidar_max_range)
        a = pol(ob.build(RAW_DEG, r, None)); ob.record(a)
        st, thr = to_command(a)
        if ta.active:
            out = ta.step(t, x, y, th, OFF, r)
            if out is None:
                if ta.fails >= 2:
                    return dict(result="ended (stuck, needs help)", t=round(t, 1), turns=ta.count, steering_flips_in_turn=flips)
                st, thr, info = g(st, thr, OFF, r, t)
            else:
                st, thr, info = out
                if last_st is not None and thr == 0 and np.sign(st) != np.sign(last_st):
                    flips += 1
                last_st = st
        else:
            st, thr, info = g(st, thr, OFF, r, t)
            if ta.watch(t, x, y, info["state"], info.get("reason", "")):
                ta.start(t, x, y, th, OFF, r)
                st, thr, info = ta.step(t, x, y, th, OFF, r)
        car.send(st, thr)
        for i in range(10):
            car.step(0.01); x, y, th = car.pose
            if footprint.touching(segs, x, y, th, False):
                return dict(result="collision", t=round(t, 1))
    return dict(result="timeout", turns=ta.count, fails=ta.fails, steering_flips_in_turn=flips)


if __name__ == "__main__":
    for gap in (0.04, 0.07):
        print(f"boxed in, {gap * 100:.0f} cm each side:", run_boxed(sys.argv[1], gap))
