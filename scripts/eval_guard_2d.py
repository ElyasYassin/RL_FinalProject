"""Front guard in the 2D simulator: the Isaac eval setup without Isaac (about 1 min for everything).

    python scripts/eval_guard_2d.py --policies policies/*.onnx --movers 1
    python scripts/eval_guard_2d.py --policies policies/*.onnx --movers 0

Runs FTG and each policy on real_a/real_b for trials k = 0..4 with the guard off, "stop"
(FrontGuard) and "recover" (RecoveryGuard), and prints success / wall / car drove into a cart /
a cart moved into the car / timeout per cell. Same setup as isaac/drive_demo.py's 2D reference
run: course seed 7, start pose seed 10000+k, cart seed 40000+k (isaac/movers.py), no lidar noise,
no BLE jitter, 60 s limit. "recover" uses ReversibleCarModel (reverse not measured on the car).
Writes one row per run to --csv.

--isaac-wheels scores like isaac/drive_demo.py: touching = the 0.35 x 0.19 m rectangle OR one of
Isaac's wheel colliders (spheres reaching 0.126 m sideways, isaac/footprint.py), checked every
10 ms, and the guard is given that width. Without it, touching = the rectangle, as in training.
"""

from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "isaac"))

from legocar.courses import generate_course  # noqa: E402
from legocar.deploy import ObsBuilder, OnnxPolicy, car_to_raw_degrees, throttle_from_action  # noqa: E402
from legocar.dynamics import CarModel  # noqa: E402
from legocar.ftg import follow_the_gap  # noqa: E402
from legocar.geometry import cull_segments, raycast  # noqa: E402
from legocar.guard import FrontGuard, GuardConfig, RecoveryGuard, ReversibleCarModel  # noqa: E402
from legocar.obs import beam_centers, bin_scan  # noqa: E402
from legocar.params import NOMINAL  # noqa: E402
import footprint  # noqa: E402  (isaac/footprint.py, numpy only)
import movers as movers_mod  # noqa: E402  (isaac/movers.py; numpy only unless you author USD)

N_BEAMS, N_RAW, OBS_MAX, CONTROL_DT = 36, 180, 3.0, 0.1
RAW_OFFSETS = -np.pi + (np.arange(N_RAW) + 0.5) * (2 * np.pi / N_RAW)
FORWARD_DEG = 137.0
RAW_DEG = car_to_raw_degrees(RAW_OFFSETS, FORWARD_DEG)
MODES = ("none", "stop", "recover")


def start_pose(course, rng):
    """isaac/drive_demo.py start_pose with rng: LegoCarEnv.reset() pose noise."""
    i0 = int(np.searchsorted(course.s, 0.35))
    th = float(course.tangent[i0])
    th0 = th + rng.uniform(-0.15, 0.15)
    n = np.array([-np.sin(th), np.cos(th)])
    xy = course.centerline[i0] + n * rng.uniform(-0.1, 0.1) * course.width
    return float(xy[0]), float(xy[1]), float(th0)


def controller(policy):
    if policy is None:
        return lambda r, v: follow_the_gap(beam_centers(N_BEAMS), bin_scan(RAW_OFFSETS, r, N_BEAMS, OBS_MAX))[0]
    builder = ObsBuilder(policy.include_speed, FORWARD_DEG, version=policy.version)

    def ctrl(r, v):
        a = policy(builder.build(RAW_DEG, r, v if policy.include_speed else None))
        builder.record(a)
        return np.asarray(a, dtype=np.float64)
    ctrl.version = policy.version     # obs_version 2 (T21): 3 scans and a stop action
    return ctrl


def run(course, start, movers, policy, mode, seconds=60.0, wheels=False, noise_rng=None) -> dict:
    p = NOMINAL.with_(latency_jitter=0.0)
    car = (ReversibleCarModel if mode == "recover" else CarModel)(p, np.random.default_rng(0))
    car.reset(*start)
    gc = GuardConfig(wheels=footprint.WHEEL_CIRCLES) if wheels else GuardConfig()
    guard = {"none": None, "stop": FrontGuard(p, gc), "recover": RecoveryGuard(p, gc)}[mode]
    ctrl = controller(policy)
    x, y, th = car.pose
    for k in range(int(seconds / CONTROL_DT)):
        t = k * CONTROL_DT
        o = np.array([x + np.cos(th) * p.lidar_x, y + np.sin(th) * p.lidar_x])
        segs = np.concatenate([course.segments, movers_mod.all_segments(movers, t)]) if movers else course.segments
        r = raycast(o, th + RAW_OFFSETS, segs, p.lidar_max_range)
        if noise_rng is not None:      # as isaac/drive_demo.py: datasheet noise, too-close returns read 0
            r = r + noise_rng.normal(0, 1, N_RAW) * p.lidar_sigma(r)
            r = np.where(r < p.lidar_min_range, 0.0, r)
        a = ctrl(r, max(car.v, 0.0))
        st, thr = float(a[0]), throttle_from_action(a[1], getattr(ctrl, "version", 1))
        if guard:
            st, thr, _ = guard(st, thr, RAW_OFFSETS, r, t)
        car.send(st, thr)
        for i in range(10):
            prev = car.pose
            car.step(0.01)
            x, y, th = car.pose
            tt = t + (i + 1) * 0.01
            part = footprint.touching(cull_segments(course.segments, np.array([x, y]), 0.3), x, y, th, wheels)
            ms = movers_mod.all_segments(movers, tt)
            mpart = None if part else footprint.touching(ms, x, y, th, wheels)
            if part or mpart:
                prog = course.project(np.array([x, y]))[1] / course.length
                hit = "wall" if part else ("cart_into_car" if footprint.touching(ms, *prev, wheels) else "car_into_cart")
                return {"result": "collision", "hit": hit, "part": part or mpart, "progress": prog, "time_s": round(tt, 2)}
        prog = course.project(np.array([x, y]))[1] / course.length
        if course.project(np.array([x, y]))[1] >= course.length - 0.2:
            return {"result": "success", "hit": "", "part": "", "progress": 1.0, "time_s": t + CONTROL_DT}
    return {"result": "timeout", "hit": "", "part": "", "progress": prog, "time_s": seconds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="*", default=["policies/*.onnx"], help="ONNX files or globs")
    ap.add_argument("--courses", nargs="+", default=["real_a", "real_b"])
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--movers", type=int, default=1)
    ap.add_argument("--mover-speed", type=float, default=0.15)
    ap.add_argument("--walkers", type=int, default=0, help="carts walking along the corridor (legocar/movers.py)")
    ap.add_argument("--walker-speed", type=float, default=0.18)
    ap.add_argument("--course-seed", type=int, default=7, help="for random presets (train, narrow, hallway)")
    ap.add_argument("--csv", default=None, help="default results/guard_2d_movers<N>[_wheels].csv")
    ap.add_argument("--isaac-wheels", action="store_true", help="score Isaac's wheel colliders too (see above)")
    ap.add_argument("--lidar-noise", action="store_true", help="datasheet lidar noise, seeded 20000+k as in Isaac")
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    a = ap.parse_args()

    files = sorted({f for g in a.policies for f in glob.glob(g)})
    ctrls = [("ftg", None)] + [(Path(f).stem, OnnxPolicy(f)) for f in files]
    rows = []
    for cname in a.courses:
        course = generate_course(np.random.default_rng(a.course_seed), cname)
        for k in range(a.trials):
            start = start_pose(course, np.random.default_rng(10_000 + k))
            movers = (movers_mod.place_movers(course, a.movers, a.mover_speed, np.random.default_rng(40_000 + k))
                      if a.movers else [])
            movers += movers_mod.place_walkers(course, a.walkers, a.walker_speed, np.random.default_rng(50_000 + k))
            for name, pol in ctrls:
                for mode in a.modes:
                    rows.append({"controller": name, "course": cname, "trial": k, "guard": mode,
                                 **run(course, start, movers, pol, mode, wheels=a.isaac_wheels,
                                       noise_rng=np.random.default_rng(20_000 + k) if a.lidar_noise else None)})
    out = Path(a.csv) if a.csv else ROOT / "results" / f"guard_2d_movers{a.movers}{'_wheels' if a.isaac_wheels else ''}.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows({**r, "progress": round(r["progress"], 3), "time_s": round(r["time_s"], 1)} for r in rows)

    def cell(rs):
        return "/".join(str(v) for v in (sum(r["result"] == "success" for r in rs), sum(r["hit"] == "wall" for r in rs),
                                         sum(r["hit"] == "car_into_cart" for r in rs),
                                         sum(r["hit"] == "cart_into_car" for r in rs),
                                         sum(r["result"] == "timeout" for r in rs)))
    print(f"2D, {a.movers} cart(s) at {a.mover_speed} m/s, {a.trials} trials per cell"
          + (", Isaac wheel colliders count. " if a.isaac_wheels else ". ") +
          "success / wall / car drove into cart / cart moved into car / timeout")
    print(f"{'controller':28s} {'course':7s}" + "".join(f"{m:>16s}" for m in a.modes))
    for name, _ in ctrls:
        for cname in a.courses:
            print(f"{name:28s} {cname:7s}" + "".join(
                f"{cell([r for r in rows if r['controller'] == name and r['course'] == cname and r['guard'] == m]):>16s}"
                for m in a.modes))
    print(f"{'total':36s}" + "".join(f"{cell([r for r in rows if r['guard'] == m]):>16s}" for m in a.modes))
    print("rows:", out)


if __name__ == "__main__":
    main()
