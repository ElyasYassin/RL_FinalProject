"""Policy + the car's guard (RecoveryGuard REAL_CAR) + TurnAround in two scenes from the room, 2D sim (T25/T26).

    python pi/test_room_2d.py policies/ppo_t25_room.onnx policies/ppo_t21_mix_cont.onnx [--csv out.csv]

Replays the policies; nothing is trained. Car: the calibrated car (legocar/calib.py REAL_20261206) with the
full-lock curvature measured in the turn-arounds (1.82 1/m), no latency jitter, lidar noise on.

- gap: a wall 1.6 m ahead with one 0.38 m opening (twice the car's width), 27 starts (opening at y -0.4/0/+0.4,
  car at y -0.3/0/+0.3, heading -23/0/+23 deg). Through = the car's centre past x = 2.0 within 60 s.
  Counts the guard's stops (go/slow/assist -> wait) and back-ups per run, and turn-arounds.
- photo: the spot of the 2026-12-06 21:45 drive (data/real_runs/20261206_214558): spray can 8 cm ahead of the
  nose, canister 5 cm off the right side, bottle behind-left, walls 0.5 m left and 0.55 m right. 20 noise seeds.
  Out = the car's centre 0.6 m from the start without a touch within 60 s, before two failed turn-arounds.
A touch = the 0.35 x 0.19 m outline (isaac/footprint.py) reaches a wall or object.
"""
import argparse
import csv
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "pi"), str(ROOT / "isaac")]
from legocar.calib import REAL_20261206  # noqa: E402
from legocar.deploy import ObsBuilder, OnnxPolicy, car_to_raw_degrees, to_command  # noqa: E402
from legocar.geometry import cull_segments, raycast  # noqa: E402
from legocar.guard import REAL_CAR, RecoveryGuard, ReversibleCarModel  # noqa: E402
import footprint  # noqa: E402
from turnaround import TurnAround  # noqa: E402

N_RAW = 180
OFF = -np.pi + (np.arange(N_RAW) + 0.5) * (2 * np.pi / N_RAW)
RAW_DEG = car_to_raw_degrees(OFF, 0.0)
REAL = REAL_20261206.with_(latency_jitter=0.0, max_curvature=1.82)
GAP_STARTS = [(gy, y0, th0) for gy in (0.0, 0.4, -0.4) for y0 in (-0.3, 0.0, 0.3) for th0 in (-0.4, 0.0, 0.4)]


def gap_world(gap=0.38, gy=0.0, wall_x=1.6):
    H = 1.2
    s = [((-1.0, -H), (4.0, -H)), ((-1.0, H), (4.0, H)), ((-1.0, -H), (-1.0, H)), ((4.0, -H), (4.0, H)),
         ((wall_x, -H), (wall_x, gy - gap / 2)), ((wall_x, gy + gap / 2), (wall_x, H)),
         ((wall_x + 0.05, -H), (wall_x + 0.05, gy - gap / 2)), ((wall_x + 0.05, gy + gap / 2), (wall_x + 0.05, H)),
         ((wall_x, gy - gap / 2), (wall_x + 0.05, gy - gap / 2)), ((wall_x, gy + gap / 2), (wall_x + 0.05, gy + gap / 2))]
    return np.array(s, float)


def _box(cx, cy, w, h):
    a, b, c, d = (cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2), (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2)
    return [(a, b), (b, c), (c, d), (d, a)]


def photo_world():
    s = [((-1.5, 0.5), (1.2, 0.5)), ((-1.5, -0.55), (1.2, -0.55)), ((1.2, -0.55), (1.2, 0.5)), ((-1.5, -0.55), (-1.5, 0.5))]
    s += _box(0.175 + 0.08 + 0.033, 0.0, 0.066, 0.066)          # spray can, 8 cm before the nose
    s += _box(0.02, -0.095 - 0.05 - 0.04, 0.08, 0.08)           # wipes canister, 5 cm off the right side
    s += _box(-0.40, 0.20, 0.07, 0.07)                          # bottle behind-left
    return np.array(s, float)


def drive(pol_path, segs, pose, seed, noise_seed, done, seconds=60.0, give_up=False):
    """Runs policy + guard + turn-around from pose; done(x, y) -> True ends the run as a success; give_up: end
    after two failed turn-arounds (as car_loop.py does). Returns (result, t, stops, back-ups, turn-arounds)."""
    p = REAL
    car = ReversibleCarModel(p, np.random.default_rng(seed))
    car.reset(*pose)
    pol = OnnxPolicy(pol_path)
    ob = ObsBuilder(pol.include_speed, 0.0, n_beams=pol.n_beams)
    g = RecoveryGuard(p, REAL_CAR)
    ta = TurnAround(g)
    nrng = np.random.default_rng(noise_seed)
    x, y, th = car.pose
    stops = backs = 0
    last = "go"
    for k in range(int(seconds / 0.1)):
        t = k * 0.1
        o = np.array([x + math.cos(th) * p.lidar_x, y + math.sin(th) * p.lidar_x])
        r = raycast(o, th + OFF, segs, p.lidar_max_range)
        r = r + nrng.normal(0, 1, N_RAW) * p.lidar_sigma(r)
        r = np.where(r < p.lidar_min_range, 0.0, r)
        a = pol(ob.build(RAW_DEG, r, car.v if pol.include_speed else None))
        ob.record(a)
        st, thr = to_command(a)
        out = ta.step(t, x, y, th, OFF, r) if ta.active else None
        if out is not None:
            st, thr, info = out
        else:
            if give_up and ta.fails >= 2:
                return "stuck", t, stops, backs, ta.count
            st, thr, info = g(st, thr, OFF, r, t)
            if ta.watch(t, x, y, info["state"], info.get("reason", "")):
                ta.start(t, x, y, th, OFF, r)
                st, thr, info = ta.step(t, x, y, th, OFF, r)
        s = info["state"]
        stops += s == "wait" and last in ("go", "slow", "assist")
        backs += s == "back" and last != "back"
        last = s
        car.send(st, thr)
        for _ in range(10):
            car.step(0.01)
            x, y, th = car.pose
            if footprint.touching(cull_segments(segs, np.array([x, y]), 0.3), x, y, th, False):
                return "hit", t, stops, backs, ta.count
        if done(x, y):
            return "ok", t, stops, backs, ta.count
    return "timeout", seconds, stops, backs, ta.count


def _gap_done(x, y):
    return x > 2.0


def _photo_done(x, y):
    return math.hypot(x, y) > 0.6


def job(args):
    pol, scene, i = args
    if scene == "gap":
        gy, y0, th0 = GAP_STARTS[i]
        return pol, scene, drive(pol, gap_world(0.38, gy), (0.0, y0, th0), i, 1000 + i, _gap_done)
    return pol, scene, drive(pol, photo_world(), (0.0, 0.0, 0.0), i, 500 + i, _photo_done, give_up=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policies", nargs="+")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--photo-runs", type=int, default=20)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    jobs = [(p, "gap", i) for p in a.policies for i in range(len(GAP_STARTS))]
    jobs += [(p, "photo", i) for p in a.policies for i in range(a.photo_runs)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(job, jobs))
    rows = []
    print(f"{'policy':60s} {'gap through':>11s} {'hits':>4s} {'stops':>5s} {'backs':>5s} {'turns':>5s}   "
          f"{'photo out':>9s} {'hits':>4s} {'median s':>8s} {'turns':>5s}")
    for p in a.policies:
        g = [r for q, sc, r in res if q == p and sc == "gap"]
        f = [r for q, sc, r in res if q == p and sc == "photo"]
        f_ok = [r[1] for r in f if r[0] == "ok"]
        row = {"policy": Path(p).stem,
               "gap_through": sum(r[0] == "ok" for r in g), "gap_runs": len(g), "gap_hits": sum(r[0] == "hit" for r in g),
               "gap_stops": round(float(np.mean([r[2] for r in g])), 2), "gap_backups": round(float(np.mean([r[3] for r in g])), 2),
               "gap_turns": round(float(np.mean([r[4] for r in g])), 2),
               "photo_out": len(f_ok), "photo_runs": len(f), "photo_hits": sum(r[0] == "hit" for r in f),
               "photo_median_s": round(float(np.median(f_ok)), 1) if f_ok else float("nan"),
               "photo_turns": round(float(np.mean([r[4] for r in f])), 2)}
        rows.append(row)
        print(f"{row['policy'][:60]:60s} {row['gap_through']:>7d}/{row['gap_runs']:<3d} {row['gap_hits']:>4d} "
              f"{row['gap_stops']:>5.1f} {row['gap_backups']:>5.1f} {row['gap_turns']:>5.2f}   "
              f"{row['photo_out']:>5d}/{row['photo_runs']:<3d} {row['photo_hits']:>4d} {row['photo_median_s']:>8.1f} "
              f"{row['photo_turns']:>5.2f}")
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("csv:", a.csv)


if __name__ == "__main__":
    main()
