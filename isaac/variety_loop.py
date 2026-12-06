"""Loop over episodes with the conditions changing every time: course type (including tight
corners), floor texture, moving carts and their speed, start pose, and the controller.

  Watch it live (one Isaac window per episode; each shows the result, then the next starts):
    isaac\\run.bat isaac\\variety_loop.py --gui --policies policies/ppo_all_seed0_nospeed.onnx policies/ppo_sensor_seed0_nospeed.onnx

  Headless stress test (results appended to results/isaac_variety.csv after every episode):
    isaac\\run.bat isaac\\variety_loop.py --episodes 40 --policies policies/*.onnx --ftg

Stop with Ctrl+C, or close the Isaac window while the car is driving. Episode k's conditions
come only from --seed and k, so a run can be repeated exactly. The floor texture is visual
only, and the moving carts and tight corners are things no policy saw in training: this is
a stress test, not part of the transfer evaluation.
"""

from __future__ import annotations

import argparse
import csv
import glob
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COURSES = ("train", "narrow", "tight", "real_a", "real_b")     # also: hallway (--courses hallway)
FLOORS = ("vct", "checker", "concrete", "wood", "carpet", "asphalt")
MOVERS = (0, 1, 2, 3)
MOVER_P = (0.2, 0.35, 0.3, 0.15)
KEYS = ["episode", "controller", "course", "course_seed", "floor", "movers", "movers_placed", "mover_speed", "walkers", "walker_speed", "trial",
        "result", "hit_mover", "hit_part", "progress", "sim_time_s", "mean_speed_mps", "dev_mean_m", "guard_stops"]


def sample(seed: int, k: int, courses, floors) -> dict:
    rng = np.random.default_rng([seed, k])
    return {
        "course": str(rng.choice(courses)),
        "course_seed": int(rng.integers(0, 1_000_000)),
        "floor": str(rng.choice(floors)),
        "movers": int(rng.choice(MOVERS, p=MOVER_P)),
        "mover_speed": round(float(rng.uniform(0.08, 0.25)), 3),
        "trial": k,
    }


def sample_walkers(seed: int, k: int, max_walkers: int) -> dict:
    """Walkers come from their own stream, so --walkers doesn't change the other conditions of episode k."""
    if max_walkers <= 0:
        return {"walkers": 0, "walker_speed": 0.18}
    rng = np.random.default_rng([seed, k, 7])
    return {"walkers": int(rng.integers(1, max_walkers + 1)), "walker_speed": round(float(rng.uniform(0.10, 0.25)), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="*", default=["policies/ppo_all_seed0_nospeed.onnx"], help="ONNX files or globs")
    ap.add_argument("--ftg", action="store_true", help="include Follow-the-Gap in the rotation")
    ap.add_argument("--episodes", type=int, default=0, help="0 = until stopped")
    ap.add_argument("--start", type=int, default=0, help="first episode index (to resume a stopped loop)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gui", action="store_true", help="watch live: one window per episode")
    ap.add_argument("--guard", nargs="?", const="stop", default=None, choices=("stop", "recover"),
                    help="front guard after every controller (drive_demo.py --guard)")
    ap.add_argument("--hold", type=float, default=4.0, help="with --gui: seconds the result stays up")
    ap.add_argument("--courses", nargs="+", default=list(COURSES))
    ap.add_argument("--walkers", type=int, default=0, help="1..N carts per episode walking along the corridor (T20)")
    ap.add_argument("--no-crossing", action="store_true", help="no crossing carts (with --walkers: walkers only)")
    ap.add_argument("--floors", nargs="+", default=list(FLOORS))
    ap.add_argument("--out", default=str(HERE / "out" / "variety"))
    ap.add_argument("--csv", default=str(ROOT / "results" / "isaac_variety.csv"))
    a = ap.parse_args()

    pols = sorted({p for g in a.policies for p in glob.glob(g)})
    ctrls = ([("ftg", None)] if a.ftg else []) + [(Path(p).stem, p) for p in pols]
    if not ctrls:
        sys.exit("no controllers: give --policies that exist, or --ftg")
    csv_p = Path(a.csv)
    csv_p.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_p.exists()
    if new:
        keys = KEYS
    else:                                  # appending: keep that file's columns
        with open(csv_p, newline="") as f0:
            keys = next(csv.reader(f0))
    with open(csv_p, "a", newline="") as fcsv:
        w = csv.DictWriter(fcsv, keys, extrasaction="ignore")
        if new:
            w.writeheader()
        counts = {}
        for k in (itertools.count(a.start) if a.episodes <= 0 else range(a.start, a.start + a.episodes)):
            cfg = sample(a.seed, k, a.courses, a.floors) | sample_walkers(a.seed, k, a.walkers)
            if a.no_crossing:
                cfg["movers"] = 0
            name, pol = ctrls[k % len(ctrls)]
            out = Path(a.out) / (f"ep{k:04d}_{cfg['course']}_{cfg['floor']}_m{cfg['movers']}"
                                 + (f"_w{cfg['walkers']}" if cfg["walkers"] else "") + f"_{name}")
            out.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, str(HERE / "drive_demo.py"), "--course", cfg["course"], "--seed", str(cfg["course_seed"]),
                   "--floor", cfg["floor"], "--movers", str(cfg["movers"]), "--mover-speed", str(cfg["mover_speed"]),
                   "--walkers", str(cfg["walkers"]), "--walker-speed", str(cfg["walker_speed"]),
                   "--trial", str(k), "--out", str(out),
                   "--assets-dir", str(Path(a.out) / "_assets")]     # own USD files: safe beside an eval run
            cmd += ["--controller", "policy", "--policy", pol] if pol else ["--controller", "ftg"]
            cmd += ["--gui", "--hold", str(a.hold), "--gui-wait", "3"] if a.gui else ["--no-render"]
            cmd += ["--guard", a.guard] if a.guard else []
            print(f"[loop] episode {k}: {name} | course {cfg['course']} (seed {cfg['course_seed']}) | floor {cfg['floor']}"
                  f" | {cfg['movers']} moving cart(s) at {cfg['mover_speed']} m/s"
                  + (f" | {cfg['walkers']} walking cart(s) at {cfg['walker_speed']} m/s" if cfg["walkers"] else ""), flush=True)
            t0 = time.time()
            with open(out / "stdout.txt", "w") as fo:     # a file, not a pipe (see eval_isaac.py)
                subprocess.run(cmd, stdout=fo, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=ROOT)
            log_p = out / "log.json"
            if not log_p.exists():
                if a.gui:
                    print("[loop] no result (window closed mid-drive?): stopping", flush=True)
                    break
                row = {"episode": k, "controller": name, **cfg, "result": "error"}
            else:
                lg = json.loads(log_p.read_text())
                row = {"episode": k, "controller": name, **cfg, "movers_placed": len(lg.get("movers", [])),
                       "result": lg["result"], "hit_mover": lg.get("hit_mover", False),
                       "hit_part": lg.get("hit_part") or "", "progress": lg["progress"],
                       "sim_time_s": lg["sim_time_s"], "mean_speed_mps": lg["mean_speed_mps"],
                       "dev_mean_m": lg["isaac_vs_2d_path_deviation_m"]["mean"],
                       "guard_stops": (lg.get("guard") or {}).get("stops")}
            w.writerow(row)
            fcsv.flush()
            c = counts.setdefault(name, [0, 0])
            c[0] += row["result"] == "success"
            c[1] += 1
            tally = ", ".join(f"{n} {s}/{t}" for n, (s, t) in counts.items())
            print(f"[loop]   -> {row['result']}" + (" (hit a cart)" if row.get("hit_mover") else "")
                  + (f" [{row['hit_part']}]" if row.get("hit_part") else "")
                  + f", progress {row.get('progress')}, {time.time() - t0:.0f} s  | so far: {tally}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[loop] stopped", flush=True)
