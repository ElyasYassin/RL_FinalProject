"""Run FTG and exported policies on the real-course layouts in Isaac Sim (physics only).

  isaac\\run.bat isaac\\eval_isaac.py --policies policies/*.onnx --courses real_a real_b --trials 5

Each (controller, course, trial) is one drive_demo.py process with --no-render --trial k,
so trial k starts from the same perturbed pose for every controller. Writes the per-run
rows and a per-(controller, course) summary to results/isaac_eval.csv and
results/isaac_summary.csv (with --movers N: results/isaac_*_movers<N>_v<speed>.csv, plus a
hit_mover column; with --guard [stop|recover]: a _guard or _recover suffix and the guard's counts).
About 30 s per run, mostly Isaac startup.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="*", default=["policies/*.onnx"], help="ONNX files or globs")
    ap.add_argument("--courses", nargs="+", default=["real_a", "real_b"])
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--no-ftg", action="store_true")
    ap.add_argument("--movers", type=int, default=0, help="moving carts per course (drive_demo.py --movers)")
    ap.add_argument("--mover-speed", type=float, default=0.15)
    ap.add_argument("--walkers", type=int, default=0, help="carts walking along the corridor (drive_demo.py --walkers)")
    ap.add_argument("--walker-speed", type=float, default=0.18)
    ap.add_argument("--guard", nargs="?", const="stop", default=None, choices=("stop", "recover"),
                    help="front guard after every controller (drive_demo.py --guard)")
    ap.add_argument("--out", default=str(HERE / "out" / "eval"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args()

    suffix = (f"_movers{a.movers}_v{a.mover_speed:g}" if a.movers else "") + (
        f"_walkers{a.walkers}_v{a.walker_speed:g}" if a.walkers else "") + {None: "", "stop": "_guard", "recover": "_recover"}[a.guard]
    pols = sorted({p for g in a.policies for p in glob.glob(g)})
    ctrls = ([] if a.no_ftg else [("ftg", None)]) + [(Path(p).stem, p) for p in pols]
    rows = []
    t0 = time.time()
    n_total = len(ctrls) * len(a.courses) * a.trials
    for course in a.courses:
        for trial in range(a.trials):
            for name, pol in ctrls:          # interleaved, like the real-car protocol
                out = Path(a.out) / f"{course}_{name}{suffix}_t{trial}"
                cmd = [sys.executable, str(HERE / "drive_demo.py"), "--course", course, "--trial", str(trial),
                       "--no-render", "--out", str(out), "--movers", str(a.movers), "--mover-speed", str(a.mover_speed),
                       "--walkers", str(a.walkers), "--walker-speed", str(a.walker_speed),
                       "--assets-dir", str(Path(a.out) / "_assets")]     # own USD files: safe beside other runs
                cmd += ["--controller", "policy", "--policy", pol] if pol else ["--controller", "ftg"]
                cmd += ["--guard", a.guard] if a.guard else []
                out.mkdir(parents=True, exist_ok=True)
                log_p = out / "log.json"
                if log_p.exists():
                    log_p.unlink()
                # Output goes to a file, not a pipe: Isaac starts omni.telemetry.transmitter.exe, which
                # inherits the child's handles and outlives it, so reading a pipe to EOF never returns.
                with open(out / "stdout.txt", "w") as fo:
                    proc = subprocess.run(cmd, stdout=fo, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=ROOT)
                if proc.returncode != 0 or not log_p.exists():
                    row = {"controller": name, "course": course, "trial": trial, "result": "error"}
                else:
                    lg = json.loads(log_p.read_text())
                    dev = lg["isaac_vs_2d_path_deviation_m"]
                    row = {"controller": name, "course": course, "trial": trial, "result": lg["result"],
                           "hit_mover": lg.get("hit_mover", False), "hit_part": lg.get("hit_part") or "",
                           "mover_contact": (lg.get("mover_contact") or [None])[0],
                           "progress": lg["progress"], "sim_time_s": lg["sim_time_s"],
                           "mean_speed_mps": lg["mean_speed_mps"], "dev_mean_m": dev["mean"], "dev_max_m": dev["max"],
                           "ref2d_time_s": lg["2d_reference_time_s"], "start_x": lg["start_pose"][0],
                           "start_y": lg["start_pose"][1], "start_th": lg["start_pose"][2],
                           "guard_stops": (lg.get("guard") or {}).get("stops"),
                           "guard_backups": ((lg.get("guard") or {}).get("entered") or {}).get("back"),
                           "guard_arounds": ((lg.get("guard") or {}).get("entered") or {}).get("around"),
                           "guard_wait_s": ((lg.get("guard") or {}).get("seconds") or {}).get(
                               "wait", ((lg.get("guard") or {}).get("seconds") or {}).get("stop"))}
                rows.append(row)
                print(f"[{len(rows)}/{n_total} {time.time() - t0:.0f}s] {course} t{trial} {name}: {row['result']}"
                      f" progress={row.get('progress')}", flush=True)

    res = Path(a.results)
    res.mkdir(exist_ok=True)
    keys = ["controller", "course", "trial", "result", "hit_mover", "hit_part", "mover_contact", "progress", "sim_time_s", "mean_speed_mps",
            "dev_mean_m", "dev_max_m", "ref2d_time_s", "start_x", "start_y", "start_th"]
    if a.guard:
        keys += ["guard_stops", "guard_backups", "guard_arounds", "guard_wait_s"]
    with open(res / f"isaac_eval{suffix}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summ = []
    for name, _ in ctrls:
        for course in a.courses:
            rs = [r for r in rows if r["controller"] == name and r["course"] == course]
            ok = [r for r in rs if r["result"] != "error"]
            n = len(ok)
            summ.append({
                "controller": name, "course": course, "trials": n, "errors": len(rs) - n,
                "success": sum(r["result"] == "success" for r in ok), "collision": sum(r["result"] == "collision" for r in ok),
                "timeout": sum(r["result"] == "timeout" for r in ok),
                "hit_mover": sum(bool(r.get("hit_mover")) for r in ok),
                "wheel_hits": sum("wheel" in (r.get("hit_part") or "") for r in ok),
                "car_into_cart": sum(r.get("mover_contact") == "car_into_cart" for r in ok),
                "cart_into_car": sum(r.get("mover_contact") == "cart_into_car" for r in ok),
                "mean_progress": round(sum(r["progress"] for r in ok) / n, 3) if n else None,
                "mean_dev_m": round(sum(r["dev_mean_m"] for r in ok) / n, 3) if n else None,
                **({"guard_stops": sum(r["guard_stops"] or 0 for r in ok),
                    "guard_backups": sum(r["guard_backups"] or 0 for r in ok)} if a.guard else {}),
            })
    with open(res / f"isaac_summary{suffix}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    for s in summ:
        print(f"{s['controller']:32s} {s['course']:7s} success {s['success']}/{s['trials']}  collision {s['collision']}"
              f" (cart {s['hit_mover']}, wheel {s['wheel_hits']})"
              f"  timeout {s['timeout']}  errors {s['errors']}  progress {s['mean_progress']}  dev {s['mean_dev_m']} m")


if __name__ == "__main__":
    main()
