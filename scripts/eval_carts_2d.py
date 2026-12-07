"""T19: exported ONNX policies on held-out 2D courses, with and without moving carts.

  python scripts/eval_carts_2d.py policies/*.onnx runs_export/*.onnx --episodes 50

Same test courses for every policy (reset seeds 100_000+, NOMINAL car (or --nominal real: legocar/calib.py),
no randomization). Each
cell is <course>:<carts>:<margin>[:<walkers>]: carts = "lo-hi" carts per episode crossing the
corridor (legocar/movers.py, peak speed 0.08-0.25 m/s), margin = extra clearance per side (m) that
counts as touching, walkers = "lo-hi" carts walking along the corridor (T21; speed 0.10-0.25 m/s). Margin 0 is
the real car (0.35 x 0.19 m); 0.03 is about what Isaac's wheel colliders add (isaac/footprint.py).
Works on the ONNX files, so the tier-A policies (no SB3 checkpoints here) and the T19 ones are
scored the same way. Writes one row per (policy, cell) to --csv.
"""

from __future__ import annotations

import argparse
import csv
import glob
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train.common import TEST_SEED0, run_episodes  # noqa: E402

DEFAULT_CELLS = ["train:0-0:0", "train:1-2:0", "train:0-0:0.03", "train:1-2:0.03",
                 "real_a:1-1:0", "real_b:1-1:0", "real_a:1-1:0.03", "real_b:1-1:0.03"]


def _cell(path: str, cell: str, episodes: int, nominal: str = "nominal") -> dict:
    from legocar.calib import NOMINALS
    from legocar.deploy import OnnxPolicy
    pol = OnnxPolicy(path)
    course, carts, margin, *walk = cell.split(":")
    lo, hi = (int(v) for v in carts.split("-"))
    kw = {"collision_margin": float(margin)}
    if hi > 0:
        kw |= {"movers": (lo, hi)}
    if walk:
        wlo, whi = (int(v) for v in walk[0].split("-"))
        if whi > 0:
            kw |= {"walkers": (wlo, whi)}
    if pol.n_beams != 36:                      # T22: 72-slice policies (raw rays as in training)
        kw |= {"n_beams": pol.n_beams, "n_raw_beams": 360}
    r = run_episodes(lambda o: pol(o), episodes, course, params=NOMINALS[nominal], include_speed=pol.include_speed,
                     seed0=TEST_SEED0, env_kwargs=kw)
    return {"policy": Path(path).stem, "cell": cell, "car": nominal, "episodes": episodes, "success": round(r["success_rate"], 3),
            "collision": round(r["collision_rate"], 3), "timeout": round(r["timeout_rate"], 3),
            "progress": round(r["mean_progress"], 3), "speed": round(r["mean_speed"], 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx", nargs="+", help="ONNX files or globs")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--cells", nargs="+", default=DEFAULT_CELLS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--nominal", choices=["nominal", "real"], default="nominal",
                    help="T22: the car: params.NOMINAL, or calib.REAL_20261206 (measured on the car)")
    ap.add_argument("--csv", default=str(ROOT / "results" / "carts_2d_eval.csv"))
    a = ap.parse_args()
    files = sorted({f for g in a.onnx for f in glob.glob(g)})
    jobs = [(f, c) for f in files for c in a.cells]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_cell, [j[0] for j in jobs], [j[1] for j in jobs], [a.episodes] * len(jobs),
                           [a.nominal] * len(jobs)))
    Path(a.csv).parent.mkdir(exist_ok=True)
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"success rate, {a.episodes} held-out episodes per cell (course:carts:margin)")
    wd = [max(16, len(c) + 2) for c in a.cells]
    print(f"{'policy':44s}" + "".join(f"{c:>{w}s}" for c, w in zip(a.cells, wd)))
    for f in files:
        name = Path(f).stem
        print(f"{name:44s}" + "".join(f"{next(r['success'] for r in rows if r['policy'] == name and r['cell'] == c):>{w}.0%}"
                                      for c, w in zip(a.cells, wd)))
    print("rows:", a.csv)


if __name__ == "__main__":
    main()
