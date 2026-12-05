"""Held-out simulation evaluation (T9): trained policies and Follow-the-Gap on the same
test courses (reset seeds 100_000+), with nominal and shifted car parameters.

  python scripts/eval_policy.py runs/ppo_* runs/sac_* --ftg --episodes 50
  python scripts/eval_policy.py runs/ppo_none_seed0 --cells train:nominal narrow:nominal

Cells are <course>:<shift>. real_a / real_b are the fixed real-car courses (only the start
pose varies between episodes). Shifts and faults are defined in train/common.py (SHIFTS, FAULTS). Writes
runs/<name>/eval.json per run, runs/ftg/eval.json for the baseline, and one row per
(policy, cell) to results/sim_eval.csv (overwritten each call; per-run JSON is kept).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from train.common import FAULTS, SHIFTS, TEST_SEED0, condition, git_commit, run_episodes  # noqa: E402

DEFAULT_CELLS = ["train:nominal", "empty:nominal", "narrow:nominal"] + \
    [f"train:{s}" for s in SHIFTS if s != "nominal"] + \
    ["real_a:nominal", "real_b:nominal", "real_a:combined", "real_b:combined"] +     [f"train:{f}" for f in FAULTS] + ["real_a:faults_all", "real_b:faults_all"]


def _policy(run: str):
    """Return (policy_fn, include_speed, name)."""
    if run == "ftg":
        from legocar.ftg import FTGConfig, follow_the_gap
        from legocar.obs import beam_centers
        ang, cfg = beam_centers(36), FTGConfig()
        return (lambda o: follow_the_gap(ang, o[:36] * 3.0, cfg)[0]), True, "ftg"
    import torch
    from stable_baselines3 import PPO, SAC
    torch.set_num_threads(1)
    cfg = json.loads((Path(run) / "config.json").read_text())
    model = {"ppo": PPO, "sac": SAC}[cfg["algo"]].load(Path(run) / "best.zip", device="cpu")
    return (lambda o: model.predict(o, deterministic=True)[0]), cfg["include_speed"], cfg["name"]


def _cell(run: str, cell: str, episodes: int):
    fn, include_speed, name = _policy(run)
    course, shift = cell.split(":")
    params, faults = condition(shift)
    return run, name, cell, run_episodes(fn, episodes, course, params, include_speed, TEST_SEED0, faults)


def main_eval(runs: list[str], cells: list[str], episodes: int, workers: int) -> list[dict]:
    t0 = time.time()
    jobs = [(r, c) for r in runs for c in cells]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        done = list(ex.map(_cell, [j[0] for j in jobs], [j[1] for j in jobs], [episodes] * len(jobs)))
    recs = []
    for run in runs:
        rows = [d for d in done if d[0] == run]
        rec = {"name": rows[0][1], "episodes": episodes, "test_seed0": TEST_SEED0, "commit": git_commit(),
               "command": "python " + " ".join(sys.argv), "wall_s": round(time.time() - t0),
               "results": {d[2]: d[3] for d in rows}}
        out_dir = ROOT / "runs" / "ftg" if run == "ftg" else Path(run)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "eval.json").write_text(json.dumps(rec, indent=1))
        recs.append(rec)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--ftg", action="store_true", help="also evaluate the Follow-the-Gap baseline")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--cells", nargs="+", default=DEFAULT_CELLS)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--csv", default=str(ROOT / "results" / "sim_eval.csv"))
    a = ap.parse_args()
    runs = (["ftg"] if a.ftg else []) + [str(Path(r)) for r in a.runs if (Path(r) / "best.zip").exists()]

    recs = main_eval(runs, a.cells, a.episodes, a.workers)

    Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "course", "shift", "episodes", "success", "collision", "timeout", "progress", "speed"])
        for rec in recs:
            for cell, r in rec["results"].items():
                w.writerow([rec["name"], *cell.split(":"), r["episodes"], f"{r['success_rate']:.3f}",
                            f"{r['collision_rate']:.3f}", f"{r['timeout_rate']:.3f}",
                            f"{r['mean_progress']:.3f}", f"{r['mean_speed']:.3f}"])
    width = max(len(r["name"]) for r in recs)
    print("success rate per cell (" + f"{a.episodes} test courses each)")
    print(" " * width + "  " + "  ".join(f"{c:>18s}" for c in a.cells))
    for rec in recs:
        print(f"{rec['name']:<{width}s}  " + "  ".join(f"{rec['results'][c]['success_rate']:>18.0%}" for c in a.cells))


if __name__ == "__main__":
    main()
