"""Run the T8 training sweep with a fixed number of runs at a time.

  python scripts/train_sweep.py --tier A         # car candidates, seed 0 (6 runs)
  python scripts/train_sweep.py --tier B         # hypothesis seeds 1-2, SAC, with-speed rest (19 runs)
  python scripts/train_sweep.py --tier R         # robust (fault injection) seeds 0-1 + 3 with-speed
  python scripts/train_sweep.py --tier all --only ppo_dynamics --dry-run

Runs whose runs/<name>/final.zip already exists are skipped, so the sweep can be
restarted after an interruption. Each run's output goes to runs/logs/<name>.log.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)


def jobs(ppo_steps: int, sac_steps: int, tier: str):
    """(algo, dr, seed, steps, no_speed) per run. No speed (observation length 42) is the
    car's primary layout; with-speed runs are kept in case the hub can send speed (T2)."""
    A = [("ppo", dr, 0, ppo_steps, True) for dr in ("dynamics", "all", "none", "sensor")] +         [("ppo", dr, 0, ppo_steps, False) for dr in ("dynamics", "all")]
    B = [("ppo", dr, s, ppo_steps, True) for s in (1, 2) for dr in ("all", "none", "sensor", "dynamics")] +         [("sac", "none", s, sac_steps, True) for s in SEEDS] +         [("ppo", dr, s, ppo_steps, False) for dr in ("none", "sensor") for s in SEEDS] +         [("ppo", "dynamics", s, ppo_steps, False) for s in (1, 2)]
    # R: fault-injection training (legocar/faults.py), added Sat 14:45. Replaces four with-speed
    # B runs (ppo_none_seed2, ppo_sensor_seed2, ppo_dynamics_seed1/2), which were dropped.
    R = [("ppo", "robust", s, ppo_steps, True) for s in (0, 1)] +         [("ppo", "sensor", 0, ppo_steps, False), ("ppo", "none", 1, ppo_steps, False),
         ("ppo", "sensor", 1, ppo_steps, False)]
    return {"A": A, "B": B, "R": R, "all": A + B + R}[tier]


def name(algo, dr, seed, no_speed):
    return f"{algo}_{dr}_seed{seed}" + ("_nospeed" if no_speed else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=["A", "B", "R", "all"], default="A",
                    help="A: car candidates, seed 0 (day). B: hypothesis seeds 1-2, SAC, with-speed rest (night)")
    ap.add_argument("--parallel", type=int, default=6,
                    help="runs at a time; each run is one process (~0.3 GB, one core)")
    ap.add_argument("--ppo-steps", type=int, default=3_000_000)
    ap.add_argument("--sac-steps", type=int, default=1_000_000)
    ap.add_argument("--only", default="", help="substring filter on run names")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    todo = [j for j in jobs(a.ppo_steps, a.sac_steps, a.tier)
            if a.only in name(j[0], j[1], j[2], j[4]) and not (ROOT / "runs" / name(j[0], j[1], j[2], j[4]) / "final.zip").exists()]
    print(f"{len(todo)} runs to do:", *[name(j[0], j[1], j[2], j[4]) for j in todo], sep="\n  ", flush=True)
    if a.dry_run:
        return
    (ROOT / "runs" / "logs").mkdir(parents=True, exist_ok=True)
    running: list[tuple[str, subprocess.Popen, float]] = []
    while todo or running:
        while todo and len(running) < a.parallel:
            algo, dr, seed, steps, ns = todo.pop(0)
            n = name(algo, dr, seed, ns)
            cmd = [sys.executable, str(ROOT / "scripts" / "train_policy.py"), "--algo", algo, "--dr", dr,
                   "--seed", str(seed), "--steps", str(steps)] + (["--no-speed"] if ns else [])
            log = open(ROOT / "runs" / "logs" / f"{n}.log", "w")
            running.append((n, subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), time.time()))
            print(f"{time.strftime('%H:%M:%S')} start {n}", flush=True)
        time.sleep(10)
        for item in list(running):
            n, p, t0 = item
            if p.poll() is not None:
                running.remove(item)
                status = "done" if p.returncode == 0 else f"FAILED (exit {p.returncode})"
                print(f"{time.strftime('%H:%M:%S')} {status} {n} after {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
