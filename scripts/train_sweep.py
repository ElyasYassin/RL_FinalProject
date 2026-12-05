"""Run the T8 training sweep with a fixed number of runs at a time.

  python scripts/train_sweep.py                  # main sweep, then no-speed variants (2 runs at a time)
  python scripts/train_sweep.py --only ppo_dynamics --dry-run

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


def jobs(ppo_steps: int, sac_steps: int):
    out = []
    # main comparison (README "Experiments" 1), with speed in the observation
    for dr in ("none", "dynamics", "sensor"):
        for s in SEEDS:
            out.append(("ppo", dr, s, ppo_steps, False))
    for s in SEEDS:
        out.append(("sac", "none", s, sac_steps, False))
    # same PPO comparison without speed (observation length 42), in case T2 says the
    # Pi can't read wheel speed
    for dr in ("dynamics", "none", "sensor"):
        for s in SEEDS:
            out.append(("ppo", dr, s, ppo_steps, True))
    return out


def name(algo, dr, seed, no_speed):
    return f"{algo}_{dr}_seed{seed}" + ("_nospeed" if no_speed else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=2,
                    help="runs at a time; each PPO run is 9 processes. 3 ran this 32 GB machine out of memory")
    ap.add_argument("--ppo-steps", type=int, default=3_000_000)
    ap.add_argument("--sac-steps", type=int, default=1_000_000)
    ap.add_argument("--only", default="", help="substring filter on run names")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    todo = [j for j in jobs(a.ppo_steps, a.sac_steps)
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
