"""The overnight pipeline, one command, run from your own terminal:

  .venv\\Scripts\\python scripts\\overnight.py                    # everything
  .venv\\Scripts\\python scripts\\overnight.py --from eval        # resume at a stage
  .venv\\Scripts\\python scripts\\overnight.py --train-until 04:00

Stages (each is safe to re-run; the log is runs/logs/overnight.log):
  train   scripts/train_sweep.py --tier N (skips runs that already have final.zip). With
          --train-until, no new run starts after that time; runs in progress finish.
  eval    scripts/eval_policy.py on every finished run + Follow-the-Gap, all cells
          (nominal, shifts, faults, real courses), 50 test courses each
  plots   scripts/eval_plots.py, with and without speed
  export  ranks the no-speed runs (the car's layout) by CAR_CELLS, exports the top
          --top to policies/ and checks each through the Pi code path (eval_onnx_sim.py)
  summary results/car_candidates.md: ranking, per-cell numbers, ONNX check results

Nothing is committed or pushed; that is left for the morning.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
LOG = ROOT / "runs" / "logs" / "overnight.log"
STAGES = ["train", "eval", "plots", "export", "summary"]

# What matters for the car: the real-course layouts under nominal, shifted and faulty
# conditions, plus the random test courses. Equal weights.
CAR_CELLS = ["real_a:nominal", "real_b:nominal", "real_a:combined", "real_b:combined",
             "real_a:faults_all", "real_b:faults_all", "train:nominal", "train:combined", "train:faults_all"]


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd: list[str], out_name: str | None = None) -> int:
    log("$ " + " ".join(Path(c).name if c == PY else c for c in cmd))
    if out_name:
        with open(ROOT / "runs" / "logs" / out_name, "w") as f:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    else:
        rc = subprocess.call(cmd, cwd=ROOT)
    log(f"exit {rc}")
    return rc


def finished_runs() -> list[Path]:
    return sorted(d for d in (ROOT / "runs").iterdir()
                  if d.name.startswith(("ppo_", "sac_")) and (d / "final.zip").exists())


def stage_train(a):
    """Hands train_sweep.py one run at a time, so no new run starts after --train-until."""
    deadline = None
    if a.train_until:
        hh, mm = map(int, a.train_until.split(":"))
        now = dt.datetime.now()
        deadline = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if deadline <= now:
            deadline += dt.timedelta(days=1)
        log(f"no new training run after {deadline:%a %H:%M}")
    names = subprocess.check_output([PY, "scripts/train_sweep.py", "--tier", "N", "--dry-run"], cwd=ROOT,
                                    text=True).splitlines()[1:]
    todo = [n.strip() for n in names if n.strip()]
    procs: list[tuple[str, subprocess.Popen]] = []
    while todo or procs:
        while todo and len(procs) < a.parallel and (deadline is None or dt.datetime.now() < deadline):
            n = todo.pop(0)
            procs.append((n, subprocess.Popen([PY, "scripts/train_sweep.py", "--tier", "N", "--only", n,
                                               "--parallel", "1"], cwd=ROOT,
                                              stdout=open(ROOT / "runs" / "logs" / f"sweep_N_{n}.log", "w"),
                                              stderr=subprocess.STDOUT)))
            log(f"start {n}")
        if deadline is not None and dt.datetime.now() >= deadline and todo:
            log(f"deadline {a.train_until}: not starting {len(todo)} runs: {' '.join(todo)}")
            todo = []
        time.sleep(30)
        for item in list(procs):
            if item[1].poll() is not None:
                procs.remove(item)
                log(f"{'done' if item[1].returncode == 0 else 'FAILED'} {item[0]}")
    return 0


def stage_eval(a):
    runs = [str(d.relative_to(ROOT)) for d in finished_runs()]
    log(f"evaluating {len(runs)} runs + FTG")
    return run([PY, "scripts/eval_policy.py", *runs, "--ftg", "--episodes", str(a.episodes),
                "--workers", str(a.workers)], "eval_all.log")


def stage_plots(a):
    rc = run([PY, "scripts/eval_plots.py"])
    return rc or run([PY, "scripts/eval_plots.py", "--suffix", "_nospeed"])


def ranking() -> list[dict]:
    rows = []
    for d in finished_runs():
        ev, cfg = d / "eval.json", d / "config.json"
        if not ev.exists() or json.loads(cfg.read_text())["include_speed"]:
            continue
        res = json.loads(ev.read_text())["results"]
        if not all(c in res for c in CAR_CELLS):
            continue
        rows.append({"run": d.name, "score": sum(res[c]["success_rate"] for c in CAR_CELLS) / len(CAR_CELLS),
                     "cells": {c: res[c]["success_rate"] for c in CAR_CELLS}})
    return sorted(rows, key=lambda r: -r["score"])


def stage_export(a):
    checks = {}
    for r in ranking()[:a.top]:
        if run([PY, "scripts/export_policy.py", f"runs/{r['run']}"]) != 0:
            checks[r["run"]] = "export FAILED"
            continue
        out = []
        for course in ("real_a", "real_b"):
            p = subprocess.run([PY, "scripts/eval_onnx_sim.py", f"policies/{r['run']}.onnx", "--course", course,
                                "--episodes", "20"], cwd=ROOT, capture_output=True, text=True)
            line = (p.stdout.strip().splitlines() or ["(no output)"])[-1]
            out.append(("" if p.returncode == 0 else "FAIL: ") + line)
            log(line)
        checks[r["run"]] = out
    (ROOT / "runs" / "logs" / "onnx_checks.json").write_text(json.dumps(checks, indent=1))
    return 0


def stage_summary(a):
    rows = ranking()
    chk = ROOT / "runs" / "logs" / "onnx_checks.json"
    checks = json.loads(chk.read_text()) if chk.exists() else {}
    ftg = ROOT / "runs" / "ftg" / "eval.json"
    ftg_res = json.loads(ftg.read_text())["results"] if ftg.exists() else {}
    short = {c: c.replace("real_", "").replace(":nominal", "").replace(":combined", "+shift")
             .replace(":faults_all", "+faults").replace("train", "test") for c in CAR_CELLS}
    lines = [f"# Car candidates ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"No-speed runs (observation length 42) ranked by mean success over {len(CAR_CELLS)} cells, "
             f"{a.episodes} test episodes each (seeds 100000+). Generated by `scripts/overnight.py`.", "",
             "| rank | run | score | " + " | ".join(short[c] for c in CAR_CELLS) + " |",
             "|---|---|---|" + "---|" * len(CAR_CELLS)]
    if ftg_res and all(c in ftg_res for c in CAR_CELLS):
        s = sum(ftg_res[c]["success_rate"] for c in CAR_CELLS) / len(CAR_CELLS)
        lines.append("| - | Follow-the-Gap | " + f"{s:.0%} | " +
                     " | ".join(f"{ftg_res[c]['success_rate']:.0%}" for c in CAR_CELLS) + " |")
    for i, r in enumerate(rows, 1):
        lines.append(f"| {i} | `{r['run']}` | {r['score']:.0%} | " +
                     " | ".join(f"{r['cells'][c]:.0%}" for c in CAR_CELLS) + " |")
    lines += ["", "## Exported and checked through the Pi code path (`legocar/deploy.py`)", ""]
    for run_name, out in checks.items():
        lines.append(f"- `{run_name}`: " + (out if isinstance(out, str) else "; ".join(out)))
    out = ROOT / "results" / "car_candidates.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"wrote {out.relative_to(ROOT)}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", choices=STAGES, default="train")
    ap.add_argument("--only", choices=STAGES, help="run just this stage")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--train-until", default="", help="HH:MM: start no new training run after this time")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--top", type=int, default=6, help="number of no-speed runs to export")
    a = ap.parse_args()
    stages = [a.only] if a.only else STAGES[STAGES.index(a.start):]
    log(f"overnight: stages {stages}")
    for s in stages:
        t0 = time.time()
        log(f"== {s}")
        rc = globals()[f"stage_{s}"](a)
        log(f"== {s} finished in {(time.time() - t0) / 60:.0f} min (exit {rc})")
        if rc and s in ("eval",):
            log("stopping: later stages need the evaluation")
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
