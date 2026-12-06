"""Figures for the report from training runs and the held-out evaluation.

  python scripts/eval_plots.py                     # runs with speed in the observation
  python scripts/eval_plots.py --suffix _nospeed   # the no-speed variants (the car's layout)

Per algorithm (PPO, SAC) writes report/figures/
  learning_curves_<algo><suffix>.png   validation success during training
  transfer_<algo><suffix>.png          held-out success: nominal, parameter shifts, real courses
  faults_<algo><suffix>.png            held-out success under injected faults (legocar/faults.py)
plus results/summary_<algo><suffix>.csv (mean and range over seeds per condition and cell),
which is also the table view of the figures.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# One hue per randomization condition, the same in every figure (validated default palette,
# light mode, in this order). The baseline is a neutral reference, not a series hue.
CONDITIONS = [("none", "no randomization", "#257de0"),
              ("sensor", "sensor randomization", "#f47230"),
              ("dynamics", "dynamics randomization", "#00b894"),
              ("all", "sensor + dynamics randomization", "#f2a600"),
              ("robust", "sensor + dynamics + fault injection", "#ee7fac")]
FTG = ("ftg", "Follow-the-Gap (baseline)", "#666666")
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
ALGO_NAMES = {"ppo": "PPO", "sac": "SAC"}

SHIFT_CELLS = {
    "train:nominal": "Nominal car", "empty:nominal": "No boxes", "narrow:nominal": "Narrow corridors",
    "train:latency_100ms": "Latency 100 ms", "train:latency_150ms": "Latency 150 ms",
    "train:weak_motor": "Weak, slow motor", "train:slow_steer": "Steering 2x slower",
    "train:lidar_noisy": "Noisy lidar", "train:combined": "Combined shift",
    "real_a:nominal": "Real course A", "real_b:nominal": "Real course B",
    "real_a:combined": "Real course A, combined shift", "real_b:combined": "Real course B, combined shift",
}
FAULT_CELLS = {
    "train:nominal": "No fault (reference)",
    "train:misaligned": "Misaligned steering", "train:understeer": "Understeer",
    "train:stuck_wheel": "Stuck / dragging wheel", "train:glare": "Lidar glare (blind sector)",
    "train:glare_phantom": "Lidar glare (false returns)", "train:missed_scans": "Missed scans, lost commands",
    "train:faults_all": "All faults + combined shift",
    "real_a:faults_all": "Real course A, all faults", "real_b:faults_all": "Real course B, all faults",
}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def runs_by_condition(suffix: str, algo: str):
    groups = defaultdict(list)
    for d in sorted((ROOT / "runs").iterdir()):
        m = re.fullmatch(rf"{algo}_(none|sensor|dynamics|all|robust)_seed(\d+)" + re.escape(suffix), d.name)
        if m and (d / "val.csv").exists():
            groups[m[1]].append(d)
    return groups


def learning_curves(groups, algo, tag, ftg):
    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=200)
    style(ax)
    for key, label, color in CONDITIONS:
        if key not in groups:
            continue
        curves = []
        for d in groups[key]:
            a = np.genfromtxt(d / "val.csv", delimiter=",", names=True)
            keep = np.r_[True, np.diff(a["steps"]) > 10_000]   # drop the extra end-of-run row
            curves.append((a["steps"][keep], a["success"][keep]))
        n = min(len(c[0]) for c in curves)
        x = curves[0][0][:n] / 1e6
        y = np.array([c[1][:n] for c in curves])
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.15, lw=0)
        ax.plot(x, y.mean(0), color=color, lw=2,
                label=f"{ALGO_NAMES[algo]}, {label} (n={len(curves)} seed{'s' if len(curves) > 1 else ''})")
    if ftg is not None:
        ax.axhline(ftg, color=FTG[2], lw=1.5, ls="--", label=f"{FTG[1]}, test courses")
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Environment steps (millions)", color=TEXT2, fontsize=9)
    ax.set_ylabel("Validation success rate", color=TEXT2, fontsize=9)
    ax.set_title("Success on 30 validation courses, nominal car (mean; band = range over seeds)",
                 color=TEXT, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="lower right")
    fig.tight_layout()
    out = ROOT / "report" / "figures" / f"learning_curves{tag}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def _bars(table, series, cells, labels, title, out):
    fig, ax = plt.subplots(figsize=(7.0, 0.55 * len(cells) + 1.6), dpi=200)
    style(ax)
    ax.grid(axis="y", visible=False)
    h = 0.8 / len(series)
    for i, (key, label, color) in enumerate(series):
        ys = np.arange(len(cells)) - 0.4 + h * (i + 0.5)
        vals = [table[key].get(c, []) for c in cells]
        m = np.array([np.mean(v) if v else np.nan for v in vals])
        lo = np.array([np.min(v) if v else np.nan for v in vals])
        hi = np.array([np.max(v) if v else np.nan for v in vals])
        ax.barh(ys, m, height=h * 0.85, color=color, label=label, edgecolor="white", linewidth=0.5)
        multi = np.array([len(v) > 1 for v in vals])
        if multi.any():
            ax.errorbar(m[multi], ys[multi], xerr=[m[multi] - lo[multi], hi[multi] - m[multi]],
                        fmt="none", ecolor=TEXT2, elinewidth=0.8, capsize=1.5)
    ax.set_yticks(np.arange(len(cells)), [labels[c] for c in cells], color=TEXT, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.suptitle(title, color=TEXT, fontsize=10, x=0.02, ha="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper center", bbox_to_anchor=(0.5, -0.06),
              ncol=2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def transfer(groups, algo, tag, ftg_eval):
    table = {}  # key -> cell -> list of success rates (one per seed)
    for key, _, _ in CONDITIONS:
        for d in groups.get(key, []):
            if (d / "eval.json").exists():
                for cell, r in json.loads((d / "eval.json").read_text())["results"].items():
                    table.setdefault(key, defaultdict(list))[cell].append(r["success_rate"])
    if ftg_eval:
        table["ftg"] = {c: [r["success_rate"]] for c, r in ftg_eval["results"].items()}
    if not any(k != "ftg" for k in table):
        return []
    series = [(k, f"{ALGO_NAMES[algo]}, {lab}", col) for k, lab, col in CONDITIONS if k in table] + \
        ([FTG] if "ftg" in table else [])
    n_ep = ftg_eval["episodes"] if ftg_eval else ""
    outs = []
    for name, labels, what in (("transfer", SHIFT_CELLS, "held-out test courses"),
                               ("faults", FAULT_CELLS, "held-out test courses with injected faults")):
        cells = [c for c in labels if any(c in t for t in table.values())]
        if len(cells) > 1:
            outs.append(_bars(table, series, cells, labels,
                              f"Success on {n_ep} {what}\n(mean over seeds; whiskers = range)",
                              ROOT / "report" / "figures" / f"{name}{tag}.png"))

    summ = ROOT / "results" / f"summary{tag}.csv"
    summ.parent.mkdir(parents=True, exist_ok=True)
    all_cells = list(dict.fromkeys(list(SHIFT_CELLS) + list(FAULT_CELLS)))
    with open(summ, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "cell", "n_seeds", "success_mean", "success_min", "success_max"])
        for key, _, _ in series:
            for c in all_cells:
                v = table[key].get(c, [])
                if v:
                    w.writerow([f"{algo}_{key}" if key != "ftg" else key, c, len(v),
                                f"{np.mean(v):.3f}", f"{np.min(v):.3f}", f"{np.max(v):.3f}"])
    return outs + [summ]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="", help='"" for the with-speed runs, "_nospeed" for the no-speed variants')
    ap.add_argument("--algo", nargs="+", default=["ppo", "sac"], choices=list(ALGO_NAMES))
    a = ap.parse_args()
    fe = ROOT / "runs" / "ftg" / "eval.json"
    ftg_eval = json.loads(fe.read_text()) if fe.exists() else None
    ftg_nom = ftg_eval["results"]["train:nominal"]["success_rate"] if ftg_eval else None
    for algo in a.algo:
        groups = runs_by_condition(a.suffix, algo)
        if not groups:
            continue
        tag = f"_{algo}{a.suffix}"
        print(learning_curves(groups, algo, tag, ftg_nom))
        print(*transfer(groups, algo, tag, ftg_eval), sep="\n")
