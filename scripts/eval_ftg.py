"""Evaluate the Follow-the-Gap baseline in the 2D simulator.

  python scripts/eval_ftg.py --episodes 50 --course train --dr none
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gymnasium as gym  # noqa: E402

import legocar  # noqa: E402,F401
from legocar.ftg import FTGConfig, follow_the_gap  # noqa: E402
from legocar.obs import beam_centers  # noqa: E402


def run(episodes: int, course: str, dr: str, cfg: FTGConfig, seed0: int = 1000):
    env = gym.make("LegoCar-v0", course=course, dr_mode=dr).unwrapped
    ang = beam_centers(env.n_beams)
    res = {"success": 0, "collision": 0, "timeout": 0}
    prog = []
    for ep in range(episodes):
        env.reset(seed=seed0 + ep)
        done = False
        while not done:
            act, _ = follow_the_gap(ang, env._last_scan, cfg)
            _, _, term, trunc, info = env.step(act)
            done = term or trunc
        res["success" if info["success"] else "collision" if info["collision"] else "timeout"] += 1
        prog.append(info["progress"])
    return res, float(np.mean(prog))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--course", default="train")
    ap.add_argument("--dr", default="none")
    a = ap.parse_args()
    res, prog = run(a.episodes, a.course, a.dr, FTGConfig())
    print(f"FTG on {a.course}/{a.dr}: {res}, mean progress {prog:.1%}")
