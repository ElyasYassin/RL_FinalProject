"""Export trained runs to ONNX for the Raspberry Pi (T10), format per coord/INTERFACES.md.

  python scripts/export_policy.py runs/ppo_dynamics_seed0            # best.zip -> policies/
  python scripts/export_policy.py runs/ppo_* --which final --out policies

Each run writes policies/<algo>_<dr>_seed<k>[_nospeed].onnx and a .json file with the
observation length, commit, training steps, and the run's evaluation results if
scripts/eval_policy.py has written runs/<name>/eval.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from stable_baselines3 import PPO, SAC  # noqa: E402

from train.common import TEST_SEED0, git_commit, make_env  # noqa: E402
from train.export import export_onnx  # noqa: E402


def sample_obs(include_speed: bool, n: int = 200, obs_version: int = 1) -> np.ndarray:
    """Real observations from rollouts with random actions, for checking the export."""
    kw = {"obs_version": obs_version} if obs_version != 1 else {}
    env = make_env("sensor", "train", include_speed, **kw).unwrapped
    obs, _ = env.reset(seed=TEST_SEED0 + 999)
    out = []
    for _ in range(n):
        out.append(obs)
        obs, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            obs, _ = env.reset()
    return np.array(out, dtype=np.float32)


def export_run(run: Path, which: str, out_dir: Path) -> Path:
    cfg = json.loads((run / "config.json").read_text())
    algo = {"ppo": PPO, "sac": SAC}[cfg["algo"]]
    model = algo.load(run / f"{which}.zip", device="cpu")
    ver = int(cfg.get("obs_version", 1))
    meta = {
        "name": cfg["name"], "algo": cfg["algo"], "dr_mode": cfg["dr"], "seed": cfg["seed"],
        "include_speed": cfg["include_speed"], "checkpoint": which,
        "training_steps": int(model.num_timesteps), "train_commit": cfg.get("commit"),
        "export_commit": git_commit(),
        "obs_version": ver,
        "obs_layout": ("36 binned ranges / 3.0, " if ver == 1 else
                       "3 scans of 36 binned ranges / 3.0, newest first (copies of the first scan after a reset), ")
                      + ("speed m/s (clip 0..2), " if cfg["include_speed"] else "")
                      + "last 3 actions [steer, throttle] oldest first",
        "action": "[steer, throttle] in [-1, 1]; steer +1 = full left; " +
                  ("throttle_pct = 30 + (a+1)/2*30" if ver == 1 else
                   "throttle a < -0.6 -> 0 % (stop), else 30 + (a+0.6)/1.6*30"),
        "control_rate_hz": 10,
    }
    ev = run / "eval.json"
    if ev.exists():
        e = json.loads(ev.read_text())
        meta["eval"] = {k: {kk: vv for kk, vv in v.items() if kk != "per_episode"} for k, v in e["results"].items()}
        meta["eval_command"] = e.get("command")
    path = out_dir / f"{cfg['name']}.onnx"
    meta = export_onnx(model, path, meta, check_obs=sample_obs(cfg["include_speed"], obs_version=ver))
    print(f"{path}: {meta['size_bytes'] / 1024:.0f} KB, max |onnx - sb3| = {meta['onnx_check_max_abs_err']:.1e}")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--which", choices=["best", "final"], default="best")
    ap.add_argument("--out", default=str(ROOT / "policies"))
    a = ap.parse_args()
    for r in a.runs:
        export_run(Path(r), a.which, Path(a.out))
