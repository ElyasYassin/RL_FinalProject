"""Train a PPO or SAC policy in the 2D simulator (T7).

  python scripts/train_policy.py --algo ppo --dr none --seed 0 --steps 3000000
  python scripts/train_policy.py --algo ppo --dr dynamics --seed 1 --no-speed

Writes runs/<algo>_<dr>_seed<k>[_nospeed]/ with:
  final.zip, best.zip   SB3 models (best = highest validation success, then progress)
  val.csv               validation curve: steps, success, collision, progress, speed
  config.json           arguments, commit, wall time
  tb/                   TensorBoard logs

Validation uses 30 fixed courses (reset seeds 50_000+) with NOMINAL parameters, so
every condition is scored on the same courses. Test courses (100_000+) are only used
by scripts/eval_policy.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Only light imports at module level (see train/sb3_utils.py for why).
from train.common import git_commit, make_env  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["ppo", "sac"], default="ppo")
    ap.add_argument("--dr", choices=["none", "sensor", "dynamics", "all", "robust"], default="none")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--n-envs", type=int, default=None, help="default: 8 for PPO, 4 for SAC")
    ap.add_argument("--course", default="train")
    ap.add_argument("--no-speed", action="store_true", help="drop speed from the observation (length 42)")
    ap.add_argument("--val-every", type=int, default=None, help="default: 100k (PPO), 25k (SAC)")
    ap.add_argument("--val-episodes", type=int, default=30)
    ap.add_argument("--vec", choices=["dummy", "subproc"], default="dummy",
                    help="dummy: envs stepped in one process (~0.5 GB per run; run several runs side by side). "
                         "subproc: one process per env (faster per run, but each worker loads torch, ~210 MB each)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import torch
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

    from train.sb3_utils import ValidationCallback, build

    include_speed = not a.no_speed
    name = f"{a.algo}_{a.dr}_seed{a.seed}" + ("" if include_speed else "_nospeed")
    out = Path(a.out) if a.out else ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    n_envs = a.n_envs or (8 if a.algo == "ppo" else 4)
    val_every = a.val_every or (100_000 if a.algo == "ppo" else 25_000)
    torch.set_num_threads(1)

    env = make_vec_env(make_env, n_envs=n_envs, seed=a.seed, vec_env_cls=SubprocVecEnv if a.vec == "subproc" else DummyVecEnv,
                       env_kwargs=dict(dr_mode=a.dr, course=a.course, include_speed=include_speed))
    # Rewards are normalized for learning only. Observations are not normalized: the
    # exported policy must take the raw observation from coord/INTERFACES.md.
    env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=0.99)

    cfg = vars(a) | {"name": name, "include_speed": include_speed, "n_envs": n_envs, "val_every": val_every,
                     "commit": git_commit(), "obs_len": int(env.observation_space.shape[0])}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"training {name}: {cfg}", flush=True)

    model = build(a.algo, env, a.seed, out)
    t0 = time.time()
    cb = ValidationCallback(out, val_every, a.val_episodes, include_speed, a.course)
    model.learn(total_timesteps=a.steps, callback=cb, tb_log_name="run", progress_bar=False)
    model.save(out / "final.zip")
    cfg |= {"wall_s": round(time.time() - t0), "best_val_success": cb.best[0], "best_val_progress": cb.best[1]}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    env.close()
    print(f"done {name} in {cfg['wall_s']} s, best val success {cb.best[0]:.0%}", flush=True)


if __name__ == "__main__":
    main()
