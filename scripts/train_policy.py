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
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO, SAC  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize  # noqa: E402

from train.common import VAL_SEED0, git_commit, make_env, run_episodes  # noqa: E402


class ValidationCallback(BaseCallback):
    def __init__(self, out: Path, every: int, n_eval: int, include_speed: bool, course: str):
        super().__init__()
        self.out, self.every, self.n_eval = out, every, n_eval
        self.include_speed, self.course = include_speed, course
        self.next_at = every
        self.best = (-1.0, -1.0)
        self.csv = out / "val.csv"
        with open(self.csv, "w", newline="") as f:
            csv.writer(f).writerow(["steps", "success", "collision", "progress", "speed", "wall_s"])
        self.t0 = time.time()

    def _evaluate(self):
        pol = lambda o: self.model.predict(o, deterministic=True)[0]  # noqa: E731
        r = run_episodes(pol, self.n_eval, self.course, include_speed=self.include_speed, seed0=VAL_SEED0)
        row = [self.num_timesteps, r["success_rate"], r["collision_rate"], r["mean_progress"], r["mean_speed"],
               round(time.time() - self.t0)]
        with open(self.csv, "a", newline="") as f:
            csv.writer(f).writerow(row)
        for k, v in zip(["success", "collision", "progress", "speed"], row[1:5]):
            self.logger.record(f"val/{k}", v)
        print(f"[val] {self.num_timesteps:>9d} steps  success {r['success_rate']:.0%}  collision "
              f"{r['collision_rate']:.0%}  progress {r['mean_progress']:.0%}  speed {r['mean_speed']:.2f}", flush=True)
        score = (r["success_rate"], r["mean_progress"])
        if score > self.best:
            self.best = score
            self.model.save(self.out / "best.zip")

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_at:
            self.next_at += self.every
            self._evaluate()
        return True

    def _on_training_end(self):
        self._evaluate()


def build(algo: str, env, seed: int, out: Path):
    tb = str(out / "tb")
    if algo == "ppo":
        return PPO("MlpPolicy", env, seed=seed, tensorboard_log=tb, device="cpu", verbose=0,
                   n_steps=512, batch_size=1024, n_epochs=10, learning_rate=3e-4, gamma=0.99,
                   gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, max_grad_norm=0.5,
                   policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=-0.5,
                                      activation_fn=torch.nn.Tanh))
    if algo == "sac":
        return SAC("MlpPolicy", env, seed=seed, tensorboard_log=tb, device="cpu", verbose=0,
                   buffer_size=500_000, learning_starts=10_000, batch_size=256, learning_rate=3e-4,
                   gamma=0.99, tau=0.005, train_freq=1, gradient_steps=1, ent_coef="auto",
                   policy_kwargs=dict(net_arch=[256, 256]))
    raise ValueError(algo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["ppo", "sac"], default="ppo")
    ap.add_argument("--dr", choices=["none", "sensor", "dynamics", "all"], default="none")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--n-envs", type=int, default=None, help="default: 8 for PPO, 4 for SAC")
    ap.add_argument("--course", default="train")
    ap.add_argument("--no-speed", action="store_true", help="drop speed from the observation (length 42)")
    ap.add_argument("--val-every", type=int, default=None, help="default: 100k (PPO), 25k (SAC)")
    ap.add_argument("--val-episodes", type=int, default=30)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    include_speed = not a.no_speed
    name = f"{a.algo}_{a.dr}_seed{a.seed}" + ("" if include_speed else "_nospeed")
    out = Path(a.out) if a.out else ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    n_envs = a.n_envs or (8 if a.algo == "ppo" else 4)
    val_every = a.val_every or (100_000 if a.algo == "ppo" else 25_000)
    torch.set_num_threads(1)

    env = make_vec_env(make_env, n_envs=n_envs, seed=a.seed, vec_env_cls=SubprocVecEnv,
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
