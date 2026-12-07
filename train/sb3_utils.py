"""SB3-dependent training pieces. Imported only by the main training process: on Windows
every SubprocVecEnv worker re-imports the launching script, so keeping torch and SB3 out of
scripts/train_policy.py's top level saves ~300 MB per worker."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback

from train.common import VAL_SEED0, run_episodes


class ValidationCallback(BaseCallback):
    def __init__(self, out: Path, every: int, n_eval: int, include_speed: bool, course: str,
                 env_kwargs: dict | None = None, eval_at_start: bool = False):
        super().__init__()
        self.eval_at_start = eval_at_start      # T21: score the --init model before training on (row at steps 0)
        self.out, self.every, self.n_eval = out, every, n_eval
        self.include_speed, self.course = include_speed, course
        self.env_kwargs = env_kwargs or {}       # validation uses the training env's carts and margin
        self.next_at = every
        self.best = (-1.0, -1.0)
        self.csv = out / "val.csv"
        with open(self.csv, "w", newline="") as f:
            csv.writer(f).writerow(["steps", "success", "collision", "progress", "speed", "wall_s"])
        self.t0 = time.time()

    def _evaluate(self):
        pol = lambda o: self.model.predict(o, deterministic=True)[0]  # noqa: E731
        r = run_episodes(pol, self.n_eval, self.course, include_speed=self.include_speed, seed0=VAL_SEED0,
                         env_kwargs=self.env_kwargs)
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

    def _on_training_start(self):
        if self.eval_at_start:
            self._evaluate()

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_at:
            self.next_at += self.every
            self._evaluate()
        return True

    def _on_training_end(self):
        self._evaluate()


def build(algo: str, env, seed: int, out: Path, lr: float | None = None):
    tb = str(out / "tb")
    if algo == "ppo":
        return PPO("MlpPolicy", env, seed=seed, tensorboard_log=tb, device="cpu", verbose=0,
                   n_steps=512, batch_size=1024, n_epochs=10, learning_rate=lr or 3e-4, gamma=0.99,
                   gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, max_grad_norm=0.5,
                   policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=-0.5,
                                      activation_fn=torch.nn.Tanh))
    if algo == "sac":
        return SAC("MlpPolicy", env, seed=seed, tensorboard_log=tb, device="cpu", verbose=0,
                   buffer_size=500_000, learning_starts=10_000, batch_size=256, learning_rate=3e-4,
                   gamma=0.99, tau=0.005, train_freq=1, gradient_steps=1, ent_coef="auto",
                   policy_kwargs=dict(net_arch=[256, 256]))
    raise ValueError(algo)
