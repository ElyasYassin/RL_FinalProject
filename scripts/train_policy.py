"""Train a PPO or SAC policy in the 2D simulator (T7).

  python scripts/train_policy.py --algo ppo --dr none --seed 0 --steps 3000000
  python scripts/train_policy.py --algo ppo --dr dynamics --seed 1 --no-speed
  python scripts/train_policy.py --dr all --no-speed --movers 0 2 --collision-margin 0.03   # T19
  python scripts/train_policy.py --dr all --no-speed --movers 0 2 --walkers 0 2 --collision-margin 0.03       --init runs/ppo_all_seed0_nospeed_carts_margin3cm/best.zip                              # T21: keep training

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
    ap.add_argument("--course", default="train", help="preset, or several joined by + (one drawn per episode, T21)")
    ap.add_argument("--no-speed", action="store_true", help="drop speed from the observation (length 42)")
    ap.add_argument("--val-every", type=int, default=None, help="default: 100k (PPO), 25k (SAC)")
    ap.add_argument("--val-episodes", type=int, default=30)
    ap.add_argument("--vec", choices=["dummy", "subproc"], default="dummy",
                    help="dummy: envs stepped in one process (~0.5 GB per run; run several runs side by side). "
                         "subproc: one process per env (faster per run, but each worker loads torch, ~210 MB each)")
    ap.add_argument("--movers", type=int, nargs=2, default=[0, 0], metavar=("LO", "HI"),
                    help="T19: lo..hi carts per episode crossing the corridor (legocar/movers.py); default none")
    ap.add_argument("--mover-speed", type=float, nargs=2, default=[0.08, 0.25], metavar=("LO", "HI"),
                    help="carts' peak speed range, m/s")
    ap.add_argument("--collision-margin", type=float, default=0.0,
                    help="T19: extra clearance per side (m) that already counts as a collision")
    ap.add_argument("--walkers", type=int, nargs=2, default=[0, 0], metavar=("LO", "HI"),
                    help="T21: lo..hi carts per episode walking along the corridor (legocar/movers.py); default none")
    ap.add_argument("--walker-speed", type=float, nargs=2, default=[0.10, 0.25], metavar=("LO", "HI"),
                    help="walkers' speed range, m/s")
    ap.add_argument("--init", default=None,
                    help="T21: keep training this SB3 model (.zip) instead of starting from scratch (same algo and "
                         "observation length). Reward normalization starts afresh; the step count starts at 0")
    ap.add_argument("--n-beams", type=int, default=36, help="T22: lidar sectors in the observation (36 = 10 deg each)")
    ap.add_argument("--raw-beams", type=int, default=None, help="T22: simulated raw rays (default 180, 360 if n-beams > 36)")
    ap.add_argument("--nominal", choices=["nominal", "real"], default="nominal",
                    help="T22: centre of the randomization: params.NOMINAL, or calib.REAL_20261206 (measured on the car)")
    ap.add_argument("--lr", type=float, default=None,
                    help="T25: learning rate (default 3e-4, or the --init model's); lower for fine-tuning on a changed sim")
    ap.add_argument("--guard-penalty", type=float, default=0.0,
                    help="T26: reward penalty (per step, up to this much) when the car's guard would slow or stop the "
                         "commanded steering (legocar/env.py guard_penalty); default off")
    ap.add_argument("--norm-warmup", type=int, default=0,
                    help="T26: with --init, run the loaded policy this many env steps (all envs together) to fill the "
                         "reward normalization before learning, unless vecnormalize.pkl sits next to the --init model")
    ap.add_argument("--tag", default="", help="T26: appended to the run name")
    ap.add_argument("--save-every", type=int, default=0,
                    help="T26: also save the model every this many steps (runs/<name>/ckpt/), to pick one afterwards")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import torch
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

    from train.sb3_utils import ValidationCallback, build

    include_speed = not a.no_speed
    name = f"{a.algo}_{a.dr}_seed{a.seed}" + ("" if include_speed else "_nospeed")
    env_kw = {}
    if a.movers[1] > 0:
        env_kw |= {"movers": tuple(a.movers), "mover_speed": tuple(a.mover_speed)}
        name += "_carts"
    if a.collision_margin > 0:
        env_kw["collision_margin"] = a.collision_margin
        name += f"_margin{round(a.collision_margin * 100)}cm"
    if a.walkers[1] > 0:
        env_kw |= {"walkers": tuple(a.walkers), "walker_speed": tuple(a.walker_speed)}
        name += "_walkers"
    if a.n_beams != 36:
        raw = a.raw_beams or 360
        env_kw |= {"n_beams": a.n_beams, "n_raw_beams": raw}
        name += f"_b{a.n_beams}"
    if a.nominal != "nominal":
        from legocar.calib import NOMINALS
        env_kw["nominal"] = NOMINALS[a.nominal]
        name += f"_{a.nominal}"
    if a.course != "train":
        name += "_" + a.course.replace("+", "-")     # T21: e.g. _train-narrow-hallway (one preset per episode)
    if a.guard_penalty > 0:
        env_kw["guard_penalty"] = a.guard_penalty
        name += f"_gp{a.guard_penalty:g}"
    if a.init:
        name += "_cont"
    if a.lr:
        name += f"_lr{a.lr:g}"
    name += a.tag
    out = Path(a.out) if a.out else ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    n_envs = a.n_envs or (8 if a.algo == "ppo" else 4)
    val_every = a.val_every or (100_000 if a.algo == "ppo" else 25_000)
    torch.set_num_threads(1)

    env = make_vec_env(make_env, n_envs=n_envs, seed=a.seed, vec_env_cls=SubprocVecEnv if a.vec == "subproc" else DummyVecEnv,
                       env_kwargs=dict(dr_mode=a.dr, course=a.course, include_speed=include_speed, **env_kw))
    # Rewards are normalized for learning only. Observations are not normalized: the
    # exported policy must take the raw observation from coord/INTERFACES.md.
    env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=0.99)

    cfg = vars(a) | {"name": name, "include_speed": include_speed, "n_envs": n_envs, "val_every": val_every,
                     "n_beams": a.n_beams, "n_raw_beams": env_kw.get("n_raw_beams", 180),
                     "commit": git_commit(), "obs_len": int(env.observation_space.shape[0])}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"training {name}: {cfg}", flush=True)

    if a.init:
        from stable_baselines3 import PPO, SAC
        custom = {"learning_rate": a.lr, "lr_schedule": (lambda _: a.lr)} if a.lr else None
        model = {"ppo": PPO, "sac": SAC}[a.algo].load(a.init, env=env, device="cpu", tensorboard_log=str(out / "tb"),
                                                       custom_objects=custom)
        model.set_random_seed(a.seed)
        assert model.observation_space.shape == env.observation_space.shape, "--init model has another observation length"
        saved = Path(a.init).parent / "vecnormalize.pkl"
        if saved.exists():                     # T26: the reward scale the model was trained with
            env.ret_rms = VecNormalize.load(str(saved), env.venv).ret_rms
            print(f"reward normalization from {saved}", flush=True)
        elif a.norm_warmup > 0:                # T26: fill it by running the loaded policy (no learning)
            obs = env.reset()
            for _ in range(max(1, a.norm_warmup // n_envs)):
                act, _ = model.predict(obs, deterministic=False)
                obs, _, _, _ = env.step(act)
            print(f"reward normalization warmed up over {a.norm_warmup} steps: return std "
                  f"{float(env.ret_rms.var) ** 0.5:.3f}", flush=True)
    else:
        model = build(a.algo, env, a.seed, out, lr=a.lr)
    t0 = time.time()
    cb = ValidationCallback(out, val_every, a.val_episodes, include_speed, a.course, env_kw, eval_at_start=bool(a.init))
    callbacks = cb
    if a.save_every > 0:
        from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
        callbacks = CallbackList([cb, CheckpointCallback(max(1, a.save_every // n_envs), str(out / "ckpt"), name_prefix="step")])
    model.learn(total_timesteps=a.steps, callback=callbacks, tb_log_name="run", progress_bar=False)
    model.save(out / "final.zip")
    env.save(str(out / "vecnormalize.pkl"))     # T26: reward normalization, for a later --init
    cfg |= {"wall_s": round(time.time() - t0), "best_val_success": cb.best[0], "best_val_progress": cb.best[1]}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    env.close()
    print(f"done {name} in {cfg['wall_s']} s, best val success {cb.best[0]:.0%}", flush=True)


if __name__ == "__main__":
    main()
