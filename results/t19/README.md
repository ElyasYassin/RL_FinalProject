# T19: PPO retrained with moving carts and a 3 cm collision margin (2026-12-06)

The tier-A policies never saw a moving obstacle, and they were scored with the car's
0.35 x 0.19 m rectangle while Isaac's wheel colliders reach 3 cm further out. T19 adds two
opt-in options to the 2D training env (`legocar/env.py`, both off by default, so the env is
bit-identical to before when they are off):

- `movers=(lo, hi)`: lo..hi carts per episode crossing the corridor (`legocar/movers.py`), peak
  speed drawn from `mover_speed=(0.08, 0.25)` m/s;
- `collision_margin=m`: the car counts as touching when a wall, box or cart is within m of its
  rectangle (0.03 ~ Isaac's wheels).

## Runs (training, commit 5b670a6)

Same PPO settings as tier A (MLP 256x256 tanh, n_steps 512 x 8 envs, 3M steps, seed 0, no speed
input). Validation: 30 episodes every 100k steps on the training env's own settings (seeds 50000+).
`best.zip` = best validation (success, then progress), exported with `scripts/export_policy.py`
(commit 42263bf) to `policies/*.onnx` (max |onnx - sb3| < 1e-6).

| run | command | wall time | best val success (step) | final val success |
|---|---|---|---|---|
| ppo_all_seed0_nospeed_carts_margin3cm | `python scripts/train_policy.py --dr all --no-speed --movers 0 2 --collision-margin 0.03 --vec subproc` | 67 min | 50% (2.6M) | 30% |
| ppo_sensor_seed0_nospeed_carts_margin3cm | same with `--dr sensor` | 67 min | 50% (2.6M) | 37% |

Validation is noisy (30 episodes: one episode = 3.3 points) and on harder episodes than tier A's
(0-2 crossing carts, 3 cm margin), so these numbers are not comparable to tier A's validation.
Curves: `val_*.csv`; settings: `config_*.json`.

## Held-out test, 2D, no guard (`carts_2d_eval_final.csv`)

`python scripts/eval_carts_2d.py "<tier-A dir>/*.onnx" "isaac/out/policies_t19_final/*.onnx" --episodes 50 --workers 8`
at commit 42263bf. 50 episodes per cell, reset seeds 100000+, NOMINAL car, no randomization; the same
episodes for every policy. Tier-A files: the PR #3 ONNX files at 025be51. Cell = course : carts per
episode : margin (m). Success rate:

| policy | train 0:0 | train 1-2:0 | train 0:0.03 | train 1-2:0.03 | real_a 1:0 | real_b 1:0 | real_a 1:0.03 | real_b 1:0.03 |
|---|---|---|---|---|---|---|---|---|
| ppo_all_seed0 | 74 | 34 | 54 | 24 | 40 | 16 | 34 | 6 |
| ppo_all_seed0_nospeed | 74 | 42 | 56 | 32 | 32 | 16 | 30 | 4 |
| ppo_dynamics_seed0 | 64 | 40 | 50 | 24 | 30 | 18 | 2 | 8 |
| ppo_dynamics_seed0_nospeed | 64 | 28 | 44 | 20 | 36 | 4 | 24 | 0 |
| ppo_none_seed0_nospeed | 74 | 32 | 50 | 20 | 40 | 4 | 16 | 2 |
| ppo_sensor_seed0_nospeed | 68 | 40 | 54 | 26 | 42 | 10 | 34 | 2 |
| **ppo_all_seed0_nospeed_carts_margin3cm** (T19) | 74 | 34 | 56 | 26 | 48 | 16 | 38 | 16 |
| **ppo_sensor_seed0_nospeed_carts_margin3cm** (T19) | 74 | 42 | 60 | 32 | 34 | 10 | 12 | 6 |

**Result: retraining with carts and the margin did not clearly help.** With 50 episodes a cell, one
standard error is about 7 points, and every T19 number is within about 10 points of the best tier-A
policy in that cell. The largest gain is ppo_all T19 on real_b with a cart and the margin (16% vs at
most 8%); it is not better with carts on the training courses. Without the guard, every policy still
fails most episodes with crossing carts. The guard (`legocar/guard.py`, T18) is what makes the
difference there.

## Ablations: carts only, margin only (`carts_2d_eval_ablation.csv`)

Same commit and settings, `--vec dummy` (slower, same training): `--dr all --no-speed --movers 0 2`
(111 min, best val 73% at its own carts-only validation) and `--dr all --no-speed --collision-margin 0.03`
(102 min, best val 70%, margin only). best.zip exported to `isaac/out/policies_t19_ablation/` (not
committed), scored with `python scripts/eval_carts_2d.py "isaac/out/policies_t19_ablation/*.onnx"
--episodes 50 --workers 8 --csv results/t19/carts_2d_eval_ablation.csv` (same episodes as above):

| policy | train 0:0 | train 1-2:0 | train 0:0.03 | train 1-2:0.03 | real_a 1:0 | real_b 1:0 | real_a 1:0.03 | real_b 1:0.03 |
|---|---|---|---|---|---|---|---|---|
| ppo_all_seed0_nospeed_carts | 68 | 48 | 60 | 32 | 40 | 16 | 32 | 0 |
| ppo_all_seed0_nospeed_margin3cm | 74 | 40 | 56 | 26 | 48 | 8 | 36 | 0 |

Also within about 10 points of tier A everywhere. The carts-only run has the best number on the
training courses with carts (48% vs 42%), which is within noise. Neither option on its own gives a
clear gain.
