# T22: narrower courses, finer lidar slices, calibrated sim

## What changed in the sim (commit 26c337e, f8e4ca0)

- `legocar/calib.py`: `REAL_20261206`, the car measured on the floor on 2026-12-06 (data/real_runs/):
  speed = 0.00577 x power - 0.002 m/s (sim before: 0.0102 x power - 0.094), steering lock to lock 0.36 s
  (steer_rate 5.6, was 4.0), latency 0.10 s (was 0.04), speed noise 0.015. `--nominal real` centres the
  domain randomization on it.
- `legocar/courses.py`: preset `tight`, 0.55-0.75 m wide with small boxes (min gap 0.32 m).
- `--n-beams 72`: 72 slices of 5 degrees from 360 simulated rays (default stays 36 x 10 degrees).

## Round 1: from scratch (trained)

Commit f8e4ca0, PPO, 3M steps, 8 envs (subproc), seeds below, `--dr all --collision-margin 0.03
--nominal real --course train+narrow+tight --val-episodes 50`, speed in the observation (obs length 43
for 36 slices, 79 for 72), no carts or walkers.

    python scripts/train_policy.py --dr all --collision-margin 0.03 --nominal real \
        --course train+narrow+tight --vec subproc --val-episodes 50 --seed S [--n-beams 72]

| run | slices | seed | wall time | best validation success |
|---|---|---|---|---|
| ppo_all_seed0_margin3cm_b72_real_train-narrow-tight | 72 | 0 | 2672 s | 56 % |
| ppo_all_seed1_margin3cm_b72_real_train-narrow-tight | 72 | 1 | 2663 s | 58 % |
| ppo_all_seed0_margin3cm_real_train-narrow-tight | 36 | 0 | 2409 s | 62 % |

Exported (best checkpoint) to `policies/`.

## Held-out test (replay only, no training)

Calibrated car (`--nominal real`), no randomization, no carts, margin 0, 100 episodes per cell, reset seeds
100000+ (`TEST_SEED0`), same courses for every policy. CSV: `t22_heldout_real_car.csv`.

    python scripts/eval_carts_2d.py policies/*.onnx <T8 onnx> <T21 onnx> \
        --cells tight:0-0:0 narrow:0-0:0 train:0-0:0 real_a:0-0:0 real_b:0-0:0 \
        --episodes 100 --workers 14 --nominal real --csv results/t22/t22_heldout_real_car.csv

Success rate:

| policy | tight | narrow | train | real_a | real_b |
|---|---|---|---|---|---|
| T8 ppo_all_seed0_nospeed (on the car now) | 49 % | 72 % | 75 % | 100 % | 91 % |
| T21 ..._walkers_train-narrow-hallway_cont (in the CSV as ppo_t21_mix_cont) | 56 % | 82 % | 82 % | 100 % | 100 % |
| T22 72 slices, seed 0 | 42 % | 81 % | 63 % | 100 % | 100 % |
| T22 72 slices, seed 1 | 55 % | 86 % | 64 % | 100 % | 100 % |
| T22 36 slices, seed 0 | 46 % | 89 % | 65 % | 100 % | 100 % |

Mean speed 0.29-0.34 m/s for all of them.

Reading:

- 72 slices did not beat 36 here: the two 72-slice seeds are 42 % and 55 % on `tight`, the 36-slice
  control 46 %. One seed per setting is not enough to say more.
- Trained from scratch, all three are worse than T8 and T21 on `train` (63-65 % vs 75-82 %), better
  than T8 on `narrow`, and none beats T21 on `tight`. Same finding as T21: continuing from a trained
  model beat starting again.
- Not like for like: these three see their speed and never met carts or walkers; T8 and T21 are
  no-speed models and T21 trained with carts and walkers.

## Round 2: continued from T21 (trained; it got worse)

Commit f8e4ca0 (the runs record "f8e4ca0-dirty": only the eval script, committed later in fe17187, was
changed then). Same calibrated car, 36 slices and no speed (the T21 model's observation), T21's carts and
walkers, plus the `tight` course:

    python scripts/train_policy.py --dr all --no-speed --movers 0 2 --walkers 0 2 --collision-margin 0.03 \
        --nominal real --course train+narrow+hallway+tight --init runs/_init_t21/best.zip \
        --seed S --vec subproc --val-episodes 50          # S = 0, 1, 2; 3M steps each, about 2015 s

`runs/_init_t21/best.zip` is a copy of the T21 run's best checkpoint
(`ppo_all_seed0_nospeed_carts_margin3cm_walkers_train-narrow-hallway_cont`, 2.2M steps, commit 02c87ab).

Validation success (50 episodes on that mix, carts and walkers on): 28 % at step 0 (T21 as it is), then
down in all three seeds, at 3M steps 10 %, 8 % and 16 %; every run's best checkpoint is its step 0,
that is T21 itself. Held-out test of the final checkpoints (replay only; same cells, episodes and seeds
as above; CSV `t22_cont_final_heldout_real_car.csv`):

| policy | tight | narrow | train | real_a | real_b |
|---|---|---|---|---|---|
| T21 (start of the round) | 56 % | 82 % | 82 % | 100 % | 100 % |
| continued, seed 0, final | 50 % | 71 % | 71 % | 100 % | 100 % |
| continued, seed 1, final | 38 % | 74 % | 70 % | 16 % | 100 % |
| continued, seed 2, final | 38 % | 85 % | 79 % | 100 % | 24 % |

Nothing from T22 beats T21; T21 (`ppo_t21_mix_cont`) stays on the car. Not found out why the continued
round lost ground here when T21's own continued round gained; candidates: the reward normalization
starting afresh, and carts or walkers in the 0.55-0.75 m `tight` corridors making many episodes
impossible. Not tested.
