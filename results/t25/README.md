# T25: room-like courses (clutter, gates), fine-tuning T21

## What changed (commit dff8669)

- `legocar/courses.py`, two new presets; the old presets draw the same random numbers as before, so their
  courses are unchanged:
  - `clutter`: 1.0-1.6 m wide, many small things (0.06-0.20 m) in the open, at least 0.30 m between them;
  - `gates`: 0.8-1.4 m wide, walls across the corridor with one opening of 0.32-0.50 m (the car is 0.19 m
    wide), every 1.8 m or so, plus a few boxes.
- `scripts/train_policy.py --lr`: learning rate, also when continuing with `--init`.

## Training (trained)

PPO, seed 0, 8 envs, no speed in the observation, calibrated car (`--nominal real`), course mix
train + narrow + tight + clutter + gates:

    COMMON="--dr all --no-speed --collision-margin 0.03 --nominal real \
        --course train+narrow+tight+clutter+gates --vec subproc --val-episodes 50"
    python scripts/train_policy.py $COMMON --seed 0 --init <T21 best.zip> --lr 1e-4 --steps 3000000
    python scripts/train_policy.py $COMMON --seed 0 --init <T21 best.zip> --lr 3e-5 --steps 3000000
    python scripts/train_policy.py $COMMON --seed 0 --steps 5000000

The T21 start is `ppo_all_seed0_nospeed_carts_margin3cm_walkers_train-narrow-hallway_cont`, best checkpoint
(the model on the car since 2026-12-06).

| run | wall time | validation success (50 episodes on the mix) |
|---|---|---|
| continue T21, lr 1e-4, 3M | 1897 s | 56 % at 0, 38-54 % after, best 60 % at 2.7M, 42 % at the end |
| continue T21, lr 3e-5, 3M | 1902 s | 56 % at 0, 44-54 % after, 48 % at the end |
| from scratch, 5M | 2628 s | 12 % at 0.1M, 50 % at the end |

50 episodes is noisy (about +-7 %), so the curves say little beyond "no clear gain on the mix".

## Held-out courses (replay only, no training)

`results/t25/t25_heldout_real_car.csv`: 100 episodes per course, test seeds from 100000, calibrated car,
no guard:

    python scripts/eval_carts_2d.py <policies...> --cells tight:0-0:0 narrow:0-0:0 train:0-0:0 \
        real_a:0-0:0 real_b:0-0:0 clutter:0-0:0 gates:0-0:0 --episodes 100 --workers 14 --nominal real \
        --csv results/t25/t25_heldout_real_car.csv

Success in %:

| policy | tight | narrow | train | real_a | real_b | clutter | gates | mean |
|---|---|---|---|---|---|---|---|---|
| T8 `ppo_all_seed0_nospeed` | 49 | 72 | 75 | 100 | 91 | 54 | 27 | 67 |
| T21 (on the car) | 56 | 82 | 82 | 100 | 100 | 50 | 52 | 75 |
| scratch 5M, best | 54 | 86 | 69 | 86 | 100 | 43 | 41 | 68 |
| lr 1e-4, best (2.7M) | 52 | 82 | 78 | 98 | 100 | 60 | 56 | 75 |
| lr 1e-4, final | 53 | 76 | 78 | 100 | 100 | 66 | 50 | 75 |
| **lr 3e-5, final** | 48 | 81 | 88 | 100 | 100 | 54 | 52 | 75 |

With 100 episodes one number is good to about +-5 %, so on these courses the fine-tuned models are as good
as T21, not better; the model trained from scratch for 5M steps is worse.

## With the car's guard, in two scenes from the room (replay only)

Scripts in the session scratchpad (not in the repo): the policy plus `RecoveryGuard(REAL_CAR)` and
`TurnAround` from `jason/T5-pi-loop` at a961d92 (the recovery as on the car at 21:30 on 2026-12-06), car
model `REAL` (calibrated, full-lock curvature 1.82 1/m), lidar noise on.

- Gap: a wall 1.2 m ahead with one 0.38 m opening (twice the car's width), 27 starts (3 gap positions x 3
  start offsets x 3 headings); through = the car's centre past the wall within 60 s.
- Photo spot: the 21:45 drive's last position (spray can 8 cm ahead, canister 5 cm off the right side,
  bottle behind); out = 0.6 m from the start without a touch within 60 s, 20 seeds.

| policy | gap: through | gap: stops / back-ups per run | photo spot: out | median time out | turn-arounds per run |
|---|---|---|---|---|---|
| T21 | 22/27 | 3.1 / 1.0 | 19/20 | 26 s | 1.05 |
| lr 1e-4, best | 27/27 | 1.7 / 0.4 | 19/20 | 24 s | 1.05 |
| lr 1e-4, final | 25/27 | - | 20/20 | 24 s | - |
| **lr 3e-5, final** | 27/27 | 0.6 / 0.1 | 19/20 | 9 s | 0.15 |

No hits in either scene for any of them.

## Chosen for the car

`lr 3e-5, final` (`ppo_all_seed0_nospeed_margin3cm_real_train-narrow-tight-clutter-gates_cont_lr3e-05`,
final, 3 002 368 steps), copied to `policies/ppo_t25_room.onnx` on `jason/T5-pi-loop` (commit 0dbc48e).
Reason: the same held-out success as T21, but in the gap and photo-spot scenes the guard has to step in far
less (stops 0.6 against 3.1 per run) and it gets out of the photo spot in 9 s instead of 26 s. Its weak
point: `tight` 48 % against T21's 56 % (within the noise, but the direction is the wrong one). Not yet driven
on the real car.
