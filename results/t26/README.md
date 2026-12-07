# T26: guard-aware training (no car needed)

## Why

On the car the model sometimes aims at things the guard then has to save it from (straight at a can 8 cm ahead,
or at the wall beside a gap), so the guard slows, stops and backs up a lot ("way too careful"). T26 trains the
model with the car's guard in mind: every step, the env asks what the car's guard (`legocar/guard.py`,
`REAL_CAR`) would make of the commanded steering on the scan the model just got, and takes a little reward
off when the free path along that arc is under the guard's slow distance (0.22 m):

    penalty = guard_penalty x (1 - d / 0.22)   for d < 0.22 m, else 0

(`legocar/env.py` `guard_penalty`, opt-in; defaults unchanged: fixed rollouts hash the same as on main.)
With `ppo_t25_room` on the course mix the penalty would fire on 2.5 % of steps (0.6 on average at
`guard_penalty` 1) and costs 12 % more time per step.

Also: when continuing a model (`--init`), the reward normalization now starts from the model's saved
statistics (`vecnormalize.pkl`, saved from now on) or is warmed up first by running the loaded model
(`--norm-warmup`, 50 000 steps here). Before, it started at a return scale of 1 while the model was trained
at about 10, which likely caused the drop at the start of every continued run (T21, T22, T25). In T26 the
control run no longer drops at the start (39 % -> 38-41 %).

## How each model is scored (replay only, nothing trained)

- Held-out courses: `scripts/eval_carts_2d.py --nominal real`, 7 course types x 100 episodes, test seeds from
  100000, no guard (`results/t26/*heldout*.csv`).
- Room scenes with the car's guard and turn-around: `pi/test_room_2d.py` (gap: a 0.38 m opening in a wall,
  27 starts; photo spot: can 8 cm ahead and canister at the side, 20 seeds). Same numbers as reported for T25.

## Round 1 (trained): four runs from ppo_t25_room

Commit 2a36690, seed 0, 3M steps each, 8 envs, PPO, from `ppo_t25_room`'s final checkpoint (T25), course mix
train+narrow+tight+clutter+gates on the calibrated car, 3 cm margin, no speed input, 100 validation episodes:

    COMMON="--dr all --no-speed --collision-margin 0.03 --nominal real --course train+narrow+tight+clutter+gates \
        --vec subproc --val-episodes 100 --seed 0 --init <ppo_t25_room final.zip> --norm-warmup 50000 --steps 3000000"
    python scripts/train_policy.py $COMMON --lr 3e-5                       # control: no penalty
    python scripts/train_policy.py $COMMON --lr 3e-5 --guard-penalty 0.5
    python scripts/train_policy.py $COMMON --lr 3e-5 --guard-penalty 1.5
    python scripts/train_policy.py $COMMON --lr 1e-4 --guard-penalty 1.5

Wall time 2609-2682 s each, all four at once. Validation success (100 episodes on the mix, 39 % at the start):
control 33-42 %, gp 0.5 32-44 %, gp 1.5 35-49 % (best 49 % at 0.9M), gp 1.5 at lr 1e-4 38-50 % (best 50 % at 2.0M).

Held-out success in % (`r1_heldout_real_car.csv`):

| model | tight | narrow | train | real_a | real_b | clutter | gates | mean |
|---|---|---|---|---|---|---|---|---|
| T21 (`ppo_t21_mix_cont`) | 56 | 82 | 82 | 100 | 100 | 50 | 52 | 74.6 |
| T25 (`ppo_t25_room`, on main for the car) | 48 | 81 | 88 | 100 | 100 | 54 | 52 | 74.7 |
| control, best | 53 | 82 | 85 | 100 | 100 | 54 | 53 | 75.3 |
| control, final | 51 | 83 | 88 | 100 | 100 | 52 | 57 | 75.9 |
| gp 0.5, best | 58 | 82 | 89 | 100 | 100 | 56 | 59 | 77.7 |
| gp 0.5, final | 52 | 79 | 82 | 100 | 100 | 54 | 50 | 73.9 |
| gp 1.5, best | 57 | 82 | 85 | 100 | 100 | 56 | 55 | 76.4 |
| gp 1.5, final | 57 | 83 | 82 | 100 | 100 | 58 | 47 | 75.3 |
| gp 1.5 lr 1e-4, best | 54 | 83 | 85 | 100 | 100 | 62 | 54 | 76.9 |
| gp 1.5 lr 1e-4, final | 57 | 83 | 85 | 100 | 100 | 61 | 50 | 76.6 |

Each number is good to about +-5; each mean (700 episodes) to about +-2. So: a small gain at most over T25,
but the penalty runs no longer have T25's weak `tight` (57 vs 48).

Room scenes with the car's guard (`r1_room.csv`; gap: through of 27, guard stops and back-ups per run;
photo spot: out of 20, median seconds to get out, turn-arounds per run). No contact anywhere.

| model | gap through | stops | back-ups | photo out | median s | turn-arounds |
|---|---|---|---|---|---|---|
| T21 | 22/27 | 3.1 | 1.0 | 19/20 | 26 | 1.05 |
| T25 `ppo_t25_room` | 27/27 | 0.6 | 0.2 | 19/20 | 9 | 0.15 |
| control, best | 24/27 | 1.4 | 0.9 | 16/20 | 24 | 1.20 |
| control, final | 23/27 | 1.9 | 1.0 | 16/20 | 28 | 1.25 |
| gp 0.5, best | 24/27 | 2.6 | 0.9 | 18/20 | 34 | 1.05 |
| gp 0.5, final | 14/27 | 4.4 | 3.0 | 17/20 | 13 | 0.50 |
| gp 1.5, best | 26/27 | 1.5 | 0.5 | 20/20 | 23 | 1.00 |
| gp 1.5, final | 26/27 | 0.8 | 0.3 | 20/20 | 21 | 1.00 |
| gp 1.5 lr 1e-4, best | 21/27 | 2.9 | 1.6 | 16/20 | 28 | 1.20 |
| gp 1.5 lr 1e-4, final | 20/27 | 2.7 | 1.6 | 16/20 | 28 | 1.20 |

Here nothing beats T25: even the control run got worse in the room scenes, so more training on the mix moves
away from T25's room behaviour, and the scenes change a lot from one checkpoint to the next. gp 1.5 at lr 3e-5
is the closest (26/27 through the gap, 20/20 out of the photo spot, but 21-23 s instead of 9 s).

## Round 2 (trained): the penalty with more seeds, checkpoints every 250k steps

Commit 92080c9, from `ppo_t25_room` again, lr 3e-5, otherwise as round 1, plus `--save-every 250000`:

    python scripts/train_policy.py $COMMON --lr 3e-5 --save-every 250000 --seed 1 --guard-penalty 1.5
    python scripts/train_policy.py $COMMON --lr 3e-5 --save-every 250000 --seed 2 --guard-penalty 1.5
    python scripts/train_policy.py $COMMON --lr 3e-5 --save-every 250000 --seed 0 --guard-penalty 3
    python scripts/train_policy.py $COMMON --lr 3e-5 --save-every 250000 --seed 1 --guard-penalty 3

Wall time 2724-2743 s each. Validation (39 % at the start): gp 1.5 seed 1 37-49 % (best at 2.7M), seed 2
36-45 %, gp 3 seed 0 37-48 % (best at 3.0M), seed 1 36-47 %. Round 1's control stayed at 33-42 %, so the
penalty does lift success on the training mix a little.

Room scenes for all 48 checkpoints and each run's best and final (`r2_room_all_checkpoints.csv`, no contact
anywhere): through the gap 14-26 of 27 (median 22), out of the photo spot 9-20 of 20 (median 18). T25's
27/27 and 19/20 in 9 s is not reached. The models best on validation are among the worst here (gp 3 seed 0
best: 17/27 and 14/20), so doing better on the training mix does not make the car better in these scenes.
Best checkpoints by a room score (gap/27 + photo/20 - 0.1 x stops - 0.01 x median seconds; T25 scores 1.80):

| checkpoint | gap through | stops | back-ups | photo out | median s | turn-arounds | score |
|---|---|---|---|---|---|---|---|
| gp 3 seed 1, 250k | 26/27 | 1.0 | 0.1 | 20/20 | 24 | 0.95 | 1.62 |
| gp 1.5 seed 2, 500k | 24/27 | 1.8 | 0.9 | 20/20 | 10 | 0.30 | 1.61 |
| gp 1.5 seed 1, 250k | 24/27 | 1.8 | 0.8 | 20/20 | 10 | 0.00 | 1.61 |
| gp 3 seed 1, 3000k | 21/27 | 1.9 | 1.4 | 20/20 | 9 | 0.15 | 1.49 |
| gp 3 seed 1, 1750k | 26/27 | 1.1 | 0.4 | 18/20 | 31 | 1.10 | 1.45 |

Held-out success in % for those five, the four best-by-validation models and one more checkpoint
(`r2_heldout_real_car.csv`):

| model | tight | narrow | train | real_a | real_b | clutter | gates | mean |
|---|---|---|---|---|---|---|---|---|
| gp 3 seed 1, 250k | 52 | 80 | 84 | 100 | 100 | 59 | 49 | 74.9 |
| gp 1.5 seed 2, 500k | 49 | 80 | 84 | 100 | 100 | 60 | 54 | 75.3 |
| gp 1.5 seed 1, 250k | 48 | 81 | 83 | 100 | 100 | 59 | 51 | 74.6 |
| gp 3 seed 1, 3000k | 53 | 83 | 81 | 100 | 100 | 53 | 61 | 75.9 |
| gp 3 seed 1, 1750k | 53 | 86 | 84 | 100 | 100 | 54 | 57 | 76.3 |
| gp 1.5 seed 2, 2250k | 51 | 81 | 82 | 100 | 100 | 57 | 48 | 74.1 |
| gp 3 seed 0, best (3.0M) | 57 | 83 | 80 | 100 | 100 | 59 | 57 | 76.6 |
| gp 1.5 seed 1, best (2.7M) | 55 | 85 | 89 | 100 | 100 | 52 | 58 | 77.0 |
| gp 3 seed 1, best | 56 | 83 | 79 | 100 | 100 | 57 | 58 | 76.1 |
| gp 1.5 seed 2, best | 53 | 81 | 80 | 100 | 100 | 61 | 55 | 75.7 |

All within about +-2 of T25's 74.7. The best-by-validation models are 1-2 points higher on the held-out
courses but worse in the room scenes; the best room checkpoints are level with T25 on the held-out courses.
