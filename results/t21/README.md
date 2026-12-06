# T21: keep training with walking carts (2026-12-06)

Jason asked to keep training after T19/T20. Round 1 adds the hallway walkers (T20) to the 2D
training env, alongside the crossing carts and the 3 cm margin of T19.

New opt-in flags in `scripts/train_policy.py` (defaults unchanged): `--walkers LO HI`,
`--walker-speed LO HI` (default 0.10-0.25 m/s), and `--init <model.zip>` to keep training a saved
model (reward normalization starts afresh; the starting model is validated at step 0).
`scripts/eval_carts_2d.py` cells take an optional walkers field: `course:carts:margin:walkers`.

## Round 1 runs (training, commit 7b29a05)

| run | command | wall time | val success at 0 | best val success (step) | final |
|---|---|---|---|---|---|
| ..._walkers_cont | `python scripts/train_policy.py --dr all --no-speed --movers 0 2 --walkers 0 2 --collision-margin 0.03 --init <T19 runs/ppo_all_seed0_nospeed_carts_margin3cm/best.zip> --vec subproc` | 49 min | 33% | 43% (0.3M) | 30% |
| ..._walkers (fresh) | same without `--init` | 50 min | - | 40% (3.0M) | 40% |

Validation: 30 episodes on the training env (train preset, 0-2 carts, 0-2 walkers, 3 cm margin),
seeds 50000+. Curves `val_*.csv`, settings `config_*.json`. best.zip exported to
`isaac/out/policies_t21/` (not committed).

## Held-out test, 2D, no guard (`t21_carts_walkers_2d_eval.csv`)

    python scripts/eval_carts_2d.py <tier-A ppo_all_seed0_nospeed.onnx> <T19 policies/ppo_all_seed0_nospeed_carts_margin3cm.onnx> \
        "isaac/out/policies_t21/*.onnx" --episodes 100 --workers 12 --cells train:0-0:0 train:1-2:0.03 \
        train:0-0:0.03:1-2 train:1-2:0.03:1-2 hallway:0-0:0.03:2-2 real_a:1-1:0.03 real_b:1-1:0.03 real_a:0-0:0.03:1-1

Commit 7b29a05 + abc3ec9 (eval script). 100 episodes per cell, reset seeds 100000+, NOMINAL car, the same
episodes for every policy. Success rate (cell = course : crossing carts : margin m : walkers):

| policy | train 0:0 | train 1-2:0.03 | train 0:0.03:1-2 | train 1-2:0.03:1-2 | hallway 0:0.03:2 | real_a 1:0.03 | real_b 1:0.03 | real_a 0:0.03:1 |
|---|---|---|---|---|---|---|---|---|
| tier A ppo_all_seed0_nospeed | 78 | 30 | 37 | 14 | 35 | 37 | 5 | 43 |
| T19 ppo_all ..._carts_margin3cm | 77 | 33 | 39 | 18 | 33 | 34 | 11 | 49 |
| T21 ..._walkers (fresh) | 83 | 30 | 41 | 15 | 40 | 11 | 5 | 29 |
| T21 ..._walkers_cont | 85 | 35 | 41 | 17 | 37 | 18 | 7 | 35 |

One standard error is about 5 points near 50% and 4 points near 20%.

**Result: training with walkers did not help with walkers and made the real-course layouts worse.**
With walkers (train and hallway cells) the T21 models are 2-7 points better, within noise. On real_a
with a cart they drop to 11-18% from 34-37%, and with a walker on real_a to 29-35% from 43-49%. The
plain training courses improve a little (83-85% vs 77-78%). real_a/real_b have sharp 90-degree
corners and boxes flush against the walls, unlike the training preset's rounded bends, so the
walker-trained policies moved further from what works there. They should not go on the car.

Isaac, hallway with 1-2 walkers at random speed, guard on (`isaac/variety_loop.py --gui --courses hallway
--walkers 2 --no-crossing --guard recover`, live window, only replays): T19 model 15/26 success; the
T21 continued model (best checkpoint, 0.3M steps) 27/51. Same within noise.

## Round 2 (running)

Opt-in course mix: `LegoCarEnv(course="train+narrow+hallway")` draws one preset per episode (a single
preset is unchanged: same observations and rewards over 4 dr modes x 5 episodes, hash-checked against
a0bf161). Two runs at commit 02c87ab, `--course train+narrow+hallway --dr all --no-speed --movers 0 2
--walkers 0 2 --collision-margin 0.03 --vec subproc`, one with `--init <T19 best.zip>` and one fresh.
real_a/real_b stay out of training.
