# Hallway walkers (T20, 2026-12-06)

Jason asked for carts that go back and forth like a person walking down a hallway.
`legocar/movers.py` `Walker`: a 0.30 x 0.30 x 0.36 m cart (the same as the crossing carts) that
walks along the corridor between two points 1.5-2.5 m apart at a constant speed, turns round at
each end, and follows the curves. It keeps to a random side and always leaves at least 0.40 m free
on the other side (`PASS_GAP`; the car is 0.19 m wide, 0.25 m with Isaac's wheels). It stays 0.3 m
clear of static boxes and starts at least 1.4 m along the course. **The walkers are blind: they
don't stop or step aside for the car.** Their positions depend only on time, so the 2D env, the
2D reference run and Isaac all see the same motion. The new `hallway` course preset
(`legocar/courses.py`): 1.0-1.2 m wide, 9-12 m long, long straights, gentle curves, few boxes.

Where they are available (all opt-in, off by default):

- 2D training env: `LegoCarEnv(walkers=(lo, hi), walker_speed=(0.10, 0.25))`; with walkers off, the
  env is bit-identical to before (checked on all four randomization modes);
- `isaac/drive_demo.py --walkers N --walker-speed V` (seed 50000+trial), `isaac/eval_isaac.py --walkers`,
  `isaac/variety_loop.py --walkers N [--no-crossing]` (1..N walkers per episode, random speed);
- `scripts/eval_guard_2d.py --walkers N --course-seed S`.

## 2D test: guard v3 against walkers (`guard_2d_hallway*_walkers2_noise_v3.csv`)

    python scripts/eval_guard_2d.py --policies "<tier-A dir>/*.onnx" "<T19 interim>/*.onnx" --courses hallway \
        --course-seed S --trials 6 --movers 0 --walkers 2 --isaac-wheels --lidar-noise --modes none recover

for S = 1, 2, 3, 4, at code a0bf161. Policies: the PR #3 ONNX files at 025be51, plus the T19 checkpoint
at ~1.1M steps (`ppo_sensor_seed0_nospeed_carts_margin3cm`, not the committed final one), plus FTG.
For trial k: start pose 10000+k, walkers 50000+k, lidar noise 20000+k. Two walkers at 0.18 m/s. Isaac's
wheel colliders count. 4 hallways x 8 controllers x 6 trials = 192 runs per column.

| success / wall / car into cart / cart into car / timeout | no guard | guard v3 (recover) |
|---|---|---|
| total (192 runs) | 55 / 14 / 90 / 33 / 0 | 77 / 0 / 0 / 112 / 3 |

Success per controller (out of 24), no guard -> recover: FTG 3 -> 3, ppo_all_seed0 9 -> 12,
ppo_all_seed0_nospeed 7 -> 12, ppo_dynamics_seed0 8 -> 10, ppo_dynamics_seed0_nospeed 5 -> 9,
ppo_none_seed0_nospeed 12 -> 13, ppo_sensor_seed0_nospeed 3 -> 9, T19 interim 8 -> 9.

**Walkers coming head-on are the hard case.** In 67 walker hits with the guard on (hallways 2 and 3),
64 walkers were walking towards the car and 58 hit while the guard was in its first second after a
stop. The guard assumes obstacles stand still. As the walker comes closer, the free path along every
arc shrinks. The guard swerves, which yaws the car, and then stops at an angle with a wheel or
corner in the walker's lane, and the walker walks into it. In the traced case
(hallway 2, trial 0, ppo_all_seed0_nospeed), when the walker was detected coming closer, its side was
already a few mm inside the line the car's front-right wheel sweeps: no arc, forward or back, was
free.

## Tried and dropped: steering assist below the stop distance, and "dodge"

`dodge_dropped.patch` (against a0bf161, not committed): (A) the steering assist also works when the
policy's arc has less than 0.15 m free, instead of stopping; (B) while stopped, if beams get closer
(something coming at the car, mean of 2 scans vs 2 scans 0.3 s older), drive the freest arc with
0.40 m free, or back up if it comes from the front. Same commands and seeds:

| success / wall / car into cart / cart into car / timeout | guard v3 | v3 + A + B |
|---|---|---|
| hallways, 2 walkers (192 runs) | 77 / 0 / 0 / 112 / 3 | 74 / 0 / 1 / 114 / 3 |
| real_a/real_b, no carts (80 runs, `--movers 0`) | 80 / 0 / 0 / 0 / 0 | 80 / 0 / 0 / 0 / 0 |
| real_a/real_b, 1 crossing cart (80 runs, `--movers 1`) | 45 / 0 / 0 / 30 / 5 | 37 / 0 / 0 / 38 / 5 |

(guard v3 rows for real_a/real_b: `results/wheels/guard_2d_movers*_wheels_noise_v3.csv`, T18.) No gain
with walkers, worse with crossing carts, so guard v3 stays. Handling walkers properly needs either a
guard that predicts where a moving obstacle is going (track its velocity across scans) or a policy
that learns to keep to the free side (train with `walkers=(0, 2)`).

## Isaac

Smoke test: `isaac\run.bat isaac\drive_demo.py --course hallway --seed 3 --walkers 2 --controller policy
--policy <T19 interim> --trial 0 --no-render --guard recover`: the walkers load as kinematic bodies, move
and turn with the corridor. The car passed a walker, turned back into its lane, stopped for it and was hit
on the front-right wheel at 6.96 s (`cart_into_car`; the 2D reference run of drive_demo also ends at 6.7 s).

Live window (only replays the policy, nothing is trained): `isaac\run.bat isaac\variety_loop.py --gui
--courses hallway --walkers 2 --no-crossing --policies <T19 final ppo_all_seed0_nospeed_carts_margin3cm.onnx>
--guard recover --seed 2` (the file committed in `policies/` on `jason/T19-train-movers`; 1-2 walkers at
random speed per episode). First 4 episodes:
4 successes.
