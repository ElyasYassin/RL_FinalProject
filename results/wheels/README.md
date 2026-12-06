# Wheel contacts count (T18, 2026-12-06)

Isaac's wheel colliders are spheres that reach 0.126 m from the centreline, 3 cm past the
0.35 x 0.19 m rectangle that pass/fail used before, and contacts were only checked every 0.1 s.
From here on a run fails when the rectangle OR a wheel collider touches a wall, box or cart,
checked every physics step (isaac/footprint.py). Older result files (results/*.csv) used the
rectangle every 0.1 s and are kept as they were.

2D files (`scripts/eval_guard_2d.py --isaac-wheels`, policies = PR #3 ONNX files at 025be51,
seeds as in the file's docstring; success / wall / car into cart / cart into car / stuck):

| file | guard | no carts | 1 cart at 0.15 m/s |
|---|---|---|---|
| `*_noguard_and_v1.csv`, guard = none | none | 31/39/0/0/0 | 14/19/29/8/0 |
| `*_stripguard.csv` | strip ahead of the bumper (code 3b02406), margin widened to Isaac's 0.126 m + 2 cm | 70/0/0/0/0 | 39/2/2/21/6 |
| `*_noguard_and_v1.csv`, guard = recover | whole-car sweep, first version | 68/0/0/0/2 | 45/0/0/19/6 |
| `*_v2.csv` | whole-car sweep with Isaac's wheel band, back-up towards the policy's turn | 70/0/0/0/0 | 44/0/1/25/0 |

The strip-guard files were made in a scratch checkout of 3b02406 with this commit's
eval_guard_2d.py and footprint.py copied in, and `GuardConfig(margin_m=0.126 - 0.095 + 0.02)`.

## With lidar noise (`--lidar-noise`, datasheet noise seeded 20000+k as in Isaac)

The guard version of e5d57cc waited at nearly every stop: it compared two single scans, and the
lidar noise alone (1-2 cm std) made a few beams differ by more than 5 cm, so it read "something is
moving" and waited up to 5 s. The 2D files above had no lidar noise, so they didn't show it; Isaac
did (live loop, episode 12: no carts, 4 stops x ~4 s "waiting for movement"). The updated guard
compares medians of 3 scans against a noise-scaled threshold on neighbouring beams (0 false
detections in 60 noisy static scans; crossing carts at 0.08-0.25 m/s flagged 0.9 s after the stop),
adds a steering assist (a slightly wider arc instead of stopping when the policy cuts a corner),
and models Isaac's wheels as circles. The policies also include `ppo_sensor_seed0_nospeed_carts_margin3cm`,
a T19 checkpoint at ~1.1M of 3M steps (`D:/Code/RL_T19/isaac/out/policies_live`, not committed).

| file | guard | no carts | 1 cart |
|---|---|---|---|
| `*_noise_v3.csv`, guard = none | none | 37/43/0/0/0 | 17/23/33/7/0 |
| `*_noise_e5d57cc.csv` | e5d57cc (eval script of this commit, scratch checkout) | 80/0/0/0/0 | 44/0/1/29/6 |
| `*_noise_v3.csv`, guard = recover | this commit | 80/0/0/0/0 | 45/0/0/30/5 |

Time to finish, runs that all three finish (no carts, 37 runs): no guard 10.6 s, e5d57cc 17.7 s,
this commit 12.3 s; runs taking over 1.5x the no-guard time: 17 -> 1. With 1 cart (12 runs):
11.4 s, 14.4 s, 12.7 s.
