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
