# Moving-obstacle baseline: today's car policies (T21, 2026-12-06)

All 12 no-speed policies in `policies/` (tier A + overnight) and Follow-the-Gap, none of them trained with
anything moving, in Jason's 2D guard eval (`scripts/eval_guard_2d.py`, code b0446d5). Isaac wheel colliders
count as touching, datasheet lidar noise. Guard off (`none`) and Jason's `RecoveryGuard` (`recover`).

```
python scripts/eval_guard_2d.py --policies policies/*_nospeed.onnx --movers 1 --isaac-wheels --lidar-noise --modes none recover
python scripts/eval_guard_2d.py --policies policies/*_nospeed.onnx --courses hallway --course-seed {1,2,3,4} \
    --walkers 2 --walker-speed 0.18 --trials 6 --isaac-wheels --lidar-noise --modes none recover
```

| Test | runs | success, policy alone | success, with guard |
|---|---|---|---|
| 1 crossing cart (0.15 m/s), real_a + real_b, 5 trials | 110 | 23 (21%) | 56 (51%) |
| hallway, 2 walkers (0.18 m/s), 4 hallways x 6 trials | 264 | 45 (17%) | 81 (31%) |

Hallway, per controller (24 runs each), alone / with guard: FTG 0 / 1; best policies 6 / 9
(ppo_robust_seed1, sac_all_seed0); every policy 3-6 alone, 6-9 with the guard. Hallway failures: 245 a walker
walked into the car, 144 the car drove into a walker, 12 walls. Walkers are blind (they don't stop for the car).

This is the baseline for the T21 hallway training (obs v2 with 3 scans + stop action vs. the same env with
today's observation).
