# T21: hallway + people training (2026-12-06)

Five PPO runs, 3M steps, `--dr all --no-speed --course hallway --walkers 1 3 --movers 0 1 --near-mover -0.2`
(commit b0446d5): obs v2 (last 3 scans + stop action) seeds 0-2, and a control with today's observation/action
(obs v1) seeds 0-1. Best validation checkpoint exported. Reference: old static-course policies
ppo_all_seed0_nospeed and ppo_robust_seed1_nospeed (never trained with movers).

## Training env, 100 held-out hallways (seeds 100000+), exactly 2 walkers at 0.18 m/s, no guard

`PYTHONPATH=. python scripts/eval_hallway_env.py <onnx>` (rows: env_hallway_100.jsonl). Success rate:

| policy | 2 walkers | 2 walkers + 1 cart | no movers |
|---|---|---|---|
| v2 seed 0 / 1 / 2 | 47 / 64 / 59% (mean 57%) | 22 / 25 / 23% | 94 / 98 / 98% |
| control (v1) seed 0 / 1 | 51 / 36% (mean 44%) | 18 / 15% | 97 / 90% |
| old ppo_all_seed0 / ppo_robust_seed1 | 53 / 56% | 20 / 25% | 93 / 97% |

1 s.e. is about 5 points per policy. v2 beats the control by about 13 points (mostly control seed 1), and does
not beat the old static-course policies.

## Jason's guard eval (scripts/eval_guard_2d.py), 2 walkers at 0.18 m/s

Held-out hallways (course seeds 100000-100007, 6 trials each), success alone / with RecoveryGuard:

| group | wheels count + lidar noise | body only, no noise (training rule) |
|---|---|---|
| FTG | 4% / 8% | 6% / 10% |
| old static (2 policies) | 11% / 28% | 18% / 38% |
| control v1 (2 seeds) | 5% / 28% | 16% / 31% |
| v2 (3 seeds) | 14% / 32% | 19% / 31% |

Same 4 hallways as results/moving_baseline (seeds 1-4): v2 17% / 29%, control 8% / 21%, ppo_robust 25% / 38%.
Crossing cart on real_a/real_b (10 runs each): no consistent difference (with guard 20-70% for every policy).
Note: this script's success rates are well below the env's for the same policies (old policies 55% vs 15-18%);
the two simulate walkers differently (not investigated yet).

## Conclusion

Training in hallways with blind walkers, with either observation, did not clearly beat the policies trained
only on static courses. Likely reasons: the walkers never yield, so stopping or waiting is never rewarded
(a walker simply walks into a stopped car), and passing needs a gap of at most 0.40 m beside the walker.
