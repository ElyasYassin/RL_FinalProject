# policies/: every exported model

All models trained for this project, as ONNX plus a `.json` with the same name (algorithm, randomization, seed,
steps, commit, observation layout). Any of them can be loaded on the car: `python pi/push_to_pi.py
policies/<name>.onnx` (`pi/README.md`, "Load a new model"). `car_loop.py` gives with-speed models the wheel
speed from the hub and 72-slice models 72 slices.

Observation: 36 lidar slices of 10 deg (or 72 of 5 deg) / 3 m, then the speed if "speed", then the last 3
actions. Action: [steer, throttle] in [-1, 1].

## On the car

| model | what | status |
|---|---|---|
| `ppo_t25_room` | T25: T21 trained 3M more steps on room-like courses (clutter, gates) on the calibrated car, lr 3e-5, final | chosen 2026-12-07, not yet driven; `results/t25/README.md` |
| `ppo_t21_mix_cont` | T21: continued on the course mix train+narrow+hallway with carts and walkers, best, 2.2M steps | on the car since 2026-12-06 |
| `ppo_t26_guard` | T26: `ppo_t25_room` trained 3M more steps with the guard penalty (1.5), lr 3e-5, final | spare, not on the Pi: better in tight corridors (57 vs 48 %), slower out of the photo spot (21 vs 9 s); `results/t26/README.md` |

## All models

| model | from | randomization, courses | speed in obs | slices | steps (checkpoint) | train commit |
|---|---|---|---|---|---|---|
| `ppo_all_seed0` | T8 tier A (Elyas) | all | yes | 36 | 3.0M (best) | 9014a08 |
| `ppo_all_seed0_nospeed` | T8 tier A (Elyas) | all | no | 36 | 2.0M (best) | 9014a08 |
| `ppo_dynamics_seed0` | T8 tier A (Elyas) | dynamics | yes | 36 | 1.7M (best) | 9014a08 |
| `ppo_dynamics_seed0_nospeed` | T8 tier A (Elyas) | dynamics | no | 36 | 3.0M (best) | 9014a08 |
| `ppo_none_seed0_nospeed` | T8 tier A (Elyas) | none | no | 36 | 2.2M (best) | 9014a08 |
| `ppo_sensor_seed0_nospeed` | T8 tier A (Elyas) | sensor | no | 36 | 1.4M (best) | 9014a08 |
| `ppo_robust_seed1_nospeed` | T8 (Elyas) | robust (faults) | no | 36 | 3.0M (best) | 9543060 |
| `sac_all_seed0_nospeed` | T8 (Elyas) | all | no | 36 | 525k (best) | 9543060 |
| `sac_all_seed2_nospeed` | T8 (Elyas) | all | no | 36 | 375k (best) | 9543060 |
| `sac_none_seed1_nospeed` | T8 (Elyas) | none | no | 36 | 775k (best) | 4efc557 |
| `sac_sensor_seed0_nospeed` | T8 (Elyas) | sensor | no | 36 | 800k (best) | 9543060 |
| `sac_sensor_seed1_nospeed` | T8 (Elyas) | sensor | no | 36 | 925k (best) | 9543060 |
| `ppo_all_seed0_nospeed_carts_margin3cm` | T19 (Jason) | all, moving carts, 3 cm margin | no | 36 | 2.6M (best) | 5b670a6 |
| `ppo_sensor_seed0_nospeed_carts_margin3cm` | T19 (Jason) | sensor, moving carts, 3 cm margin | no | 36 | 2.6M (best) | 5b670a6 |
| `ppo_t21_mix_cont` | T21 (Jason) | all, train+narrow+hallway, carts and walkers | no | 36 | 2.2M (best) | 02c87ab |
| `ppo_all_seed0_margin3cm_real_train-narrow-tight` | T22 (Jason) | all, calibrated car, train+narrow+tight | yes | 36 | 2.3M (best) | f8e4ca0 |
| `ppo_all_seed0_margin3cm_b72_real_train-narrow-tight` | T22 (Jason) | same | yes | 72 | 2.2M (best) | f8e4ca0 |
| `ppo_all_seed1_margin3cm_b72_real_train-narrow-tight` | T22 (Jason) | same, seed 1 | yes | 72 | 3.0M (best) | f8e4ca0 |
| `ppo_t25_room` | T25 (Jason) | all, calibrated car, train+narrow+tight+clutter+gates; from T21, lr 3e-5 | no | 36 | 3.0M (final) | dff8669 |
| `ppo_all_seed0_nospeed_margin3cm_real_train-narrow-tight-clutter-gates_cont_lr0.0001` | T25 (Jason) | same, from T21, lr 1e-4 | no | 36 | 2.7M (best) | dff8669 |
| `ppo_all_seed0_nospeed_margin3cm_real_train-narrow-tight-clutter-gates_cont_lr0.0001_final` | T25 (Jason) | same, from T21, lr 1e-4 | no | 36 | 3.0M (final) | dff8669 |
| `ppo_all_seed0_nospeed_margin3cm_real_train-narrow-tight-clutter-gates` | T25 (Jason) | same, from scratch | no | 36 | 5.0M (best) | dff8669 |
| `ppo_t26_guard` | T26 (Jason) | all, calibrated car, train+narrow+tight+clutter+gates, guard penalty 1.5; from `ppo_t25_room`, lr 3e-5 | no | 36 | 3.0M (final) | 2a36690 |

How they compare: T8 in `results/car_candidates.md`, `results/summary_*.csv` and the `eval` field of their
`.json`; T19 in `results/t19/`; T21 in `results/t21/`; T22 in `results/t22/README.md`; T25 (with T8's
`ppo_all_seed0_nospeed` and T21 alongside) in `results/t25/README.md`; T26 in `results/t26/README.md`.
