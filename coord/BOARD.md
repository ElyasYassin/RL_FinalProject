# Task board

Status: `todo` · `doing` · `review` (PR open) · `done` · `blocked`.
Claim a task by setting the owner and `doing`, then push right away (see AGENTS.md).
Owners marked *(proposed)* haven't been confirmed yet; the person can accept or swap.

| ID | Task | Owner | Status | Branch / PR | Notes |
|---|---|---|---|---|---|
| T1 | Measure steering lock-to-lock time (video or steering-motor encoder) | Jason | done | `jason/T5-pi-loop`, `data/hub_bench/` | Lock to lock 0.36 s (steer_rate ~5.6/s); proposed to Elyas, params.py unchanged until agreed |
| T2 | Can the Pi read wheel speed from the hub while driving? | Jason | done | `jason/T5-pi-loop` | Yes: rear + front motor deg/s at ~19 Hz from `pi/hub_program.py`; units in log-jason 2026-12-06 |
| T3 | Confirm lidar side offset (photos say about 0, checklist says 85 mm) and front/rear overhang | Jason *(proposed)* | todo | | |
| T4 | 2-min stationary lidar log facing a wall at about 1 m | Jason | done | `1438696` (PR #9), `data/lidar_forward/` | Forward = raw 0, clockwise; car part seen at raw 126-140; dropout 0.02-0.43 %. The 2-min log at 1 m was not taken |
| T5 | Pi inference script: scan → `legocar.obs.bin_scan` → policy → BLE command at 10 Hz | Jason | done | PR #9 (`jason/T5-pi-loop`, stacked on #6) — merged into main 2026-12-07 | Loop, hub program and rack tests done; forward angle set (T4); car not driven yet |
| T6 | Run `legocar/ftg.py` on the real car (baseline) | Jason *(proposed)* | todo | | Same code as the sim baseline |
| T7 | PPO/SAC training script (Stable-Baselines3) | Elyas | review | `elyas/T7-train` | Supports 43 (speed) and 42 (`--no-speed`). Pilot PPO: 57–67% val success at 1M steps |
| T8 | Training runs: PPO × {none, sensor, dynamics} × 3 seeds; SAC × none × 3 seeds | Elyas | review | | done: 36 runs (PPO x 5 conditions x 3 seeds, SAC x 5 x 3, with-speed) |  Sat Dec 5 |
| T9 | Held-out sim evaluation, nominal and shifted parameters | Elyas | done | `elyas/T8-results` — merged into main 2026-12-07 | done: results/car_candidates.md, summary_*.csv, figures | Fallback transfer result |
| T10 | Export policies to `policies/` in the agreed format | Elyas | done | `elyas/T8-results` — merged into main 2026-12-07 | done: 12 policies in policies/; ONNX Pi-path check passes | Format in INTERFACES.md |
| T11 | Real-car test day: 1–2 courses, 5–10 trials per policy plus FTG | both | todo | | Sun Dec 6 |
| T12 | Report, demo video, slides | both | todo | | Mon–Tue Dec 7–8 |
| T13 | Design real-car courses A and B (build sheet) | Elyas | done | `0892e83` | `data/courses/README.md` |
| T14 | Build courses A and B on the tile floor | Jason *(proposed)* | todo | | From the build sheet; before Sunday |
| T15 | Car-side pipeline module + sim check of the ONNX path | Elyas | done | `8bd1d9b` | `legocar/deploy.py`, `scripts/eval_onnx_sim.py`; T5 should import it |
| T18 | Front guard: slow down / stop when something is in the car's path (safety layer after the policy, for the Pi loop T5; tested in Isaac with moving carts) | Jason | done | `jason/T18-front-guard` — merged into main 2026-12-07 | Policy and action mapping unchanged (DECISIONS #4) |
| T19 | Retrain PPO with moving carts in the 2D env (opt-in env flag, defaults unchanged; obs/action unchanged), then test in Isaac | Jason | done | `jason/T19-train-movers`, PR #7 — merged into main 2026-12-07 | Touches `legocar/env.py` and `scripts/train_policy.py` behind flags; Elyas told in log |
| T20 | Hallway walkers: carts that walk back and forth along the corridor like a person (2D env opt-in + Isaac `--walkers`, `--course hallway`) | Jason | done | `jason/T20-walkers` (stacked on T19), PR #8 — merged into main 2026-12-07 | Training env defaults unchanged |
| T21 | Keep training PPO with walking carts added (2D env walkers 0-2, plus crossing carts 0-2 and the 3 cm margin): fine-tune of the T19 model and a fresh run | Jason | done | PR #10 (`jason/T21-train-walkers`, stacked on #8) — merged into main 2026-12-07 | Round 2 course-mix model best (on the Pi as ppo_t21_mix_cont.onnx); round 3 no gain. `results/t21/README.md` |
| T22 | Train on a sim set to the car's measurements: 72 lidar slices of 5 deg, speed input, narrower corridors (0.55-0.75 m), measured speed curve, steering rate and loop delay | Jason | done | `jason/T22-fine-lidar` (a9d8047) | No gain: from scratch (72 or 36 slices) and continued from T21 both below T21; 72-slice proposal withdrawn. `results/t22/README.md` |
| T23 | Pi start-up service: at boot connect to the hub and wait; the hub button starts and stops a drive with the current model; one command on the PC copies a model to the Pi | Jason | done | `jason/T5-pi-loop` (96db70f, b0455eb) | Installed on the Pi with the T21 model; used with the hub button 2026-12-06 |
| T24 | Car guard and recovery tuned on the real car (REAL_CAR thresholds, back-up options, turn-around fixes) from drive logs and scans | Jason | doing | `jason/T5-pi-loop` (6aca951, 25676e1, a961d92) | REAL_CAR thresholds kept; the 7819da9 back-up options were worse on the car (Jason) and are reverted in a961d92 (kept as opt-in REAL_CAR_RECOVERY). a961d92 not on the Pi yet: the next push_to_pi.py copies it. GuardConfig defaults unchanged |
| T25 | Train for the room: new course presets `clutter` (small objects in the open) and `gates` (walls across with one 0.32-0.5 m opening), calibrated car; continue T21 at a lower learning rate, and a longer fresh run | Jason | done | `jason/T25-room-courses` (dff8669, 4f92cec), PR #11 — merged into main 2026-12-07 | Held-out: continued models = T21 (75 % mean), scratch worse. With the guard in room scenes lr 3e-5 final needs far fewer stops; on `jason/T5-pi-loop` as `policies/ppo_t25_room.onnx` (0dbc48e), not yet driven. `results/t25/README.md` |
| T26 | Keep training without the car: guard-aware training (reward penalty when the commanded arc's free path is under the guard's slow distance, as RecoveryGuard REAL_CAR sees it), reward-normalization warm-up when continuing a model; continue ppo_t25_room; score on held-out courses and room scenes (gap, photo spot) | Jason | review | PR #12 (`jason/T26-guard-aware`) | 11 runs x 3M from ppo_t25_room; none beats it in the room scenes, held-out within +-2 (results/t26/README.md). Spare: policies/ppo_t26_guard.onnx. Env option opt-in, defaults unchanged |
| T27 | Live map on the Pi while driving (lidar + odometry occupancy grid, low priority process, PNG per drive) | Jason | todo | `jason/T27-live-map-parked` (9dc75b4), no PR | Parked at Jason's request 2026-12-07: built and tested in the 2D sim, not on main or the Pi |
| D1 | 2D simulator calibrated to measurements | Elyas | done | `df11d66` | |
| D2 | Isaac Sim car model, exported assets, drive demo | Elyas | done | `df11d66` | |
| D3 | Follow-the-Gap baseline in the 2D sim | Elyas | done | `df11d66` | 100% empty, 35% with boxes, 25% narrow |
| T16 | Isaac Sim on Jason's PC (6.2 pip): exported ONNX policies in Isaac on real_a/real_b, live --gui, lab-room renders | Jason | done | `jason/T16-isaac-policy` — merged into main 2026-12-07 | 7 controllers x 2 courses x 5 trials: same failures as 2D (results/isaac_summary.csv). Next: moving obstacles (T17) |
| T17 | Moving obstacles in Isaac (stress test of trained policies; Isaac only, training unchanged) | Jason | done | `jason/T17-moving-obstacles` (stacked on T16) — merged into main 2026-12-07 | 1 cart at 0.15 m/s on real_a/real_b: FTG 1/5, 0/5; tier-A policies 1-3/5 (results/isaac_summary_movers1_v0.15.csv). Also floor textures, `--course tight`, variety_loop.py |
