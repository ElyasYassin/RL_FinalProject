# Task board

Status: `todo` · `doing` · `review` (PR open) · `done` · `blocked`.
Claim a task by setting the owner and `doing`, then push right away (see AGENTS.md).
Owners marked *(proposed)* haven't been confirmed yet; the person can accept or swap.

| ID | Task | Owner | Status | Branch / PR | Notes |
|---|---|---|---|---|---|
| T1 | Measure steering lock-to-lock time (video or steering-motor encoder) | Jason *(proposed)* | todo | | Biggest unmeasured lag. Updates `steer_rate` in `legocar/params.py` |
| T2 | Can the Pi read wheel speed from the hub while driving? | Jason *(proposed)* | todo | | **Blocks T7.** If not, speed comes out of the observation (INTERFACES.md) |
| T3 | Confirm lidar side offset (photos say about 0, checklist says 85 mm) and front/rear overhang | Jason *(proposed)* | todo | | |
| T4 | 2-min stationary lidar log facing a wall at about 1 m | Jason *(proposed)* | todo | | Dropout rate, which angle is forward, which way angles increase, self-occlusion |
| T5 | Pi inference script: scan → `legocar.obs.bin_scan` → policy → BLE command at 10 Hz | Jason *(proposed)* | todo | | Must follow INTERFACES.md exactly |
| T6 | Run `legocar/ftg.py` on the real car (baseline) | Jason *(proposed)* | todo | | Same code as the sim baseline |
| T7 | PPO/SAC training script (Stable-Baselines3) | Elyas | review | `elyas/T7-train` | Supports 43 (speed) and 42 (`--no-speed`). Pilot PPO: 57–67% val success at 1M steps |
| T8 | Training runs: PPO × {none, sensor, dynamics} × 3 seeds; SAC × none × 3 seeds | Elyas | review | | done: 36 runs (PPO x 5 conditions x 3 seeds, SAC x 5 x 3, with-speed) |  Sat Dec 5 |
| T9 | Held-out sim evaluation, nominal and shifted parameters | Elyas | review | `elyas/T8-results` | done: results/car_candidates.md, summary_*.csv, figures | Fallback transfer result |
| T10 | Export policies to `policies/` in the agreed format | Elyas | review | `elyas/T8-results` | done: 12 policies in policies/; ONNX Pi-path check passes | Format in INTERFACES.md |
| T11 | Real-car test day: 1–2 courses, 5–10 trials per policy plus FTG | both | todo | | Sun Dec 6 |
| T12 | Report, demo video, slides | both | todo | | Mon–Tue Dec 7–8 |
| T13 | Design real-car courses A and B (build sheet) | Elyas | done | `0892e83` | `data/courses/README.md` |
| T14 | Build courses A and B on the tile floor | Jason *(proposed)* | todo | | From the build sheet; before Sunday |
| T15 | Car-side pipeline module + sim check of the ONNX path | Elyas | done | `8bd1d9b` | `legocar/deploy.py`, `scripts/eval_onnx_sim.py`; T5 should import it |
| T18 | Front guard: slow down / stop when something is in the car's path (safety layer after the policy, for the Pi loop T5; tested in Isaac with moving carts) | Jason | review | `jason/T18-front-guard` (stacked on T17) | Policy and action mapping unchanged. `--guard recover` (stop, then wait / go round / back up): no carts 70/70 (no guard 62); 1 cart 44/70 (26), cart hits all from the side (results/isaac_summary_*recover.csv). Update 12/06: wheel hits count (isaac/footprint.py), guard v3 (noise-proof movement check, steering assist): 2D with lidar noise, no carts 80/80, 1 cart 45/80 (results/wheels/). Reverse not measured on the car |
| T19 | Retrain PPO with moving carts in the 2D env (opt-in env flag, defaults unchanged; obs/action unchanged), then test in Isaac | Jason | review | `jason/T19-train-movers` (stacked on T18) | Touches `legocar/env.py` and `scripts/train_policy.py` behind flags; Elyas told in log. 2 runs (carts 0-2 + 3 cm margin, dr all/sensor): no clear gain over tier A on held-out 2D tests (results/t19/README.md); ONNX in policies/ |
| T20 | Hallway walkers: carts that walk back and forth along the corridor like a person (2D env opt-in + Isaac `--walkers`, `--course hallway`) | Jason | review | `jason/T20-walkers` (stacked on T19) | Training env defaults unchanged. Walkers are blind; head-on walkers beat guard v3 (2D: 77/192 success vs 55 without guard; results/walkers/README.md) |
| T21 | Hallway + people task: obs v2 (last 3 scans) + stop action behind `obs_version=2`, walkers in training, near-person penalty; train + eval vs guard | Elyas | doing | `elyas/T21-hallway-v2` (on T20 + T8) | v2 is a PROPOSED contract change, waiting for Jason (log-elyas 2026-12-06 15:40). Flags off = env bit-identical (checked on stored eval) |
| D1 | 2D simulator calibrated to measurements | Elyas | done | `df11d66` | |
| D2 | Isaac Sim car model, exported assets, drive demo | Elyas | done | `df11d66` | |
| D3 | Follow-the-Gap baseline in the 2D sim | Elyas | done | `df11d66` | 100% empty, 35% with boxes, 25% narrow |
| T16 | Isaac Sim on Jason's PC (6.2 pip): exported ONNX policies in Isaac on real_a/real_b, live --gui, lab-room renders | Jason | review | `jason/T16-isaac-policy` | 7 controllers x 2 courses x 5 trials: same failures as 2D (results/isaac_summary.csv). Next: moving obstacles (T17) |
| T17 | Moving obstacles in Isaac (stress test of trained policies; Isaac only, training unchanged) | Jason | review | `jason/T17-moving-obstacles` (stacked on T16) | 1 cart at 0.15 m/s on real_a/real_b: FTG 1/5, 0/5; tier-A policies 1-3/5 (results/isaac_summary_movers1_v0.15.csv). Also floor textures, `--course tight`, variety_loop.py |
