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
| T8 | Training runs: PPO × {none, sensor, dynamics} × 3 seeds; SAC × none × 3 seeds | Elyas | doing | | Tier A done (6 runs, 64-74% vs FTG 42%); tier B (19 runs) running since 13:15 Sat | Sat Dec 5 |
| T9 | Held-out sim evaluation, nominal and shifted parameters | Elyas | doing | `elyas/T8-results` | Tier A evaluated (results/sim_eval.csv); tier B pending | Fallback transfer result |
| T10 | Export policies to `policies/` in the agreed format | Elyas | doing | `elyas/T8-results` | 6 tier-A policies in policies/; ONNX sim check passes | Format in INTERFACES.md |
| T11 | Real-car test day: 1–2 courses, 5–10 trials per policy plus FTG | both | todo | | Sun Dec 6 |
| T12 | Report, demo video, slides | both | todo | | Mon–Tue Dec 7–8 |
| T13 | Design real-car courses A and B (build sheet) | Elyas | done | `0892e83` | `data/courses/README.md` |
| T14 | Build courses A and B on the tile floor | Jason *(proposed)* | todo | | From the build sheet; before Sunday |
| T15 | Car-side pipeline module + sim check of the ONNX path | Elyas | done | `8bd1d9b` | `legocar/deploy.py`, `scripts/eval_onnx_sim.py`; T5 should import it |
| D1 | 2D simulator calibrated to measurements | Elyas | done | `df11d66` | |
| D2 | Isaac Sim car model, exported assets, drive demo | Elyas | done | `df11d66` | |
| D3 | Follow-the-Gap baseline in the 2D sim | Elyas | done | `df11d66` | 100% empty, 35% with boxes, 25% narrow |
