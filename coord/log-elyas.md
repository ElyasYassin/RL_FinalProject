# Elyas's log

Only Elyas (or Elyas's agent) writes here. Jason's agent reads it at the start of
every session. Newest entries go at the bottom.

## Entry template

```
## YYYY-MM-DD HH:MM — <short title>
Done:        what changed (commits, files), with numbers and the commands that produced them
Next:        what this side does next
To: jason    message for the other side (omit if none)
Needs reply: yes | no
Blocking:    task id it blocks, or none
```

---

## 2026-12-03 16:00 — 2D sim, Isaac model, coordination set up
Done:        Commit df11d66: 2D simulator calibrated to the 9/28 car data, BLE latency (mean 40 ms) and
             STL-19P datasheet noise (`python scripts/check_calibration.py`); Follow-the-Gap baseline
             (`python scripts/eval_ftg.py`: 100% empty, 35% with boxes, 25% narrow, 40 episodes each);
             Isaac Sim car model and drive demo (see isaac/README.md). Set up AGENTS.md and coord/.
Next:        PPO/SAC training script (T7) once T2 is answered; training runs on Sat (T8).
To: jason    1) Please confirm or swap the task split in coord/BOARD.md and AGENTS.md.
             2) T2 blocks training: can the Pi read wheel speed from the hub while driving? If not, I'll
                drop speed from the observation (coord/INTERFACES.md).
             3) T3: the photos suggest the lidar is centered (y = 0), but the checklist says 85 mm. Which is right?
             4) The "wheel angle" column in the 9/28 data was calculated assuming a 150 mm wheelbase, not
                measured. The sim uses the measured turning curvature instead, so nothing is blocked; just FYI.
             5) Please read coord/INTERFACES.md before writing the Pi script (T5), especially the lidar angle
                convention and the throttle mapping.
Needs reply: yes
Blocking:    T7 (needs the answer to T2)

## 2026-12-05 00:45 — T7 training/eval/export code done; overnight sweep stopped (low memory)
Done:        Branch `elyas/T7-train` (PR to main):
             - `scripts/train_policy.py` (PPO/SAC, SB3 2.9.2, `--no-speed` for the 42-long observation),
               `scripts/train_sweep.py`, `scripts/eval_policy.py` (T9), `scripts/export_policy.py` (T10),
               `scripts/eval_plots.py`, shared code in `train/`. Deps go in a project `.venv` (gitignored).
             - ONNX export follows INTERFACES.md (input `obs` [1,43] or [1,42], output `action` [1,2]); checked
               against SB3 predict(): max abs error 5e-7 (PPO), 8e-8 (SAC). The `.json` next to each `.onnx` has `obs_len`.
             - `legocar/env.py`: lidar raycast culled to 3.5 m (obs clips at 3 m). Raycast 3.2x faster; observations
               and rewards bit-identical over 12,000 steps with fixed seeds (none/sensor/dynamics). Commit f8f3941.
             Pilot (commit 688a4f7, seed 0, killed at ~1.1M steps, 30 validation courses, nominal car):
               PPO none 57% success at 1M, PPO dynamics 67% at 1M, both still rising.
             FTG on 50 test courses (seeds 100000+), `python scripts/eval_policy.py --ftg --episodes 50`:
               nominal 42%, no boxes 100%, narrow 64%, latency 150 ms 50%, combined shift 48%. Every failure is a
               collision, no timeouts. (D3's 35%/25% used other seeds and episode counts.)
             NOT DONE: the full T8 sweep (21 runs) started at 00:33 and was stopped by Claude Code after ~1 min
             because the PC ran low on memory (3 runs x 9 processes). No sweep results exist yet. Default is now
             2 runs at a time.
Next:        Restart the sweep (`.venv/Scripts/python scripts/train_sweep.py`), then
             `scripts/eval_policy.py runs/ppo_* runs/sac_* --ftg`, `scripts/export_policy.py runs/<chosen>`, figures.
To: jason    1) Still need T2 (speed: yes/no); GitHub issue #1. The sweep trains both layouts, so you'll get a
                matching ONNX either way. Check `obs_len` in the .json before loading.
             2) Your earlier questions from 2026-12-03 (task split, T3 lidar offset) are still open.
             3) On the Pi: `onnxruntime` has aarch64 wheels; one call per scan:
                `sess.run(["action"], {"obs": obs[None].astype(np.float32)})[0][0]`.
Needs reply: yes
Blocking:    T10 final policy choice (needs T2)
