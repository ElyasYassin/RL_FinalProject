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
