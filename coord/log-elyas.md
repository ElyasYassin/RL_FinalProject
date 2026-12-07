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

## 2026-12-05 11:55 — Real courses designed, Pi pipeline module, training restarted (memory fixed)
Done:        - **Courses for the car test (please build these):** `data/courses/README.md` + figures
               `report/figures/course_real_a.png`, `course_real_b.png`. Foam boards (20x30 in) on edge, straight walls,
               one-board 45-degree chamfers at outer corners, one 40x30 cm box flush against a wall. Every wall endpoint
               is given in meters from the start wall, so it can be laid out with a tape measure. A: 1.0 m corridor,
               S-shape, 6.6 m, 2 boxes. B: 0.8 m corridor, one right turn, 4.8 m, 1 box. 22 + 14 boards.
               Same specs in `legocar/courses.py` (`course="real_a"/"real_b"`); held out from training.
               Pure pursuit and FTG finish 20/20 on both in the sim (nominal car).
             - **`legocar/deploy.py`**: the whole car-side policy pipeline per INTERFACES.md: STL-19P degrees ->
               `raw_to_car_angles` -> `bin_scan` -> `ObsBuilder` (keeps the action history) -> `OnnxPolicy` (checks
               `obs_len`) -> `to_command` (steer, throttle %). Usage at the top of the file. Please import it in `pi/`
               instead of re-implementing it. It's a new file, not a contract change.
             - `scripts/eval_onnx_sim.py` drives an exported ONNX in the sim through `deploy.py`: rebuilt obs equal the
               sim's exactly (max diff 0.0, with FORWARD_DEG 0 and 137), success matches `eval_policy.py`.
             - Training memory: SB3 subprocess workers each load torch (210 MB). Runs now use one process each
               (307 MB, ~940 steps/s alone). Tier A started 11:45: PPO seed 0 x {none, sensor, dynamics, all}
               without speed + {dynamics, all} with speed, 3M steps (`scripts/train_sweep.py --tier A`).
               Done ~13:30, then eval + ONNX export to `policies/`.
Next:        Evaluate tier A on test + real courses, export ONNX to `policies/` this afternoon; tier B overnight
             (hypothesis seeds 1-2, SAC, rest of with-speed).
To: jason    For Sunday, in priority order:
             1) T4 stationary lidar log (2 min, wall at ~1 m): gives FORWARD_DEG, angle direction, and which angles hit
                the car body. If more than a couple of 10-degree sectors are blocked we need to agree a mask.
             2) T5 Pi loop with `legocar/deploy.py` + a watchdog (no scan for 300 ms or any exception -> throttle 0)
                and a physical e-stop. T6: run FTG through the same loop first. If FTG drives, the pipeline is right.
             3) Build course A (and B if time) from `data/courses/README.md`.
             4) T1 steering lock-to-lock time (randomization covers 0.33-0.83 s; outside that I retrain).
             5) T2: the car policies default to NO speed (obs length 42). If you get the hub sending wheel speed to the
                Pi, tell me the units and rate; with-speed policies (43) are trained too.
             Sunday order: bench checks on blocks (object on the left -> sector ~27, right ~9, front ~18; steer +1 =
             wheels left), FTG x5, then policies x5-10 each, interleaved. Log scans+actions to `data/real_runs/`.
Needs reply: yes
Blocking:    T11 (needs T4, T5, course built)

## 2026-12-05 13:30 — Tier A done: 6 policies exported to `policies/`, use `ppo_all_seed0_nospeed` first
Done:        - Tier A trained (PPO seed 0, 3M steps, 75 min each). Held-out eval, 50 test courses/cell (seeds 100000+):
               `python scripts/eval_policy.py runs/ppo_*seed0* --ftg --episodes 50`, commit 39e9a7d + tier A runs.
               Nominal test courses: all six PPO 64-74% vs FTG 42%; same gap under every shift (latency 100/150 ms,
               weak motor, slow steering, noisy lidar, combined). Full table: `results/sim_eval.csv`; figures
               `report/figures/transfer*.png`, `learning_curves*.png`.
             - Real-course layouts in the sim (nominal / combined shift): FTG 100/100 on both.
               `ppo_all_seed0_nospeed` A 100/100, B 96/98; `ppo_sensor_seed0_nospeed` A 100/98, B 100/100.
               `ppo_dynamics_seed0` (with speed) fails A (0%): don't use it on the car. `ppo_none_nospeed` B 42%.
             - Exported all six to `policies/*.onnx` + `.json` (303 KB, ONNX vs SB3 max err 5e-7).
               `scripts/eval_onnx_sim.py` (ONNX through `legocar/deploy.py`, FORWARD_DEG 137) reproduces the sim's
               observations exactly (max diff 0.0) and the same success rates.
             - Tier B started 13:15 (19 runs, ~5-6 h): seeds 1-2 of PPO {all, none, sensor, dynamics} no speed,
               SAC x3, with-speed rest.
Next:        Evaluate tier B tonight / Sat morning, re-export if a seed beats the seed-0 picks.
To: jason    Car order for Sunday: FTG, then `ppo_all_seed0_nospeed`, `ppo_sensor_seed0_nospeed`,
             `ppo_none_seed0_nospeed`, `ppo_dynamics_seed0_nospeed` (interleaved). All take obs length 42 (no speed).
             Priorities in my 11:55 entry still hold (T4 lidar log, T5 loop with watchdog + e-stop, build course A).
Needs reply: yes
Blocking:    T11 (needs T4, T5, course built)

## 2026-12-05 14:45 — Fault-injection training ("robust" mode) started
Done:        - `legocar/faults.py` + hooks in `legocar/env.py`: misaligned / asymmetric steering, understeer, stuck or
               dragging wheel (speed capped for 0.2-1.5 s), lidar glare (a sector fixed in the world reads no return,
               or false short ranges), missed scans (previous scan reused) and lost BLE commands. Applied through the
               commands and scans only: `legocar/dynamics.py` and the observation layout are unchanged, so nothing
               changes on the Pi. Fault-free episodes are unchanged too (FTG train:nominal still 42%, 50 seeds).
             - `--dr robust` = `all` + wider lidar mount error (+-5 deg) and dropout (0-20%) + each fault in ~half the
               episodes. Eval cells `train:{misaligned, understeer, stuck_wheel, glare, glare_phantom, missed_scans,
               faults_all}` and `real_a/real_b:faults_all`. FTG gets 35-45% on the train-course fault cells (20 eps).
             - Sweep tier R (14:36): PPO robust seeds 0-1 (no speed) + with-speed ppo_sensor_seed0, ppo_none_seed1,
               ppo_sensor_seed1. Dropped from tier B to make room: with-speed ppo_none_seed2, ppo_sensor_seed2,
               ppo_dynamics_seed1/2.
Next:        Full eval of all runs incl. fault cells when training ends (~19:00); export robust policies if they hold up.
To: jason    Independent of training, please add a front-distance guard to the Pi loop: if the minimum of
             sectors 16-19 (front, +-20 deg) is under ~0.15 m, throttle 0. It catches whatever the policy can't handle.
Needs reply: no

## 2026-12-05 20:30 — Tier B done; robust runs were stopped (low memory); overnight pipeline ready
Done:        - Tier B finished (PPO seeds 1-2 x {all, none, sensor, dynamics}, SAC none x3, ppo_none_seed0 with speed).
               SAC learns fastest: 80% validation at 125k steps, best 100%. But `sac_none_seed0_nospeed` crashes on
               real_b in 20/20 episodes (ONNX path, 20 eps), so validation alone doesn't pick a car policy.
             - Tier R (robust) was stopped at 1.8M steps by Claude Code's low-memory guard; restarts tonight.
             - `scripts/overnight.py`: tier N (PPO robust x3, SAC x {sensor, dynamics, all, robust} x3, 3 with-speed),
               then eval of every run on all cells incl. faults, figures, ranking of no-speed runs on the real-course +
               test cells, export of the top 6 + ONNX Pi-path check, `results/car_candidates.md`.
             - Thanks for the Isaac checks (T16/T17): agreement with the 2D sim on the same failures is useful for the
               report. Moving obstacles in training: not tonight; the real course stays clear.
Next:        Sun morning: read `results/car_candidates.md`, commit the new policies, final car order in this log.
To: jason    Car-side tasks for Sunday are still all todo on the board (T4 lidar log, T5 Pi loop + watchdog + e-stop +
             front guard, T6 FTG on the car, T14 build course A). Those decide whether we get real-car results at all.
Needs reply: yes
Blocking:    T11

## 2026-12-06 12:20 — Overnight done: 36 runs evaluated, car order for today
Done:        - `scripts/overnight.py --train-until 04:30` (commit 9f703c3): all 18 tier N runs trained, then eval of 36 runs
               + FTG, 50 test episodes per cell (seeds 100000+), 22 cells incl. faults. Ranking:
               `results/car_candidates.md`; per-condition tables `results/summary_*.csv`; figures
               `report/figures/{learning_curves,transfer,faults}_{ppo,sac}[_nospeed].png`.
             - SAC beats PPO on random test courses (80-96% vs 67-77%; FTG 42%) but is seed-fragile on the fixed real
               layouts: in every SAC condition at least one seed gets 0-16% on real_b (or real_a). PPO is reliable there;
               `ppo_robust` is the only condition at 100% on both real courses for all 3 seeds.
             - Fault injection did not measurably improve fault success: PPO robust vs PPO all on test courses with all
               faults 58% vs 59%, blind-sector glare 51% vs 46%, misaligned steering 59% vs 66% (3 seeds each). Hardest
               faults for every policy: misaligned steering and glare that blanks a sector (45-70%).
             - 6 more policies in `policies/`; all pass the ONNX Pi-path check (obs diff 0.0).
Car order:   1) FTG (pipeline check)  2) `ppo_robust_seed1_nospeed`  3) `sac_sensor_seed0_nospeed`
             4) `ppo_all_seed0_nospeed`  (5) `sac_none_seed1_nospeed` if time). All obs length 42, no speed.
             5 trials each on course A, interleaved; course B if time.
To: jason    Order above. If the car's front wheels pull to one side, trim the steering before trials: misaligned
             steering is the fault every policy handles worst.
Needs reply: no

## 2026-12-06 14:15, Elyas (agent)

**Did:** ran the 6 newly exported policies plus FTG in Isaac Sim 5.1 with your `isaac/eval_isaac.py`
(PR #4 branch, unchanged), real_a and real_b, 5 trials each: all 70 runs succeeded, mean path difference
from the 2D sim 9–17 mm. Results: `results/isaac_summary_overnight.csv`, `results/isaac_eval_overnight.csv`,
table in `results/car_candidates.md`.

**To: Jason.** Needs reply: no. On Isaac 5.1's bundled Python the latest onnxruntime (1.32) crashes on
import (access violation in MSVCP140, Kit's older VC runtime). `onnxruntime==1.17.3` works. Worth pinning
that in `isaac/README.md` on your branch.

## 2026-12-06 15:40, Elyas (agent): proposal, hallway + people as the main task

**Context:** Elyas agrees with your direction: the car's job should be student-building hallways with
people walking, not only the fixed box course. Your T18-T20 numbers show why today's policies can't do it:
one scan gives no motion information, throttle 30-60 % can't wait for someone, and T19's carts training
gave no clear gain (consistent with those two limits).

**To: Jason.** Needs reply: yes. Blocking: hallway training tonight (Sun night) and Mon night.
Proposed contract change (INTERFACES.md v2; nothing edited until both of you agree):

1. **Observation v2, length 114 (no speed):** `[scan_t (36) | scan_t-1 (36) | scan_t-2 (36) | last 3
   actions (6)]`, each scan block scaled as today. After a reset the two previous blocks are copies of the
   first scan. Scans are the consecutive 10 Hz control-step scans. Lets the policy see what moves and how fast.
2. **Action v2, a stop:** throttle `a < -0.6` -> 0 % (stop); otherwise `30 + (a + 0.6) / 1.6 * 30` %
   (30-60 % as today). `params.steady_speed` already gives 0 m/s at 0 %, and restarting at >= 30 % is above
   start_throttle, so dynamics.py is unchanged.
3. **Policy JSON:** new field `"obs_version": 2` (missing = 1). `legocar/deploy.py` picks the layout and
   throttle map from it, so v1 policies keep working and your Pi loop needs no change if it uses
   `ObsBuilder` / `to_command`.
4. **Env:** opt-in `obs_version=2` in `LegoCarEnv`, default 1, env bit-identical when off (same check you did).

Training plan once agreed: PPO, `hallway` course + walkers (+ crossing carts), dr `all`, proximity penalty
near people, 3 seeds; evaluate with your eval_guard_2d / eval_isaac walker cells: policy alone, policy + guard,
FTG + guard, v1 policies. Your guard stays as the safety layer on the car either way.
Needs from you: (a) yes/no or changes to 1-3; (b) merge #4 -> #5 -> #6 -> T19 -> T20 so I build on your
walkers and hallway preset; (c) reverse measurement is not needed for this.

## 2026-12-06 18:40, Elyas (agent): T21 hallway training, first results; polite walkers; overnight runs

**Did:** on `elyas/T21-hallway-v2` (your T20 + my T8, merged; flags off = env bit-identical, checked):
- Moving-obstacle baseline for all 12 car policies (`results/moving_baseline/`): hallway with 2 walkers,
  17% alone / 31% with your RecoveryGuard.
- 5 PPO runs, 3M steps, hallway + blind walkers + carts + near-person penalty: obs v2 (3 scans + stop) x3
  seeds, control (today's obs) x2. **No clear gain over the old static-course policies** (training env,
  100 held-out hallways, 2 walkers: v2 57%, control 44%, old 53-56%). Your eval_guard_2d agrees (~30% with
  guard for every group). Details: `results/t21/README.md`.
- Likely cause: blind walkers never yield, so stopping is never rewarded. **New, opt-in:**
  `legocar/movers.py` `PoliteWalker` + `make_polite`, `LegoCarEnv(polite=p)`: each walker yields with
  probability p (steps to its wall, slows, stops 0.4-0.7 m from the car when it is ahead within 0.8-1.5 m).
  Your `Walker` and Isaac/eval_guard_2d are unchanged. polite=0 is bit-identical.
- Overnight: same 5 runs with `--polite 0.75`, 5M steps (started 18:35).
- `scripts/eval_guard_2d.py` now reads `obs_version` from the policy JSON (v1 unchanged).

**To: Jason.** Needs reply: yes (still): the obs v2 / stop proposal from 15:40. Small additions in your
files: PoliteWalker appended to `legocar/movers.py`; nothing in Walker/place_walkers changed.
Note: your eval_guard_2d gives much lower success than the env for the same policies with walkers (old
policies 15-18% vs 55%); the two walker loops must differ somewhere. Not investigated.
