# First real-car runs, 2026-12-06 (car on the floor, Pi on Wi-Fi, hub program pi/hub_program.py)

All with `forward_deg 0` (data/lidar_forward/), policy `policies/ppo_all_seed0_nospeed.onnx`, guard `recover`.
Jason placed the car and watched; the agent started each run over SSH. Logs are `car_loop.py` output:
`log` rows with the columns in `cols` (time, raw action, command sent, guard state, path distance, hub
telemetry, and from run 3 on the stall flag and odometry), `scan_*` the raw lidar scans; the `.json` has
the settings and counts.

| File | Floor | Command | What happened |
|---|---|---|---|
| `20261206_scan_before_run1.npz` | hard floor | `pi/lidar_dump.py` (2 s) | scan at the start of run 1: a gap about 0.85 m wide, 2.7 m long |
| `..._190523_...` (run 1) | hard floor | `car_loop.py --seconds 8 --max-throttle 45 --save-scans` | 1.72 m down the gap, weaving gently; go 77, assist 5; no contact |
| `..._190652_...` (run 2) | hard floor | `car_loop.py --seconds 15 --max-throttle 45 --save-scans` | into the corner at the end: slowed, stopped at 13 cm, backed up twice. At 12.6 s it ran into something below the lidar's scan plane (wheels 255 -> 0 deg/s in 0.2 s at 30 % power, 22 cm free in the scan) and pushed for 2 s until the run ended. No stall check then. |
| `floor_speed_20261206_192056.npz` | thick carpet | `pi/floor_speed.py --powers 30,45,60,80 --dist 0.7` | straight runs, see below |
| `..._192123_...` (run 3) | thick carpet | `car_loop.py --seconds 20 --save-scans` (no cap, stall check on) | 2.49 m down a corridor at up to 0.34 m/s, then into a narrow passage: wait/around/back-up, no contact, no stall |
| `..._193224_...` (long run 1) | thick carpet | `car_loop.py --seconds 600 --save-scans` with pi/turnaround.py (first version); stopped with SIGTERM at 518 s | 48 m of wheel travel (30.5 m forward) inside a pocket about 2.3 x 1.3 m: 16 dead ends, 14 clean turn-arounds (150-223 deg, ~13 s each). From 392 s: 4 stalls (front, front, rear) left phantom points at both bumpers, a turn gave up, the next found both ways blocked and swung the steering to and fro at power 0 for 30 s until stopped. Fixed after (hold still, end the run after 2 failed turns). `_console.txt` is the printed log; the npz has no scans (20 MB). |

Floor speed on thick carpet (ground speed = slope of the lidar distance to what is ahead in the car's lane;
wheel speed = rear motor deg/s / 1.58 / 360 * pi * 0.081; steady part from 0.6 s after the command):

| power | ground m/s | wheel m/s | rear deg/s | sim (`params.py`: 0.0102 u - 0.094) |
|---|---|---|---|---|
| 30 % | 0.170 | 0.174 | 390 | 0.212 |
| 45 % | 0.261 | 0.259 | 580 | 0.365 |
| 60 % | 0.343 | 0.342 | 765 | 0.518 |
| 80 % | 0.428 | 0.428 | 956 | 0.722 |

Ground and wheel speed agree within 2 %: no slip, and the gear ratio and wheel diameter in pi/hub.py hold.
Linear fit over 30-60 %: v = 0.00577 u - 0.002 m/s (3 mm/s max error). Heading drift with the steering
at 0: under 1.5 deg per 0.7 m. One run per power, battery about 7.9 V. On the hard floor (runs 1-2,
while steering) 45 % gave 485-545 deg/s, about 0.22-0.24 m/s. Time to 90 % of the speed: 0.4-0.8 s
(sampled only at lidar scans, 0.1 s apart, so rough).

## Start-up service drive, T21 policy (2026-12-06 21:15)

`20261206_211513_ppo_t21_mix_cont_recover.{npz,json}`: the first drive started from the hub button (T23
service, `car_loop.py --wait-button --guard recover`, policy `ppo_t21_mix_cont`), carpet, a cluttered room,
117 s, 12.7 m of wheel travel. Same columns as the runs above (no scans). Guard thresholds were the
GuardConfig defaults (slow 0.45 m, stop 0.15 m, way through 0.40 m) and the turn-around rule
10 s / 0.35 m / 60 %. The user found the car far too careful; from the log:

- The policy drove 167 of 1172 steps (14 %); turn-arounds took 565 (48 %); the rest the guard slowed,
  stopped, backed up or drove round. The policy asked for 49 % throttle on average outside turn-arounds,
  the car got 21 %.
- Free path along the policy's arc (outside turn-arounds): median 0.24 m, so the 0.45 m slow zone held
  most of the time.
- 4 turn-arounds: two started by the no-progress rule while the guard was slowing ("slow"), two after
  "stuck"; the last two could not finish (blocked), so the drive ended "stuck, needs help".

Changed afterwards (pi/car_loop.py defaults = legocar/guard.py REAL_CAR, pi/turnaround.py): slow 0.22 m,
stop 0.10 m, resume 0.15 m, way through 0.25 m; turn-around rule 15 s / 0.30 m / 70 %, and a turn-around
finishes only with 0.40 m free ahead (exit_m, no longer the guard's way-through distance).

## Stuck between a can and a canister (2026-12-06 21:45, with scans)

`20261206_214558_ppo_t21_mix_cont_recover.{npz,json}` (with every scan: `scan_t`, `scan_deg`, `scan_m`): T21
policy, guard thresholds as REAL_CAR then (slow 0.22, stop 0.10, way through 0.25 m), 68 s, ended "stuck, needs
help". The car drove straight at a spray can with open space on its left (user). Last scan (photo taken by the
user at the same moment): the can 8 cm ahead of the nose, a wipes canister 5 cm off the right side, 0.32 m free
on the left, 1.1 m free straight behind. Free path backing up: full left lock 0.06 m, full right lock 0.54 m,
straight 1.12 m. The guard and the turn-around only backed up at full lock, the turn-around had chosen to
turn right (into the canister and the can), so both its legs were blocked and it gave up twice.

Changed afterwards (legocar/guard.py REAL_CAR, pi/turnaround.py): back-ups try half lock, straight and the
other way when the full-lock swing has no room; after a back-up the policy gets the car back only with 0.45 m
free on its way (else the guard drives the freest arc first); from the second back-up in a row the nose
swings towards the more open side; a blocked turn-around backs out straight (0.15 m) and chooses its side
again. 2D sim of this spot (walls, can, canister, bottle; T21 policy; 20 runs): out 19 -> 20, median 26 s ->
14 s, turn-arounds 1.05 -> 0.2 per run. 120 sim courses (tight/narrow/real_a/real_b, calibrated car, lidar
noise): no contact, same results as before. Dead-end test (pi/test_turnaround_2d.py, 0.6-1.2 m, 90 s): 31/32 out.
