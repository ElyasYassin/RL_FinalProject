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
