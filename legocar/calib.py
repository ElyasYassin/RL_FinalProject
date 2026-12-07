"""Simulator parameters set to the real car's measurements of 2026-12-06 (T22).

legocar/params.py's NOMINAL is the team's contract (coord/INTERFACES.md) and stays as it is; training with
`scripts/train_policy.py --nominal real` uses REAL_20261206 as the centre of the randomization instead. The
randomization ranges (params.DR_GROUPS) are unchanged and scale around these values (motor_gain 0.8-1.2
then spans 0.14-0.41 m/s over 30-60 %, which covers carpet and the hard floor).

Evidence (branch jason/T5-pi-loop, data/real_runs/ and data/hub_bench/, pi/README.md):
- speed: thick carpet, pi/floor_speed.py, straight runs, ground speed from the lidar: 30/45/60/80 % ->
  0.170/0.261/0.343/0.428 m/s (wheel speed within 2 %). Linear fit over the policy's 30-60 %:
  v = 0.00577 u - 0.002, max error 3 mm/s. (params.py: 0.0102 u - 0.094 -> 0.21/0.37/0.52.) Hard floor
  while steering: 45 % -> 0.22-0.24 m/s.
- steer_rate: lock to lock 0.36 s on the rack (pi/bench.py, 6 switches x 2 runs) -> 5.6 units/s (params 4.0).
- latency: the sim's scan is instant and only the command is delayed (BLE, 40 ms measured). On the car the
  scan is assembled over the 100 ms before it is used (~50 ms old on average), the Pi takes 16 ms (car_loop.py
  scan_to_cmd_ms), then BLE ~40 ms: about 0.10 s in all. Randomized 0.5-3x as before (50-300 ms).
- speed_obs_noise: wheel speed std at steady power 10-14 mm/s (pi/floor_speed.py) -> 0.015.
Not changed (not re-measured or no better number): max_curvature 1.68 (measured earlier), the speed lag
(rack: 63 % at 150-240 ms, close to the model), braking, start_throttle, lidar noise (measured 0.5 mm std at
0.2 m against the datasheet's 10 mm; the randomization already goes down to 0), lidar dropout (0.02-0.4 %
measured, randomized 0-10 %).
"""
from .params import NOMINAL

REAL_20261206 = NOMINAL.with_(
    speed_slope=0.00577,
    speed_offset=-0.002,
    steer_rate=5.6,
    latency=0.10,
    speed_obs_noise=0.015,
)

NOMINALS = {"nominal": NOMINAL, "real": REAL_20261206}
