# Hub bench tests (T1/T5)

Car on a rack with all four wheels in the air, LEGO hub running `pi/hub_program.py` (uploaded with
Pybricks Code on 2026-12-06), Pi 4B connected over BLE (bleak 2.1.1, BlueZ on Ubuntu 24.04).
Steering only; the throttle stayed at 0 the whole time.

| file | command (on the Pi, in `~/legocar_rl`) | code |
|---|---|---|
| `bench_2026-12-06_155218.log` | `python3 -u pi/bench.py --scan 600` | branch `jason/T5-pi-loop`, commit 03f3499 plus the one-connection `bench.py` |

Each latency mode in the log is 8 trials, alternating `l030` and `l000`. Steering timing alternates
`r100` and `l100` every 2 s, 3 times each way.
Note: in this run `hub.py` still parsed each BLE notification on its own, so the telemetry line showed
only the first 2 of the 6 new fields and "battery at the end nan". The steering angle and the acks fit in
the first piece, so the timing numbers are not affected.
