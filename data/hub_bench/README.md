# Hub bench tests (T1/T5)

Car on a rack with all four wheels in the air, LEGO hub running `pi/hub_program.py` (uploaded with
Pybricks Code on 2026-12-06), Pi 4B connected over BLE (bleak 2.1.1, BlueZ on Ubuntu 24.04).
Steering only in the bench runs; the throttle stayed at 0. `drive_test.py` spins the wheels in the air (at most 60 % power).

| file | command (on the Pi, in `~/legocar_rl`) | code |
|---|---|---|
| `bench_2026-12-06_155218.log` | `python3 -u pi/bench.py --scan 600` | branch `jason/T5-pi-loop`, commit 03f3499 plus the one-connection `bench.py` |
| `bench2_2026-12-06_160335.log` | `pi/bench.py --scan 600 --quick`, then `pi/bench.py --scan 60 --quick` | commit 6765133 plus the raw stream check and BLE program start; run 2 started the hub program without a button press |
| `hubtests_2026-12-06_161256.log` | `pi/drive_test.py --max 60 --scan 60`, then `pi/bench.py --scan 60` | the commit that adds `drive_test.py`; Pi on Wi-Fi (5 GHz) |
| `drive_test_20261206_161334.npz` | raw telemetry of that drive test: `t` (Pi monotonic s), `rear_dps`, `front_dps`, `power`, `battery_mv`, `marks` (power, start t, seconds), `t_silent` (last command before the watchdog check) | same |

Redaction: in `hubtests_2026-12-06_161256.log` one label line printed by the test script named the Wi-Fi network; the name is removed (no measurement changed).

Each latency mode in the log is 8 trials, alternating `l030` and `l000`. Steering timing alternates
`r100` and `l100` every 2 s, 3 times each way.
Note: in this run `hub.py` still parsed each BLE notification on its own, so the telemetry line showed
only the first 2 of the 6 new fields and "battery at the end nan". The steering angle and the acks fit in
the first piece, so the timing numbers are not affected.
