# pi/: the car side (T5)

Runs on the car's Raspberry Pi 4B (Ubuntu 24.04, Python 3.12, user `amma`). Lidar on `/dev/ttyUSB0`
(STL-19P / LD19, read directly, no ROS), LEGO hub over BLE running the team's Pybricks program.

| file | what |
|---|---|
| `car_loop.py` | the loop: lidar -> `legocar.deploy` observation -> ONNX policy -> `legocar.guard` -> hub, 10 Hz, watchdog, logs |
| `lidar.py` | serial reader for the STL-19P, full revolutions, resampled to 180 x 2 deg bins like the simulators |
| `hub.py` | BLE link to the Pybricks hub: commands and DATA telemetry (protocol from `~/Lego/*.py` on the Pi) |
| `selftest.py` | times policy + guard on synthetic scans (no hardware) |
| `ble_check.py` | connects to the hub and listens; `--wiggle` steers only (wheels off the ground) |
| `profile.py` | median range per 10 deg sector of a log saved with `--save-scans` |

## Setup (done on 2026-12-06)

The Pi is reached over the Ethernet cable through Windows Internet Connection Sharing on Jason's PC
(Pi at 192.168.137.49; without sharing the Pi has no IPv4 on the cable and drops off after about a minute).
`bleak`, `numpy` (1.26.4, the version ROS Jazzy uses) and `pyserial` were already installed;
`onnxruntime` 1.32 was added with `pip3 install --user --break-system-packages -c <numpy==1.26.4> onnxruntime`.
Copy `legocar/`, `policies/` and `pi/` into one folder on the Pi (`~/legocar_rl`) and run from there.

## Measured on the Pi

- `python3 pi/selftest.py`: obs + policy 0.9 ms, guard 10-11 ms, worst 12.9 ms per scan (3 policies).
- Lidar: 10.0 Hz, about 500 points per revolution, 0 CRC errors in 15000 points, 0.1 % zero ranges.
- `car_loop.py --dry-run`: 120 steps in 12 s, scan-to-command 25 ms on average.
- **The lidar sees something 6-8 cm away over raw 110-140 deg**, which with FORWARD_DEG = 137
  (coord/INTERFACES.md) is straight ahead and up to 25 deg to the left: the policy and the guard then
  see a wall at 5 cm and the car never drives. Either a part of the car is in view there (then
  `--ignore-sector 110-140`, and the policy is blind in that wedge), or the forward angle of this build
  differs from 137 (T4: measure it with a box 30 cm in front of the nose). Not resolved yet.

## Not measured yet

- the hub's reverse (`b030`, used by `--guard recover`) and whether `l100` is full steering lock;
- the latency from the BLE write to the motor on this Pi (the sim uses 40 ms mean, measured earlier).
