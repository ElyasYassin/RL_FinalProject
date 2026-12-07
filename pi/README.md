# pi/: the car side (T5)

Runs on the car's Raspberry Pi 4B (Ubuntu 24.04, Python 3.12, user `amma`). Lidar on `/dev/ttyUSB0`
(STL-19P / LD19, read directly, no ROS), LEGO hub over BLE running the team's Pybricks program.

| file | what |
|---|---|
| `car_loop.py` | the loop: lidar -> `legocar.deploy` observation -> ONNX policy -> `legocar.guard` -> hub, 10 Hz, watchdog, logs |
| `lidar.py` | serial reader for the STL-19P, full revolutions, resampled to 180 x 2 deg bins like the simulators |
| `hub.py` | BLE link to the Pybricks hub: commands and DATA telemetry (protocol from `~/Lego/*.py` on the Pi) |
| `hub_program.py` | the Pybricks program for the hub (the team's, plus a 0.5 s stop watchdog, acks and more telemetry); upload with Pybricks Code |
| `bench.py` | rack test over one BLE connection: telemetry, steering timing, latency (`--quick`: telemetry only) |
| `hub_test.py`, `steer_timing.py`, `ble_latency.py` | the same tests one at a time (each new connection needs a press of the hub button) |
| `drive_test.py` | rack test of the drive motors (wheels in the air): power steps, reverse, the 0.5 s watchdog |
| `push_to_pi.py` | (PC) copies the code and a policy to the Pi; installs and controls the start-up service |
| `autodrive.sh`, `legocar.service` | start-up service: wait for the hub button, drive with the current policy |
| `floor_speed.py` | straight runs at set powers: ground speed from the lidar against wheel speed |
| `stall.py` | stall check and remembered phantom obstacles, used by `car_loop.py` |
| `lidar_dump.py` | saves raw lidar revolutions (T4 data) |
| `find_forward.py` | T4: finds the raw lidar angle of an object put in front of the nose (`capture`, then `compare`) |
| `selftest.py` | times policy + guard on synthetic scans (no hardware) |
| `ble_check.py` | connects to the hub and listens; `--wiggle` steers only (wheels off the ground) |
| `profile.py` | median range per 10 deg sector of a log saved with `--save-scans` |

## Setup (done on 2026-12-06)

Network: the Pi joins Jason's home Wi-Fi (a NetworkManager profile named after it, autoconnect priority 200,
WPA2) at boot and is at 192.168.0.75 (DHCP) or `amma.local`. Where that network is not in range it starts its own
hotspot `hotpi` as before (priority 100; the Pi is then 10.42.0.1). The Ethernet cable also works through
Windows Internet Connection Sharing (Pi at 192.168.137.49). Checked with a reboot on 2026-12-06.

Hub: switch it on; nothing else. `hub.py` starts the program stored on the hub over BLE (Pybricks command
0x01) when it is not running, and `close()` ends it with `a000` so the hub advertises again for the next
connection (while the program runs after a disconnect the hub does not advertise, and before this change
every test needed button presses). At start the program's `Car()` swings the steering to both ends.
`bleak`, `numpy` (1.26.4, the version ROS Jazzy uses) and `pyserial` were already installed;
`onnxruntime` 1.32 was added with `pip3 install --user --break-system-packages -c <numpy==1.26.4> onnxruntime`.
Copy `legocar/`, `policies/` and `pi/` into one folder on the Pi (`~/legocar_rl`) and run from there.

## Measured on the Pi

- `python3 pi/selftest.py`: obs + policy 0.9 ms, guard 10-11 ms, worst 12.9 ms per scan (3 policies).
- Lidar: 10.0 Hz, about 500 points per revolution, 0 CRC errors in 15000 points, 0.1 % zero ranges.
- `car_loop.py --dry-run`: 120 steps in 12 s, scan-to-command 25 ms on average.
- **Forward is raw 0 deg on this build, and the angles run clockwise** (T4, `data/lidar_forward/`,
  `pi/lidar_dump.py`). Car on the rack facing a wall about 19 cm ahead: a straight line at 0.20 m whose
  normal is at raw 357-2 deg (line fits over three angle windows, 2.5-4.6 mm rms). A box put 15 cm
  to the car's left: its face at 0.153 m with the normal at raw 268 deg, so left is raw 270 (clockwise,
  as the datasheet and coord/INTERFACES.md say) and forward 358. `car_loop.py` now defaults to
  `--forward-deg 0` (it was 137, a placeholder); the car's alignment to the wall and box was by eye,
  so about +-3 deg.
- With 137 the part of the car seen 5-7 cm away at raw 126-140 deg was straight ahead and the car
  never drove. With 0 it is 126-140 deg clockwise from the nose, behind the lidar on the right, inside
  the car's outline: the guard ignores it (it skips points inside the car), the policy does not (it
  reads 5 cm in its rear-right sectors, which training never showed). `--ignore-sector 120-142` hides
  it from both. What the part is has not been checked.
- Dry run with forward 0 (`car_loop.py --dry-run --forward-deg 0`, box 15 cm left, wall 27 cm ahead):
  the policy steers full right at 43 % power; the guard holds it in `wait` (wall too close ahead).
- Range noise at 0.20 m (wall, 30 revolutions): median per-degree std 0.5 mm. Zero ranges: 0.43 % and
  0.02 % of points in the two captures, almost all of them at raw 120-142 (the part of the car).

- Hub on a rack, wheels in the air (`hub_test.py`, team's program): `l100` -> steering motor -111 deg
  (wheels to the left), `r100` -> +113, `l050` -> -59: `l100` is full lock and the scale is linear.
  Rear motor: `f030` 505 deg/s, `f060` 813 deg/s, `b030` -500 deg/s (reverse works).
- Rack bench (`bench.py`, `hub_program.py`, raw log `data/hub_bench/`):
  - BLE round trip, command written to its ack back: 77 ms mean (min 73), so about 40 ms each way.
    A write with response takes as long (75-78 ms); without response 3 ms, and none of 24 was lost.
    `hub.py` writes without response by default (`car_loop.py --ble-confirm` to change).
  - Command to the telemetry showing the steering within 8 deg of a 30 % target: 205 ms (193-289).
  - Full lock to full lock (221 motor deg): dead time 122 ms (includes 0-60 ms of telemetry spacing),
    then 300-360 ms to 90 % of the travel: lock to lock about 0.36 s, steer_rate about 5.6 normalized
    units/s against 4.0 in `legocar/params.py` (a placeholder there; changing it needs agreement).
  - Telemetry: one line every 52 ms on the hub clock, all lines whole, no backlog over 10 s (`bench.py
    --quick`). The hub sends stdout in pieces of 19 bytes, so a DATA line spans several BLE
    notifications; `hub.py` joins them into lines. The IMU and battery fields arrive (battery 7.2 V).
  - The same bench with the Pi on the home Wi-Fi (5 GHz): the same numbers (ack round trip 76 ms, steering
    213 ms, lock to lock 0.36 s), so Wi-Fi on 5 GHz does not slow the BLE link.
- Drive motors on the rack, unloaded (`drive_test.py`, raw data `data/hub_bench/drive_test_*.npz`):

  | power | rear deg/s | front deg/s | wheel m/s if no slip | 63 % of speed | 90 % |
  |---|---|---|---|---|---|
  | 20 % | 386 | 415 | 0.17 | 151 ms | 330 ms |
  | 30 % | 504 | 524 | 0.23 | 226 ms | 343 ms |
  | 45 % | 651 | 644 | 0.29 | 192 ms | 194 ms |
  | 60 % | 820 | 877 | 0.37 | 217 ms | 277 ms |
  | -30 % | -496 | -534 | -0.22 | 242 ms | 302 ms |

  Times are from the command on the Pi, so they include about 40 ms of BLE and up to 52 ms of telemetry
  spacing. Power 0 brings the motor to 90 % stopped in 255-330 ms. On the floor the speeds will be lower;
  at 7.2 V battery. The sim drives 0.21-0.52 m/s; with `car_loop.py --max-throttle 60` the car cannot
  exceed about 0.37 m/s even unloaded.
  - Watchdog: 0.47 s after the last command the hub reports power 0; the motor is under 10 % at 0.71 s.

## Start-up service and copying a model to the Pi (T23)

On the PC, from the repo (needs the `.env` with the Pi login, and `paramiko`):

    python pi/push_to_pi.py --install policies/<name>.onnx   # first time: code, policy, and the start-up service
    python pi/push_to_pi.py policies/<name>.onnx             # later: new code and/or model; restarts the service
    python pi/push_to_pi.py --status                         # is it running, which model, last log lines
    python pi/push_to_pi.py --stop                           # before running car_loop.py by hand; --start after

It finds the Pi at `Pi_HOST` in `.env`, else `<Pi_USER>.local`, else the Pi's hotspot 10.42.0.1. If none
answers (Windows often cannot resolve `.local` names), add `--host <the Pi's address>` (from the router's
device list) or put `Pi_HOST=<address>` in `.env`.

On the car: switch the Pi and the hub on and wait about 15 s (the Pi boots, the service connects to the hub).
**Press the hub button to drive; press it again to stop.** Nothing moves before the press. The service drives
with the model named in `policies/current.txt` (push_to_pi.py writes it), guard `recover`, stall check and
turn-around on, for at most 30 min per press, and ends a drive by itself if the car is stuck. If the button
was pressed before the Pi had connected (the hub does not advertise while its program runs), press it once
to stop the program, wait 15 s, and press again. Logs: `logs/autodrive_<date>.log` and the usual run logs.
`car_loop.py --wait-button` is what the service runs (`pi/autodrive.sh`, `pi/legocar.service`).

### Load a new model, step by step

1. Switch the Pi on (and the hub, if you want to drive straight after). Give the Pi about a minute to boot
   and join the Wi-Fi.
2. On the PC, open a terminal in the repo on `main` (`git pull` first; it has `pi/push_to_pi.py`, the car
   code and every model in `policies/`, listed in `policies/README.md`) and use the Python that has
   `paramiko` (the training venv has it).
3. Copy the model: `python pi/push_to_pi.py --host <Pi address> <folder>/<name>.onnx`. The `.json` with the
   same name must sit next to the `.onnx`. This copies the car code and the model to the Pi, makes the model
   the current one, and restarts the service (a drive in progress stops).
4. Check: `python pi/push_to_pi.py --host <Pi address> --status`. It should say `active`, `enabled`, the
   model's file name, and end with "press the hub button to drive". About 30 s after a restart is normal;
   if it keeps saying the hub was not found, press the hub button once, wait 15 s, and check again.
5. Put the car down with room around it and press the hub button to drive; press it again to stop.

Back to an earlier model: the same command with that `.onnx` (T21, the one on the car since 2026-12-06:
`policies/ppo_t21_mix_cont.onnx` here). Models already on the Pi stay in its `policies/` folder.

### From a Mac

One-time setup: clone the repo (`main` has everything); `python3 -m venv ~/venvs/legocar` and
`~/venvs/legocar/bin/pip install paramiko`; copy the `.env` (Pi_USER, Pi_Password) from the PC into the repo
folder (it is git-ignored, so the clone does not have it). macOS resolves `.local` names, so `<Pi_USER>.local`
usually works as the address. Then the same commands with `~/venvs/legocar/bin/python pi/push_to_pi.py ...`.

Over an Ethernet cable (the Pi's `eth0` asks for an address by DHCP): System Settings > General > Sharing >
Internet Sharing > (i): share from Wi-Fi to the Ethernet adapter, turn it on, then plug in the cable (or
re-plug it, or switch the Pi on). The Pi gets 192.168.2.x; `ping <Pi_USER>.local` or
`cat /private/var/db/dhcpd_leases` shows which one. Not tried on a Mac yet (on Windows, Internet Connection
Sharing does the same: the Pi was at 192.168.137.49).

## Map of the room while driving (T27)

`car_loop.py --map` (the start-up service passes it) builds a map during every drive: `logs/<run>_map.png`
on the Pi, rewritten every 5 s and once more at the end (white free, black occupied, grey unknown, red the
car's path, blue where it is now), plus `<run>_map.npz` (the grid and the poses). Copy the newest to the PC:
`python pi/push_to_pi.py --host <Pi> --get-maps` (to `maps/`, git-ignored). From a saved drive:
`python pi/mapper.py logs/<run>.npz`.

How (`pi/mapper.py`): the car's odometry (rear motor speed and hub heading) gives a first guess of where the
car is; each scan is then matched against the map built so far (+-9 cm and +-6 deg around the guess, then
finer), and the map is updated (3 cm cells, free along each ray up to 4 m, occupied at its end; returns
under 12 cm or over 6 m left out). It runs in its own process at nice 19, started fresh (spawn), and
car_loop.py only hands it each scan without waiting: if it is busy, scans in between are dropped.

Load, measured on the PC (not on the Pi yet), with 4 training runs on the same machine: 6 ms per scan; the
Pi 4 is about 10x slower (the guard: 1.1 ms on the PC, 10-11 ms on the Pi), so about 60 ms per scan on one of
its 4 cores, inside the 100 ms between scans. Handing over a scan: 0.06 ms on average (max 1.9). car_loop.py
dry run on a replayed drive, scan to command: 21 ms with the map, 24 ms without (no difference). Tried on the
two saved drives with scans (`data/real_runs/20261206_192123_*`, `20261206_214558_*`): walls come out as
single lines, no doubling. Not yet run on the car.

## On the floor (2026-12-06, data/real_runs/)

- Three policy runs (`car_loop.py`, `ppo_all_seed0_nospeed`, guard `recover`), 8-20 s each, about 5 m in
  all: the car drives down gaps and corridors 0.8 m wide and the guard slows, stops, backs up and drives
  round at their ends. One contact: run 2 pushed for 2 s against something below the lidar's scan plane.
- Since then `car_loop.py` has a stall check (`pi/stall.py`): power on but both drive motors still for
  0.6 s -> a row of phantom points is remembered at that bumper (world coordinates from the rear motor
  speed and the hub's heading) and added to every later scan, and RecoveryGuard backs up. Unit-tested
  offline; on the car it has not fired yet (run 3 had no stall).
- Speed on thick carpet (`floor_speed.py`): 30/45/60/80 % -> 0.17/0.26/0.34/0.43 m/s from the lidar,
  the same from the wheels within 2 % (no slip). The sim's speed model (params.py) gives 0.21/0.37/0.52/0.72:
  the real car is 60-80 % as fast. The hub's heading increases clockwise; yaw rate is positive turning left.

## Not measured yet

- what part of the car the lidar sees 5-7 cm away at raw 126-140 deg (behind the lidar, on the right);
- the wheel angle at full lock (only the motor angle is known);
- speed on a hard floor without steering (only carpet so far);
