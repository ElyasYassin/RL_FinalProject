# Sim-to-Real RL for Lidar Navigation of a LEGO Car

CSCI 5933 Reinforcement Learning, Fall 2026 final project. Elyas Larfi and Qijian Ma.

We train a policy that maps 2D lidar scans to steering and throttle for a modified
LEGO Technic 42160 (Raspberry Pi 4, LDRobot STL-19P lidar at 10 Hz, LEGO hub motors
over BLE), train it in simulation, and transfer it to the real car.

**Hypothesis.** On a low-cost BLE-actuated platform, randomizing actuation latency and
drivetrain dynamics matters more for sim-to-real transfer than randomizing lidar noise.

## Scope change from the proposal

The proposal planned an NVIDIA Isaac Lab digital twin. With one week left before the
Dec 9 deadline we replaced it with a lightweight 2D simulator written in NumPy
(`legocar/`), calibrated against the real-car measurements below. The reasons:

- At this car's speeds (at most 0.6 m/s in our experiments) lateral acceleration is
  at most about 0.6 m/s², so tire saturation is negligible and a kinematic model with
  a first-order drivetrain captures the behavior that matters.
- The hypothesis is about latency, drivetrain response and sensor noise. All three are
  explicit, randomizable parameters in this simulator.
- It trains on a CPU in minutes, so we can afford every randomization condition with
  multiple seeds.

Calibration is done on the **smooth tile floor** the measurements were taken on, not on
carpet as the proposal said. Real-car tests use the same surface.

## Repository layout

```
legocar/
  params.py     calibrated car parameters and domain-randomization ranges
  dynamics.py   car model: throttle->speed, latency queue, steering rate, coasting
  courses.py    random corridor courses with box obstacles (train / narrow presets)
  geometry.py   vectorized raycasting and footprint collision
  obs.py        lidar binning shared by the simulator and the Raspberry Pi
  env.py        Gymnasium environment "LegoCar-v0"
  ftg.py        Follow-the-Gap baseline (shared by the 2D sim, Isaac and the Pi)
  pursuit.py    pure-pursuit path follower for demos
scripts/
  check_calibration.py   compares the simulated car against the measured data
  eval_ftg.py            Follow-the-Gap success rates in the 2D sim
isaac/
  lego_car.py, track.py, usd_helpers.py   USD asset builders
  drive_demo.py          build, export and drive a course in Isaac Sim
  run.bat                runs a script with Isaac Sim's Python
```

## Setup

Full instructions for both simulators are in [isaac/README.md](isaac/README.md).

```
pip install -r requirements.txt
python scripts/check_calibration.py
```

```python
import gymnasium as gym
import legocar  # registers LegoCar-v0

env = gym.make("LegoCar-v0", dr_mode="dynamics", course="train")
obs, info = env.reset(seed=0)
```

## Isaac Sim model

A full 3D model of the car and courses runs in Isaac Sim 5.1 (`isaac/`). It's used for
visualization, demos, and checking the 2D simulator against rigid-body physics.
Training stays in the 2D simulator.

```
isaac
un.bat isaac\drive_demo.py --seed 7 --controller pursuit            # rendered: stills + video
isaac
un.bat isaac\drive_demo.py --seed 7 --controller ftg --no-render   # physics only, fast
```

- **Car (`isaac/lego_car.py`):** a PhysX articulation with a chassis, two steering
  knuckles and four driven wheels. Visuals follow the photos: honeycomb tires, red
  5-hole rims, STL-19P lidar on a black tower, HC-SR04 sensor, light-gray Technic hub,
  Raspberry Pi 4 on the right side, red shocks, black Technic frame. Total mass 1.93 kg.
- **Courses (`isaac/track.py`):** built from the same `legocar.courses` course as the
  2D sim, with a VCT tile floor, white foam-board walls and cardboard boxes.
- **Actuation:** commands pass through the same `CarModel` as the 2D sim (BLE delay,
  steering speed, motor lag, braking), then drive Ackermann steering and per-wheel speeds.
- **Lidar:** 180 PhysX raycasts at the measured mount height (140 mm), with datasheet
  noise, binned exactly as in the 2D sim.
- **Exported files:** `isaac/assets/` has `lego_car.usd`, `track_<course>_<seed>.usd`,
  and `scene_<course>_<seed>.usda` (open this one in Isaac Sim). `isaac/exports/` has
  single-file `.usdz` packages. Each export is reopened and checked after writing.
- **Outputs (`isaac/out/<run>/`):** close-up stills, chase-camera video, overview with
  the driven path, `log.json`, `traj.npz`.

Train course, seed 7 (13.9 m, 2 boxes):

| Controller | Isaac result | Isaac time | Path difference vs 2D sim (mean / max) |
|---|---|---|---|
| Pure pursuit (knows the map) | finished | 37.4 s | 8 / 16 mm |
| Follow-the-Gap (lidar only) | finished | 34.8 s | 15 / 36 mm |

**Rendering on driver 610.88.** Isaac Sim 5.1 crashes at startup in its Vulkan renderer
on this driver. The scripts work around it by running RTX on DirectX 12
(`--/app/vulkan=false`) and saving images by viewport capture, since replicator
annotators return black frames under DirectX 12. Rolling back to driver 580.88, the
last version that worked here, should also fix it. Physics-only runs aren't affected.

## Calibration

Origin convention: the midpoint between the axles, on the car's centerline.

| Parameter | Value used | Source | Status |
|---|---|---|---|
| Wheelbase | 240 mm | Checklist | Measured |
| Body length × width | 350 × 190 mm | Checklist | Measured |
| Body position relative to origin | centered | Assumed | **Check** |
| Lidar offset (x, y) | (+140, 0) mm | x: checklist; y: photos show it centered (checklist says 85 mm, likely measured from an off-center piece) | **Confirm y** |
| Lidar scan height | 140 mm | Checklist | Measured; not used in 2D |
| Speed vs. throttle *u* (%) | v = 10.2·u − 94 mm/s | Speed test, 20–100%, 3 runs each | Measured |
| Start from rest | needs about 25% | 20% "did not move" from rest | Estimated |
| Drivetrain lag | first-order, τ = 0.13 s + 0.065 s·v (m/s) | Time to 90% of steady speed: 0.30–0.44 s | Fit |
| Deceleration at zero throttle | constant 2.74 m/s² (hub appears to brake) | Stop distances at 40–100% fit v²/2a with a = 2.6–2.9 | Fit (sim matches to within 6 mm) |
| Max turning curvature | 1.68 m⁻¹ (radius 0.595 m) | Full lock: 38.8° heading change over 402.6 mm | Measured |
| Steering command → curvature | linear | Assumed | Intermediate-steering test pending |
| Steering rate | lock to lock in 0.5 s | Placeholder | **Measure** |
| BLE command latency | per command: lognormal, mean 40 ms, std 18 ms, clipped to 15–150 ms | Latency trials | Measured |
| Mass | 1.93 kg | Checklist | Measured; not used by the kinematic model |
| Lidar range noise σ | 10 mm (≤0.5 m), 20 mm (0.5–2 m), 30 mm (>2 m) | [STL-19P datasheet](https://files.waveshare.com/wiki/D500-LiDAR-Kit/LDROBOT_STL-19P_Datasheet_EN_v1.0(1).pdf) accuracy, used as σ | Datasheet (conservative) |
| Lidar dropped beams | 0% | Not in datasheet | **Measure** (stationary log) |

**About the steering data.** The "wheel angle" column (about 14.2°) was not measured
physically. It equals atan(0.150 m × curvature) on every run, so it was calculated
assuming a 150 mm wheelbase. With the measured 240 mm wheelbase, the effective steering
angle at full lock is about 22°. The simulator works from the measured curvature
directly, so it does not depend on either number. The turning radius should still be
checked with the driven-circle test from the checklist.

**About the stop data.** The logged "decel" column is start speed divided by stop
time, which isn't the same thing. The measured stop times are longer than braking at
2.74 m/s² would take by a near-constant 0.16–0.20 s at every speed. That fits a fixed
delay between the timer starting and braking beginning. It is not BLE latency, which
measured 40 ms on average. More likely it comes from how the stop was detected (for
example, a speed threshold or a wait for the encoder to settle). Ask how stop_s was
measured.

`python scripts/check_calibration.py` prints measured vs. simulated values for speed,
acceleration, stopping and turning.

## MDP

- **Control rate:** 10 Hz (the lidar's scan rate). Physics substeps every 10 ms.
- **Observation:** lidar binned to N sectors (default 36) by taking the minimum range
  in each sector, clipped at 3 m and divided by 3; measured speed divided by 1 m/s;
  the last 3 actions.
- **Action:** `[steer, throttle]` in [−1, 1]². Steering maps linearly onto ±max
  curvature. Throttle maps onto 30–60% (0.21–0.52 m/s), so the car never stalls and
  stops within about 50 mm.
- **Reward:** +10 per meter of progress along the course centerline, −10 for a
  collision (ends the episode), −0.05 × |change in steering command|.
- **Episode end:** collision, reaching the end of the course, 600 steps, or driving
  more than 1 m backwards.

## Domain randomization conditions

Sampled once per episode. Multipliers apply to the nominal values above, so the ranges
stay sensible once the placeholders are replaced by measurements.

| Condition | What is randomized |
|---|---|
| `none` | nothing |
| `sensor` | lidar noise ×0–3 of the datasheet curve, dropped beams 0–10%, lidar yaw ±2°, speed reading noise |
| `dynamics` | mean latency ×0.5–3 (20–120 ms), latency std ×0.5–2 (9–36 ms), motor strength ±20%, τ ×0.7–1.6, coasting deceleration ±25%, steering curvature ±10%, start throttle 20–30%, steering rate ×0.6–1.5 |
| `all` | both (only if time allows) |

## Experiments

1. PPO × {none, sensor, dynamics} × 3 seeds; SAC × {none} × 3 seeds.
2. Simulation evaluation on held-out courses, with nominal parameters and with shifted
   parameters (higher latency, weaker motor). This serves as the fallback transfer
   result if the hardware fails.
3. Baseline: Follow-the-Gap in the same simulator and on the car.
4. Real car on tile: one standard course and one narrow-corner course, 5–10 trials
   per policy plus FTG. Metrics: success rate, collision rate, progress, and the
   success-rate gap between simulation and the real car.

## Timeline (due Wed Dec 9)

| Day | Work |
|---|---|
| Thu Dec 3 | Simulator built and checked against calibration; remaining measurements (steering rate, lidar noise) |
| Fri Dec 4 | PPO trains on `none`; FTG baseline in sim; Pi inference script |
| Sat Dec 5 | All training runs; held-out simulation evaluation |
| Sun Dec 6 | Real-car tests |
| Mon Dec 7 | Plots and report draft |
| Tue Dec 8 | Report, demo video, slides; buffer |
| Wed Dec 9 | Submit |

Fallbacks: if PPO hasn't learned by Friday night, simplify (fewer beams, fixed
throttle). If the policy isn't running on the Pi by Sunday noon, report the
shifted-simulation results as the transfer evaluation.

## Still to measure

Needed before training (about 1 hour):

1. **Steering rate:** time from full left to full right, from video or the steering
   motor's encoder. This is now likely the largest unmeasured source of lag.
2. **Speed sensing on the car:** can the Pi read wheel speed from the hub's motor
   encoder while driving? If not, speed comes out of the observation.
3. **Lidar placement:** confirm the 85 mm side offset (it puts the lidar nearly at the
   front-left corner) and which side is positive; and the front and rear overhang
   (where the body sits relative to the axle midpoint).

Needed before real-car tests:

4. **Lidar stationary log (about 2 min):** car still, facing a wall at about 1 m.
   Gives the real dropout rate, a check on the datasheet noise, which raw angle
   points forward and which way angles increase, and which angles hit the car's own
   body (the scan plane at 140 mm is below the car's 145 mm height).
5. **Test-course dimensions:** corridor widths and box sizes as built, so the
   held-out sim courses match.

Optional: driven turning radius at 40% and 80% throttle, and an intermediate-steering
test (25 / 50 / 75%) to check that steering is linear.
