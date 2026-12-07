# Running the simulators

There are two simulators. Both use the same car parameters (`legocar/params.py`) and
the same courses (`legocar/courses.py`).

| | 2D simulator (`legocar/`) | Isaac Sim (`isaac/`) |
|---|---|---|
| Used for | RL training and evaluation | demo videos, figures, physics check |
| Speed | about 650 steps/s per CPU core | about 2× real time (physics only) |
| Needs | Python 3.10+, numpy, gymnasium | Isaac Sim 5.1, NVIDIA RTX GPU |

## 1. 2D simulator

```
pip install -r requirements.txt
python scripts/check_calibration.py      # simulated vs. measured car, plus API checks
python scripts/eval_ftg.py --course train --episodes 40
```

In code:

```python
import gymnasium as gym
import legocar  # registers LegoCar-v0

env = gym.make("LegoCar-v0", dr_mode="dynamics", course="train")  # dr_mode: none|sensor|dynamics|all
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

Course presets: `train`, `narrow`, `empty`. Pass `render_mode="rgb_array"` and call
`env.render()` for a top-down image.

## 2. Isaac Sim

### Install

You need Isaac Sim 5.1 (binary install), by default at `C:\isaacsim`. If it's
installed somewhere else, set `ISAACSIM_ROOT` first:

```
set ISAACSIM_ROOT=D:\path\to\isaacsim
```

Isaac Sim's own Python already has numpy, Pillow and imageio. Making the video also
needs `ffmpeg` on the PATH. Running a trained policy (`--controller policy`) also needs
`onnxruntime` in Isaac's Python (`isaac\run.bat -m pip install onnxruntime`).

**pip install (Isaac Sim 6.x).** Point `ISAACSIM_PYTHON` at the venv's Python instead:

```
set ISAACSIM_PYTHON=%USERPROFILE%\isaacsim\env_isaacsim\Scripts\python.exe
```

Checked on Isaac Sim 6.2.0 (pip, Python 3.12, RTX 3090, driver 610.88): the scripts run
unchanged, because 6.2 still loads the 5.x core APIs from `extsDeprecated`. FTG on train
seed 7 finishes in 34.80 s, the same as on 5.1, with a 16 / 32 mm path difference from
the 2D sim (5.1: 15 / 36 mm).

### Drive a course

Run from the repository root:

```
isaac\run.bat isaac\drive_demo.py --seed 7 --controller pursuit
```

This builds the car and a course, exports them, takes close-up stills, drives the
course with a chase camera, and makes a video. It takes about 3 minutes; the first
run is slower while shaders compile.

| Option | Default | Meaning |
|---|---|---|
| `--seed` | 7 | which random course |
| `--course` | train | `train`, `narrow`, `empty`, or the real-car layouts `real_a`, `real_b` |
| `--controller` | pursuit | `pursuit` (follows a planned path), `ftg` (Follow-the-Gap, lidar only) or `policy` |
| `--policy` | | ONNX file for `--controller policy`, e.g. `policies/ppo_all_seed0_nospeed.onnx` |
| `--trial` | -1 | -1 starts on the centerline; k ≥ 0 adds the training env's start-pose noise, seeded by k |
| `--no-render` | off | physics only, no images; about 30 s |
| `--gui` | off | open the Isaac Sim window and drive in real time with a chase camera; no files |
| `--plain` | off | no furnished room around the course (renders and `--gui` add it by default) |
| `--floor` | vct | floor texture: `vct`, `checker`, `concrete`, `wood`, `carpet`, `asphalt` (visual only) |
| `--movers`, `--mover-speed` | 0, 0.15 | carts sliding back and forth across the corridor, peak speed in m/s |
| `--hold` | | with `--gui`: seconds to show the result, then exit (default: wait for the window to close) |
| `--guard` | off | front guard after the controller (`legocar/guard.py`): `stop` slows/stops when the path ahead is blocked; `recover` also waits, goes round or backs up |
| `--assets-dir` | | build the USD files in this folder (exports in its `exports/`) instead of `isaac/assets` and `isaac/exports` |
| `--seconds` | 60 | time limit |
| `--fps`, `--width`, `--height` | 15, 1280, 720 | video settings |

`--course tight` is an Isaac-only preset with hairpin-like corners (arc radius 0.45–0.65 m,
85–130°; the car's minimum turning radius is 0.6 m). `legocar/courses.py` is unchanged.

Every run rebuilds the car, course and scene files. Two runs at once that share
`isaac/assets` overwrite each other's files, and one fails with "did not match any
articulations". `eval_isaac.py` and `variety_loop.py` pass `--assets-dir <out>/_assets`, so
they can run at the same time as each other or as a plain run.

Results go to `isaac/out/<course>_<seed>_<controller>/`:

- `drive.mp4`: chase-camera video
- `hero_front34.png`, `hero_side.png`, `hero_top.png`, `hero_rear34.png`, `hero_front.png`: close-ups of the parked car
- `overview.png`: the whole course from above, with the driven path in blue
- `log.json`: result, time, speed, and path difference vs. the 2D simulator
- `traj.npz`: trajectories from Isaac and from the 2D simulator, plus the course geometry

### Lab room (renders and `--gui`)

Rendered runs put the course in a furnished lab (`isaac/room.py`), sized to the course
with walls 2.2 m beyond it: the same tile floor, painted block walls with a cove base, a
drop ceiling with LED panels (area lights), windows with blinds over a unit ventilator,
a whiteboard with the project's notes, a door with exit sign, extinguisher and clock,
tables with chairs and a laptop, wire shelving with parts bins and boxes, bins, and spare
foam boards. Furniture is only placed where it stays clear of the course. On `real_a` and
`real_b` the walls are the build sheet's 0.508 m boards, with joints every 0.762 m and
blue painter's tape at the base.

The room is visual only: none of it has a collider (the builder asserts this), so the
PhysX lidar rays and the car's physics are the same as without it, and physics-only runs
(`--no-render`) skip it. The room's walls and ceiling don't cast shadows, and in room
mode the key light is softened and moved overhead. Extra stills: `room_sw.png`,
`room_ne.png` (corners at eye height) and `room_start.png`. `--plain` gives the old look.

### Trained policies

`--controller policy` runs an exported ONNX policy through `legocar/deploy.py`, the same
code the Pi uses: Isaac's 180 lidar rays are handed over as STL-19P degrees, then
`ObsBuilder` → `OnnxPolicy` → `to_command`. For with-speed policies the observed speed is
the chassis's forward velocity from PhysX, like a wheel encoder would give.

```
isaac\run.bat isaac\drive_demo.py --course real_a --controller policy --policy policies/ppo_all_seed0_nospeed.onnx --gui
isaac\run.bat isaac\eval_isaac.py --policies policies/*.onnx --courses real_a real_b --trials 5
```

`eval_isaac.py` runs FTG and every policy on each course for k = 0 … trials−1 (same start
pose for every controller in a trial), physics only, and writes `results/isaac_eval.csv`
and `results/isaac_summary.csv`. About 30 s per run.

### Moving carts and the variety loop (stress tests)

`--movers N` adds carts (a box on a wheeled dolly, 0.36 m tall, so the lidar sees it) that
slide back and forth across the corridor on straight stretches away from the static boxes
(`isaac/movers.py`). They are kinematic rigid bodies with colliders: the PhysX lidar sees
them where they are (checked: a probe ray hits the cart at the expected 0.450 m while it
moves), and touching one is a collision (`hit_mover` in `log.json`). Their motion is a
function of time only, so the 2D reference run sees the same carts. The policies never saw
moving obstacles in training.

`isaac/variety_loop.py` runs episode after episode with new conditions each time: course
(`train`, `narrow`, `tight`, `real_a`, `real_b`), floor texture, 0–3 carts at 0.08–0.25 m/s,
start pose, and the controller in rotation. Episode k depends only on `--seed` and k.

```
isaac\run.bat isaac\variety_loop.py --gui --ftg --policies policies/ppo_all_seed0_nospeed.onnx policies/ppo_sensor_seed0_nospeed.onnx
isaac\run.bat isaac\variety_loop.py --episodes 40 --ftg --policies policies/*.onnx        # headless
```

With `--gui` each episode opens a window, drives in real time, shows the result for 4 s and
the next one starts; close the window while the car is driving to stop. Every episode is
appended to `results/isaac_variety.csv` (or `--csv`).

### Front guard (`--guard stop` / `--guard recover`)

The policy's throttle is 30–60 % (DECISIONS #4), so it can slow to 0.21 m/s but never stop.
The guard (`legocar/guard.py`, the same code the Pi loop will run) sits after the controller
and looks at the lidar points in the strip the car is about to drive through: the car's width
plus 2 cm on each side, starting at the front bumper and bent along the commanded steering arc.

- `stop` (FrontGuard; a bare `--guard` means this): nearest point closer than 0.45 m caps the
  throttle at 30 %. Closer than 0.15 m sets throttle 0, and the car stops. It goes again above 0.25 m.
- `recover` (RecoveryGuard): the same, then it chooses what to do once stopped:
  - go, as soon as the policy's own arc has 0.40 m free;
  - wait, while the scan in front keeps changing (something moving), for up to 5 s;
  - go round: drive the freest steering arc at 30 % for up to 1.5 s, then hand back to the policy;
  - back up at −30 % for up to 1.2 s, with the nose swinging towards the more open side, then
    decide again. After 3 back-ups in a row it waits (`stuck`).

The policy's observation and action history are unchanged. With `recover` the car model can
reverse (`ReversibleCarModel`: the forward model mirrored; **reverse isn't measured on the
real car yet**). `log.json` gets `guard` (stops, seconds per state, back-ups and go-rounds),
and with carts `mover_contact` says who moved into whom (`car_into_cart` or `cart_into_car`).
`eval_isaac.py --guard MODE` and `variety_loop.py --guard MODE` pass it on.

`scripts/eval_guard_2d.py` runs the same eval in the 2D simulator for all three modes in about
a minute. On real_a/real_b, 7 controllers × 5 trials (success / wall / car into cart / cart into car / stuck):

| | no guard | stop | recover |
|---|---|---|---|
| no carts | 58 / 12 / – / – / 0 | 47 / 0 / – / – / 23 | 70 / 0 / – / – / 0 |
| 1 cart at 0.15 m/s | 24 / 5 / 29 / 12 / 0 | 25 / 1 / 4 / 22 / 18 | 37 / 1 / 5 / 25 / 2 |

`stop` on its own gets stuck in front of walls in tight turns. Neither mode can prevent a cart
moving into the car's side.

In Isaac (`eval_isaac.py ... --trials 5 [--movers 1] --guard recover`, same 7 × 2 × 5 runs;
success / wall / cart / stuck):

| | no guard | recover |
|---|---|---|
| no carts | 62 / 8 / – / 0 | 70 / 0 / – / 0 |
| 1 cart at 0.15 m/s | 26 / 10 / 34 / 0 | 44 / 0 / 24 / 2 |

Without carts the car never had to back up. The guard stopped it 145 times and steered round 39
times, and runs that finished either way took 12.9 s instead of 10.8 s on average. With a cart,
in all 24 cart hits the cart came from the side, with its centre 0.12–0.30 m off the car's
centreline: 11 hit the car's side, and 13 hit the front corner as the cart slid into the path
too close to stop. One of the two stuck runs is a failure of a different kind: after several
back-ups and swerves beside the cart the car was facing back down the course, and the
policy drove it back to the start. The guard doesn't know which way the course goes.

### Open the scene in the Isaac Sim app

Each run writes `isaac/assets/scene_<course>_<seed>.usda`. To explore it interactively:

1. Start Isaac Sim with the DirectX 12 option (see the driver note below):
   ```
   C:\isaacsim\isaac-sim.bat --/app/vulkan=false
   ```
2. **File > Open** and choose `isaac\assets\scene_train_7.usda`.
3. Press **Play**. The car sits still, because only the script drives it. Use this to
   look at the model and its physics setup.

The car alone is `isaac/assets/lego_car.usd`. Single-file packages (textures
included) are in `isaac/exports/*.usdz`, for sharing or opening in other USD tools.

### Car model reference

- Frame: x forward, y left, z up, meters. The origin is on the ground under the
  midpoint between the axles.
- Joints: `steer_fl`, `steer_fr` (position drive, ±35°); `wheel_fl`, `wheel_fr`,
  `wheel_rl`, `wheel_rr` (velocity drive, all-wheel drive).
- Lidar origin: 135 mm forward of the origin, centered, 140 mm above the ground
  (`/LegoCar/chassis/lidar_frame`).
- Mass 1.93 kg. The wheels collide as spheres (r = 40.75 mm) for stable rolling.

To change the look or the dimensions, edit `isaac/lego_car.py` and rerun the demo,
which rebuilds every asset.

### Driver note

On NVIDIA driver 610.88, Isaac Sim 5.1 crashes at startup in its Vulkan renderer
(an access violation in `omni.kit.widget.viewport`). The scripts work around this:

- they run RTX on DirectX 12 (`--/app/vulkan=false`);
- they save images through viewport capture, because replicator annotators return
  black frames under DirectX 12.

Rolling the driver back to 580.88, which last worked on this machine, should also fix
it. Physics-only runs (`--no-render`) aren't affected.

### Troubleshooting

- **No video, but frames exist:** check that `ffmpeg` is on the PATH, then run
  `ffmpeg -framerate 15 -i isaac/out/<run>/frames/f_%05d.png -pix_fmt yuv420p drive.mp4`.
- **Out-of-memory crash at startup:** close browsers and other heavy apps; Isaac
  needs several GB of free RAM.
- **Stills are black:** the renderer wasn't ready yet. The script waits 45 s before
  the first shot; increase that wait in `drive_demo.py` if your machine is slower.
