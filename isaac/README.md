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
needs `ffmpeg` on the PATH.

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
| `--course` | train | `train`, `narrow` or `empty` |
| `--controller` | pursuit | `pursuit` (follows a planned path) or `ftg` (Follow-the-Gap, lidar only) |
| `--no-render` | off | physics only, no images; about 30 s |
| `--seconds` | 60 | time limit |
| `--fps`, `--width`, `--height` | 15, 1280, 720 | video settings |

Results go to `isaac/out/<course>_<seed>_<controller>/`:

- `drive.mp4`: chase-camera video
- `hero_front34.png`, `hero_side.png`, `hero_top.png`, `hero_rear34.png`, `hero_front.png`: close-ups of the parked car
- `overview.png`: the whole course from above, with the driven path in blue
- `log.json`: result, time, speed, and path difference vs. the 2D simulator
- `traj.npz`: trajectories from Isaac and from the 2D simulator, plus the course geometry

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
