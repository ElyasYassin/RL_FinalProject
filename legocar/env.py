"""Gymnasium environment: lidar-based corridor navigation for the LEGO car."""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .courses import Course, CourseConfig, generate_course
from .deploy import N_SCANS, throttle_from_action
from .dynamics import CarModel
from .faults import NO_FAULTS, Faults, FaultState, sample_robust
from .geometry import cull_segments, raycast, rect_corners, rect_hits_segments
from .movers import all_segments, make_polite, place_movers, place_walkers
from .obs import bin_scan
from .params import NOMINAL, CarParams, sample_params


@dataclass(frozen=True)
class RewardConfig:
    progress: float = 10.0       # per meter along the centerline
    collision: float = -10.0
    steer_change: float = -0.05  # per unit change of the steering command
    finish: float = 5.0
    near_mover: float = 0.0      # per step while a mover is within near_dist of the car outline (0 = off)
    near_dist: float = 0.30      # m


class LegoCarEnv(gym.Env):
    """Observation: [N binned lidar ranges / obs_max_range, speed / 1 m/s, last k actions].

    Action: [steer, throttle] in [-1, 1]^2. Throttle maps linearly onto
    `throttle_range` (percent).

    reset(options=...) accepts:
      "params": CarParams to use instead of sampling (for fixed or shifted evaluation)
      "course": a Course to use instead of generating one
      "movers": a list of legocar.movers.Mover to use instead of placing them
      "faults": Faults to inject (legocar/faults.py); dr_mode "robust" samples them

    Optional, off by default (T19; with the defaults the env is unchanged, RNG stream included):
      movers=(lo, hi): each episode places lo..hi carts (legocar/movers.py) that slide back and
        forth across the corridor, peak speed drawn from mover_speed (m/s). The lidar sees them
        and touching one is a collision (info["hit_mover"]).
      collision_margin: extra clearance (m) on each side of the car that already counts as a
        collision, so the policy learns to keep that much room.
      walkers=(lo, hi) (T20): lo..hi carts that walk back and forth along the corridor like a person
        in a hallway (legocar.movers.Walker), speed drawn from walker_speed (m/s).
      polite=p (T21): each walker yields to the car with probability p (legocar.movers.PoliteWalker:
        steps aside and slows/stops when the car is ahead); the others stay blind.
    """

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 10}

    def __init__(self, dr_mode: str = "none", course: str | CourseConfig = "train",
                 n_beams: int = 36, n_raw_beams: int = 180, obs_max_range: float = 3.0,
                 throttle_range: tuple[float, float] = (30.0, 60.0), n_action_hist: int = 3,
                 include_speed: bool = True, max_steps: int = 600, control_dt: float = 0.1,
                 physics_dt: float = 0.01, reward: RewardConfig = RewardConfig(),
                 nominal: CarParams = NOMINAL, render_mode: str | None = None,
                 movers: tuple[int, int] = (0, 0), mover_speed: tuple[float, float] = (0.08, 0.25),
                 collision_margin: float = 0.0, walkers: tuple[int, int] = (0, 0),
                 walker_speed: tuple[float, float] = (0.10, 0.25), obs_version: int = 1, polite: float = 0.0):
        assert n_raw_beams % n_beams == 0, "n_raw_beams must be a multiple of n_beams"
        self.dr_mode = dr_mode
        self.course_cfg = course
        self.n_beams = n_beams
        self.n_raw = n_raw_beams
        self.obs_max_range = obs_max_range
        self.throttle_range = throttle_range
        self.n_hist = n_action_hist
        self.include_speed = include_speed
        self.max_steps = max_steps
        self.n_sub = int(round(control_dt / physics_dt))
        self.physics_dt = physics_dt
        self.rcfg = reward
        self.nominal = nominal
        self.render_mode = render_mode
        self.n_movers = (int(movers[0]), int(movers[1]))
        self.mover_speed = (float(mover_speed[0]), float(mover_speed[1]))
        self.collision_margin = float(collision_margin)
        self.n_walkers = (int(walkers[0]), int(walkers[1]))
        self.walker_speed = (float(walker_speed[0]), float(walker_speed[1]))
        self.control_dt = self.n_sub * physics_dt
        self.polite = float(polite)            # T21: share of walkers that yield to the car (0 = all blind)
        self.obs_version = int(obs_version)      # 2 = PROPOSED: last 3 scans + stop action (legocar/deploy.py)
        self.n_scans = N_SCANS[self.obs_version]
        self.movers: list = []
        self._t = 0.0

        nb = self.n_scans * n_beams
        obs_dim = nb + int(include_speed) + 2 * n_action_hist
        low = np.concatenate([np.zeros(nb), np.zeros(int(include_speed)), -np.ones(2 * n_action_hist)])
        high = np.concatenate([np.ones(nb), np.full(int(include_speed), 2.0), np.ones(2 * n_action_hist)])
        self.observation_space = spaces.Box(low.astype(np.float32), high.astype(np.float32), (obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)

        self._raw_offsets = -np.pi + (np.arange(n_raw_beams) + 0.5) * (2 * np.pi / n_raw_beams)
        self._fig = None
        self.car: CarModel | None = None
        self.course: Course | None = None

    # ------------------------------------------------------------------ helpers
    def throttle_pct(self, a: float) -> float:
        if self.obs_version != 1:
            return throttle_from_action(a, self.obs_version, self.throttle_range)
        lo, hi = self.throttle_range
        return lo + (float(np.clip(a, -1, 1)) + 1.0) * 0.5 * (hi - lo)

    def _lidar_origin(self):
        x, y, th = self.car.pose
        p = self.params
        c, s = np.cos(th), np.sin(th)
        return np.array([x + c * p.lidar_x - s * p.lidar_y, y + s * p.lidar_x + c * p.lidar_y]), th

    def _scan(self) -> np.ndarray:
        """Simulated raw scan -> binned ranges in meters (car-frame sectors)."""
        p = self.params
        origin, th = self._lidar_origin()
        world = th + p.lidar_yaw + self._raw_offsets
        # Ranges beyond obs_max_range are clipped by bin_scan, so only walls within
        # obs_max_range plus a margin (well over 5 sigma of the largest noise) matter.
        # Misses then read cast_range instead of 12 m; the binned scan is unchanged.
        cast_range = min(p.lidar_max_range, self.obs_max_range + 0.5)
        r = raycast(origin, world, self._segments_now(), cast_range)
        if p.lidar_noise_scale > 0:
            r = r + self.np_random.normal(0.0, 1.0, r.shape) * p.lidar_sigma(r)
        r = np.where(r < p.lidar_min_range, 0.0, r)          # too close reads invalid, as on the sensor
        if p.lidar_dropout > 0:
            r = np.where(self.np_random.random(r.shape) < p.lidar_dropout, 0.0, r)
        if self._fs is not None:
            r = self._fs.scan(r, world)
        # the policy believes beams point along _raw_offsets (mount yaw error is unknown to it)
        self._last_raw = r          # raw ranges at _raw_offsets, as the sensor would report them
        return bin_scan(self._raw_offsets, r, self.n_beams, self.obs_max_range)

    def _segments_now(self) -> np.ndarray:
        """Static walls and boxes, plus the carts where they are at the current time."""
        if not self.movers:
            return self._segs
        return np.concatenate([self._segs, all_segments(self.movers, self._t)])

    def _footprint(self, margin: float = 0.0):
        x, y, th = self.car.pose
        p = self.params
        cx = x + p.body_x_offset * np.cos(th)
        cy = y + p.body_x_offset * np.sin(th)
        return rect_corners(cx, cy, th, p.length, p.width + 2.0 * margin)

    def _collided(self) -> bool:
        x, y, _ = self.car.pose
        m = self.collision_margin
        fp = self._footprint(m)
        near = cull_segments(self._segs, np.array([x, y]), 0.5 * np.hypot(self.params.length, self.params.width + 2 * m) + 0.05)
        self._hit_mover = False
        if rect_hits_segments(fp, near):
            return True
        if self.movers and rect_hits_segments(fp, all_segments(self.movers, self._t)):
            self._hit_mover = True
            return True
        return False

    def _near_mover(self) -> bool:
        x, y, th = self.car.pose
        p, d = self.params, self.rcfg.near_dist
        fp = rect_corners(x + p.body_x_offset * np.cos(th), y + p.body_x_offset * np.sin(th), th,
                          p.length + 2 * d, p.width + 2 * d)
        return rect_hits_segments(fp, all_segments(self.movers, self._t))

    def _obs(self) -> np.ndarray:
        if self._fs is not None and self._fs.stale():
            self._last_scan = self._fs.last_scan          # missed scan: the previous one is reused
        else:
            self._last_scan = self._scan()
            if self._fs is not None:
                self._fs.last_scan = self._last_scan
        parts = [self._last_scan / self.obs_max_range]
        if self.n_scans > 1:     # v2: newest first; after a reset the history is the first scan
            self._scan_hist = ([parts[0]] + (self._scan_hist or [parts[0]] * self.n_scans))[:self.n_scans]
            parts = list(self._scan_hist)
        if self.include_speed:
            v = self.car.v + self.np_random.normal(0.0, self.params.speed_obs_noise) if self.params.speed_obs_noise > 0 else self.car.v
            parts.append([np.clip(v, 0.0, 2.0)])
        parts.append(np.asarray(self._hist, dtype=np.float64).ravel())
        return np.concatenate(parts).astype(np.float32)

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        faults = options.get("faults")
        if options.get("params") is not None:
            self.params = options["params"]
        elif self.dr_mode == "robust":
            self.params, sampled = sample_robust(self.np_random, self.nominal)
            faults = faults if faults is not None else sampled
        else:
            self.params = sample_params(self.np_random, self.dr_mode, self.nominal)
        self.faults: Faults = faults if faults is not None else NO_FAULTS
        self._fs = None
        self.course = options.get("course") or generate_course(self.np_random, self.course_cfg)
        self._segs = self.course.segments

        # start near the beginning of the course, with small pose noise
        i0 = int(np.searchsorted(self.course.s, 0.35))
        th0 = self.course.tangent[i0] + self.np_random.uniform(-0.15, 0.15)
        n = np.array([-np.sin(self.course.tangent[i0]), np.cos(self.course.tangent[i0])])
        xy = self.course.centerline[i0] + n * self.np_random.uniform(-0.1, 0.1) * self.course.width
        self.car = CarModel(self.params, self.np_random)
        self.car.reset(xy[0], xy[1], th0)
        self._t = 0.0
        self._hit_mover = False
        if "movers" in options:
            self.movers = list(options["movers"])
        elif self.n_movers[1] > 0:     # drawn last, so the course and start pose match the run without carts
            n = int(self.np_random.integers(self.n_movers[0], self.n_movers[1] + 1))
            speed = float(self.np_random.uniform(*self.mover_speed))
            self.movers = place_movers(self.course, n, speed, self.np_random)
        else:
            self.movers = []
        if "movers" not in options and self.n_walkers[1] > 0:     # drawn after the crossing carts
            n = int(self.np_random.integers(self.n_walkers[0], self.n_walkers[1] + 1))
            speed = float(self.np_random.uniform(*self.walker_speed))
            walkers = place_walkers(self.course, n, speed, self.np_random)
            if self.polite > 0:      # drawn last, so blind-walker episodes use the RNG exactly as before
                walkers = make_polite(walkers, self.course, self.polite, self.np_random)
            self.movers = self.movers + walkers
        # created after the course and pose draws, so fault-free episodes use the RNG as before
        self._fs = FaultState(self.faults, self.np_random) if self.faults.any else None

        self._idx, self._s, _ = self.course.project(xy)
        self._s_max = self._s
        self._hist = [[0.0, -1.0] for _ in range(self.n_hist)]
        self._steps = 0
        self._scan_hist = []
        obs = self._obs()
        return obs, self._info(collided=False, success=False)

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        prev_steer = self._hist[-1][0]
        if self._fs is None:
            self.car.send(a[0], self.throttle_pct(a[1]))
        else:
            cmd = self._fs.command(float(a[0]), self.throttle_pct(a[1]), self.car.v)
            if cmd is not None:
                self.car.send(*cmd)
        for _ in range(self.n_sub):
            self.car.step(self.physics_dt)
            if self._fs is not None:
                self._fs.physics(self.car, self.physics_dt)
        self._steps += 1
        self._t = self._steps * self.control_dt
        if self.polite > 0 and self.movers:
            car_xy = np.array(self.car.pose[:2])
            for m in self.movers:
                if hasattr(m, "update"):
                    m.update(self.control_dt, car_xy)
        self._hist = self._hist[1:] + [[float(a[0]), float(a[1])]]

        x, y, _ = self.car.pose
        self._idx, s, _ = self.course.project(np.array([x, y]), hint=self._idx)
        ds = s - self._s
        self._s = s
        self._s_max = max(self._s_max, s)

        collided = self._collided()
        success = s >= self.course.length - 0.2
        reward = self.rcfg.progress * ds + self.rcfg.steer_change * abs(a[0] - prev_steer)
        if self.rcfg.near_mover and self.movers and not collided and self._near_mover():
            reward += self.rcfg.near_mover
        if collided:
            reward += self.rcfg.collision
        elif success:
            reward += self.rcfg.finish
        terminated = collided or success
        truncated = (not terminated) and (self._steps >= self.max_steps or self._s_max - s > 1.0)

        obs = self._obs()
        info = self._info(collided=collided, success=success)
        if self.render_mode == "human":
            self.render()
        return obs, float(reward), terminated, truncated, info

    def _info(self, collided: bool, success: bool) -> dict:
        return {
            "s": self._s,
            "progress": self._s / self.course.length,
            "course_length": self.course.length,
            "speed": self.car.v,
            "collision": collided,
            "success": success,
            "min_range": float(self._last_scan.min()) if hasattr(self, "_last_scan") else np.nan,
            "latency": self.params.latency,
            "hit_mover": bool(collided and getattr(self, "_hit_mover", False)),
            "n_movers": len(self.movers),
        }

    # ---------------------------------------------------------------- render
    def render(self):
        import matplotlib
        if self.render_mode == "rgb_array":
            matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection

        if self._fig is None:
            self._fig, self._ax = plt.subplots(figsize=(6, 6))
        ax = self._ax
        ax.clear()
        ax.add_collection(LineCollection(self.course.walls, colors="k", linewidths=1.5))
        if len(self.course.obstacles):
            ax.add_collection(LineCollection(self.course.obstacles, colors="tab:brown", linewidths=1.5))
        if self.movers:
            ax.add_collection(LineCollection(all_segments(self.movers, self._t), colors="tab:orange", linewidths=2.0))
        ax.plot(*self.course.centerline.T, ":", color="0.7", lw=0.8)
        fp = self._footprint()
        ax.fill(fp[:, 0], fp[:, 1], color="tab:red", alpha=0.6)
        origin, th = self._lidar_origin()
        from .obs import beam_centers
        ang = th + beam_centers(self.n_beams)
        r = self._last_scan
        ends = origin + np.stack([np.cos(ang), np.sin(ang)], 1) * r[:, None]
        ax.add_collection(LineCollection(np.stack([np.repeat(origin[None], len(r), 0), ends], 1),
                                         colors="tab:blue", linewidths=0.5, alpha=0.5))
        x, y, _ = self.car.pose
        ax.set_xlim(x - 2.5, x + 2.5)
        ax.set_ylim(y - 2.5, y + 2.5)
        ax.set_aspect("equal")
        ax.set_title(f"step {self._steps}  v={self.car.v:.2f} m/s  progress={self._s / self.course.length:.0%}")
        self._fig.canvas.draw()
        if self.render_mode == "human":
            plt.pause(0.001)
            return None
        return np.asarray(self._fig.canvas.buffer_rgba())[..., :3].copy()

    def close(self):
        if self._fig is not None:
            import matplotlib.pyplot as plt
            plt.close(self._fig)
            self._fig = None
