"""Build the LEGO car and a course in Isaac Sim, export them, and drive the course.

  isaac\\run.bat isaac\\drive_demo.py --seed 7 --controller pursuit
  isaac\\run.bat isaac\\drive_demo.py --seed 7 --controller ftg --no-render
  isaac\\run.bat isaac\\drive_demo.py --course real_a --controller policy --policy policies/ppo_all_seed0_nospeed.onnx

A trained policy (--controller policy) runs through legocar.deploy exactly as on the Pi:
raw scan in STL-19P degrees -> ObsBuilder -> OnnxPolicy -> to_command. --trial k adds the
training env's start-pose noise (and its own noise seeds), for repeated trials on one course.

Outputs
  isaac/assets/   lego_car.usd, track_<preset>_<seed>.usd, scene_<preset>_<seed>.usda,
                  textures/vct_tile.png        (open scene_*.usda in Isaac Sim)
  isaac/exports/  *.usdz                        (single-file packages of the same)
                  (--assets-dir D puts both in D and D/exports instead; the loop and eval scripts
                  use one per run folder, so they can run at the same time)
  isaac/out/<run>/ hero_*.png, frames/, drive.mp4, overview.png, log.json, traj.npz

The car is commanded through the same actuator model as the 2D simulator
(legocar.dynamics.CarModel: BLE latency, steering rate, calibrated throttle->speed
lag and braking). PhysX then moves the articulated car on its wheels.

Rendering note: on NVIDIA driver 610.88 Isaac Sim 5.1 crashes in the Vulkan renderer,
and replicator annotators return black frames under DirectX 12. This script runs RTX
on DirectX 12 and saves frames through viewport capture, which works.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--course", default="train", help="train | narrow | empty | hallway | tight | real_a | real_b")
ap.add_argument("--floor", default="vct", help="vct | checker | concrete | wood | carpet | asphalt (visual only)")
ap.add_argument("--hold", type=float, default=None,
                help="with --gui: seconds to show the result before exiting (default: wait for the window to close)")
ap.add_argument("--controller", default="pursuit", help="pursuit | ftg | policy")
ap.add_argument("--policy", default=None, help="ONNX file for --controller policy (its .json must sit next to it)")
ap.add_argument("--trial", type=int, default=-1,
                help="-1: start on the centerline; k >= 0: start-pose noise as in env.reset(), seeded by k")
ap.add_argument("--seconds", type=float, default=60.0, help="time limit")
ap.add_argument("--no-render", action="store_true", help="physics only, no images")
ap.add_argument("--gui", action="store_true",
                help="open the Isaac Sim window and drive in real time with a chase camera (no stills or video)")
ap.add_argument("--gui-wait", type=float, default=10.0, help="seconds parked before driving, with --gui")
ap.add_argument("--movers", type=int, default=0,
                help="carts that slide back and forth across the corridor (isaac/movers.py); never seen in training")
ap.add_argument("--mover-speed", type=float, default=0.15, help="peak cart speed, m/s (the car drives 0.21-0.52)")
ap.add_argument("--walkers", type=int, default=0,
                help="carts that walk back and forth ALONG the corridor, like a person in a hallway (legocar/movers.py)")
ap.add_argument("--walker-speed", type=float, default=0.18, help="walking cart speed, m/s")
ap.add_argument("--guard", nargs="?", const="stop", default=None, choices=("stop", "recover"),
                help="front guard after the controller (legocar/guard.py). stop (the default with a bare --guard): "
                     "slow to 30 %% when something is in the path within 0.45 m of the bumper, stop within 0.15 m. "
                     "recover: then wait for moving things, drive round on a free arc, or back up")
ap.add_argument("--plain", action="store_true",
                help="no furnished room around the course when rendering (the room is visual only either way)")
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=720)
ap.add_argument("--fps", type=int, default=15)
ap.add_argument("--out", default=None)
ap.add_argument("--assets-dir", default=None,
                help="build the USD assets here (with exports/ inside) instead of isaac/assets and isaac/exports; "
                     "give each run its own when several run at once, or they overwrite each other's files")
args = ap.parse_args()
if args.controller not in ("pursuit", "ftg", "policy"):
    ap.error(f"unknown controller {args.controller!r}")
if args.controller == "policy" and not args.policy:
    ap.error("--controller policy needs --policy <file.onnx>")
if args.floor not in ("vct", "checker", "concrete", "wood", "carpet", "asphalt"):   # = floors.KINDS
    ap.error(f"unknown floor {args.floor!r}")

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({
    "headless": not args.gui,
    "width": args.width,
    "height": args.height,
    "anti_aliasing": 3,
    "extra_args": ["--/app/vulkan=false", "--/app/viewport/grid/enabled=false",
                   "--/persistent/app/viewport/displayOptions=0"],
})

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils  # noqa: E402

from legocar.courses import REAL_COURSES, CourseConfig, generate_course  # noqa: E402
from legocar.deploy import ObsBuilder, OnnxPolicy, car_to_raw_degrees  # noqa: E402
from legocar.dynamics import CarModel  # noqa: E402
from legocar.ftg import follow_the_gap  # noqa: E402
from legocar.guard import FrontGuard, GuardConfig, RecoveryGuard, ReversibleCarModel  # noqa: E402
from legocar.geometry import cull_segments, rect_corners, rect_hits_segments  # noqa: E402
from legocar.obs import beam_centers, bin_scan  # noqa: E402
from legocar.params import NOMINAL  # noqa: E402
from legocar.pursuit import PurePursuit, planned_path  # noqa: E402

import floors  # noqa: E402
import footprint  # noqa: E402
import lego_car  # noqa: E402
import movers as movers_mod  # noqa: E402
import room as room_mod  # noqa: E402
import track as track_mod  # noqa: E402
from usd_helpers import curve, preview_material  # noqa: E402

# Isaac-only course presets (legocar.courses is unchanged). "tight": hairpin-like arcs, radius
# 0.45-0.65 m over 85-130 deg; the car's minimum turning radius is 0.6 m, so it must use the width.
EXTRA_COURSES = {
    "tight": CourseConfig(width=(0.95, 1.2), straight=(0.5, 1.2), arc_radius=(0.45, 0.65),
                          arc_angle_deg=(85.0, 130.0), length=(8.0, 11.0), obstacle_density=0.12),
}
THROTTLE_RANGE = (30.0, 60.0)
CONTROL_DT = 0.1
N_BEAMS, N_RAW, OBS_MAX = 36, 180, 3.0
RAW_OFFSETS = -np.pi + (np.arange(N_RAW) + 0.5) * (2 * np.pi / N_RAW)
# The policy path gets the scan as the STL-19P reports it (degrees, clockwise, offset by
# FORWARD_DEG) and converts back through legocar.deploy, as the Pi does. Any value works:
# scripts/eval_onnx_sim.py shows the round trip reproduces the simulator's observation exactly.
FORWARD_DEG = 137.0
RAW_DEG = car_to_raw_degrees(RAW_OFFSETS, FORWARD_DEG)
POLICY = OnnxPolicy(args.policy) if args.controller == "policy" else None
# Furnished room (isaac/room.py) whenever something is rendered. It has no colliders, so the
# lidar and the physics are identical with or without it; physics-only runs skip it.
ROOM = (args.gui or not args.no_render) and not args.plain
ROOM_INFO = {}
CHASE = (1.0, 0.9, 0.5) if ROOM else (0.95, 0.50, 0.35)   # back, height, look-ahead (m); higher over 0.508 m boards


def throttle_pct(a):
    lo, hi = THROTTLE_RANGE
    return lo + (float(np.clip(a, -1, 1)) + 1.0) * 0.5 * (hi - lo)


def start_pose(course, rng=None):
    """Centerline at s = 0.35 m; with rng, the same pose noise as LegoCarEnv.reset()."""
    i0 = int(np.searchsorted(course.s, 0.35))
    th = float(course.tangent[i0])
    if rng is None:
        x, y = course.centerline[i0]
        return float(x), float(y), th
    th0 = th + rng.uniform(-0.15, 0.15)
    n = np.array([-np.sin(th), np.cos(th)])
    xy = course.centerline[i0] + n * rng.uniform(-0.1, 0.1) * course.width
    return float(xy[0]), float(xy[1]), float(th0)


def make_guard(p):
    """The guard protects Isaac's car as it is: its wheel colliders reach 0.126 m sideways."""
    if not args.guard:
        return None
    return {"stop": FrontGuard, "recover": RecoveryGuard}[args.guard](p, GuardConfig(wheels=footprint.WHEEL_CIRCLES))


def car_model_class():
    """recover can back up, so it needs the car model that drives backwards (a placeholder: reverse
    isn't measured on the real car). Forwards it is identical to CarModel."""
    return ReversibleCarModel if args.guard == "recover" else CarModel


def make_controller(course):
    """ctrl(x, y, th, raw_ranges, speed) -> action [steer, throttle] in [-1, 1]. Fresh state per call."""
    if args.controller == "pursuit":
        pp = PurePursuit(planned_path(course))
        return lambda x, y, th, r, v: pp(x, y, th)
    if args.controller == "ftg":
        return lambda x, y, th, r, v: follow_the_gap(beam_centers(N_BEAMS), bin_scan(RAW_OFFSETS, r, N_BEAMS, OBS_MAX))[0]
    builder = ObsBuilder(POLICY.include_speed, FORWARD_DEG)

    def ctrl(x, y, th, r, v):
        obs = builder.build(RAW_DEG, r, v if POLICY.include_speed else None)
        a = POLICY(obs)
        builder.record(a)
        return np.asarray(a, dtype=np.float64)
    return ctrl


# Touching = the 2D rectangle or one of Isaac's wheel colliders (isaac/footprint.py).
assert (footprint.WHEELBASE, footprint.TRACK, footprint.WHEEL_R) == (lego_car.WHEELBASE, lego_car.TRACK, lego_car.WHEEL_R)
touching = footprint.touching


def collided(course, x, y, th):
    return touching(cull_segments(course.segments, np.array([x, y]), 0.3), x, y, th)


def hits_mover(movers, t, x, y, th):
    return touching(movers_mod.all_segments(movers, t), x, y, th)


def mover_contact(movers, t, x, y, th, prev):
    """Who moved into whom when car and cart touch: "cart_into_car" if the car where it was one step
    earlier (prev = x, y, th) already touches the cart where it is now, else "car_into_cart". Returns
    (kind, the nearest cart's centre [x, y] in the car frame)."""
    segs = movers_mod.all_segments(movers, t)
    kind = "cart_into_car" if touching(segs, *prev) else "car_into_cart"
    c, s = np.cos(th), np.sin(th)
    rel = np.array([m.center(t) for m in movers]) - np.array([x, y])
    fx, fy = rel[:, 0] * c + rel[:, 1] * s, -rel[:, 0] * s + rel[:, 1] * c
    k = int(np.argmin(np.hypot(fx, fy)))
    return kind, [round(float(fx[k]), 3), round(float(fy[k]), 3)]


# ------------------------------------------------------------------ assets
def build_assets(course, tag, start):
    assets = Path(args.assets_dir) if args.assets_dir else HERE / "assets"
    exports = assets / "exports" if args.assets_dir else HERE / "exports"
    assets.mkdir(parents=True, exist_ok=True)
    exports.mkdir(exist_ok=True)
    car = assets / "lego_car.usd"
    trk = assets / f"track_{tag}.usd"
    scene = assets / f"scene_{tag}.usda"
    for p in (car, trk, scene):
        if p.exists():
            p.unlink()
    lego_car.build_car(str(car))
    floor_rel, floor_rough = floors.ensure_floor(str(assets), args.floor)
    extra, wall_h = [], track_mod.WALL_H
    if ROOM:
        room_p = assets / f"room_{tag}.usd"
        if room_p.exists():
            room_p.unlink()
        ROOM_INFO.update(room_mod.build_room(str(room_p), course, seed=args.seed, floor_tex="./" + floor_rel,
                                             floor_roughness=floor_rough))
        extra.append(("/World/Room", "./" + room_p.name))
        if args.course in REAL_COURSES:
            wall_h = room_mod.BOARD_H      # the real boards, as in data/courses/README.md
    track_mod.build_track(str(trk), course, texture_rel=floor_rel, wall_h=wall_h, floor_roughness=floor_rough)
    if ROOM and args.course in REAL_COURSES:
        st = Usd.Stage.Open(str(trk))
        room_mod.dress_real_course(st, "/Track", REAL_COURSES[args.course])
        st.GetRootLayer().Save()
    track_mod.build_scene(str(scene), "./" + car.name, "./" + trk.name, start, extra_refs=extra)
    if ROOM:
        st = Usd.Stage.Open(str(scene))
        room_mod.indoor_lighting(st)
        st.GetRootLayer().Save()
    # single-file packages
    usdz_scene = exports / f"scene_{tag}.usdz"
    usdz_car = exports / "lego_car.usdz"
    for p in (usdz_scene, usdz_car):
        if p.exists():
            p.unlink()
    ok1 = UsdUtils.CreateNewUsdzPackage(str(scene), str(usdz_scene))
    ok2 = UsdUtils.CreateNewUsdzPackage(str(car), str(usdz_car))
    return car, trk, scene, usdz_scene, usdz_car, bool(ok1 and ok2)


def verify_export(path):
    """Reopen an exported file in a fresh stage and report what it contains."""
    st = Usd.Stage.Open(str(path))
    prims = list(st.Traverse())
    return {
        "file": Path(path).name,
        "prims": len(prims),
        "rigid_bodies": sum(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in prims),
        "joints": sum(p.IsA(UsdPhysics.Joint) for p in prims),
        "colliders": sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in prims),
        "articulation_root": any(p.HasAPI(UsdPhysics.ArticulationRootAPI) for p in prims),
        "meshes": sum(p.IsA(UsdGeom.Mesh) for p in prims),
    }


# ------------------------------------------------------------------ 2D reference run
def run_2d(course, start, seconds, movers=()):
    """Same controller and actuator model, kinematic 2D car (the training simulator), same moving carts."""
    p = NOMINAL.with_(latency_jitter=0.0)
    car = car_model_class()(p, np.random.default_rng(0))
    car.reset(*start)
    ctrl = make_controller(course)
    guard = make_guard(p)
    traj = []
    from legocar.geometry import raycast
    for k in range(int(seconds / CONTROL_DT)):
        x, y, th = car.pose
        c, s = np.cos(th), np.sin(th)
        o = np.array([x + c * p.lidar_x, y + s * p.lidar_x])
        t = k * CONTROL_DT
        segs = np.concatenate([course.segments, movers_mod.all_segments(movers, t)]) if movers else course.segments
        r = raycast(o, th + RAW_OFFSETS, segs, p.lidar_max_range)
        a = ctrl(x, y, th, r, car.v)
        st, thr = float(a[0]), throttle_pct(a[1])
        if guard:
            st, thr, _ = guard(st, thr, RAW_OFFSETS, r, t)
        car.send(st, thr)
        for _ in range(10):
            car.step(0.01)
        x, y, th = car.pose
        traj.append((t, x, y, th, car.v))
        if (collided(course, x, y, th) or hits_mover(movers, t + CONTROL_DT, x, y, th)
                or course.project(np.array([x, y]))[1] >= course.length - 0.2):
            break
    return np.array(traj)


# ------------------------------------------------------------------ main
def main():
    rng = np.random.default_rng(args.seed)
    course = generate_course(rng, EXTRA_COURSES.get(args.course, args.course))
    tag = args.course if args.course in REAL_COURSES else f"{args.course}_{args.seed}"
    if args.trial >= 0:   # separate streams, so trial k is reproducible and differs from trial k+1
        start = start_pose(course, np.random.default_rng(10_000 + args.trial))
        rng = np.random.default_rng(20_000 + args.trial)
    else:
        start = start_pose(course)
    movers = movers_mod.place_movers(course, args.movers, args.mover_speed,
                                     np.random.default_rng(40_000 + max(args.trial, 0)))
    if args.movers and len(movers) < args.movers:
        print(f"[demo] only {len(movers)} of {args.movers} movers fit on this course", flush=True)
    walkers = movers_mod.place_walkers(course, args.walkers, args.walker_speed,
                                       np.random.default_rng(50_000 + max(args.trial, 0)))
    if args.walkers and len(walkers) < args.walkers:
        print(f"[demo] only {len(walkers)} of {args.walkers} walkers fit on this course", flush=True)
    n_cross = len(movers)
    movers = movers + walkers                 # from here on both kinds are just "movers" (segments over time)
    ctrl_name = Path(args.policy).stem if POLICY else args.controller
    run_name = (f"{tag}_{ctrl_name}" + (f"_m{n_cross}" if n_cross else "") + (f"_w{len(walkers)}" if walkers else "")
                + (f"_t{args.trial}" if args.trial >= 0 else ""))
    out = Path(args.out) if args.out else HERE / "out" / run_name
    (out / "frames").mkdir(parents=True, exist_ok=True)
    for f in (out / "frames").glob("*.png"):
        f.unlink()

    t0 = time.time()
    car_p, trk_p, scene_p, usdz_scene, usdz_car, usdz_ok = build_assets(course, tag, start)
    exports = [verify_export(p) for p in (car_p, scene_p, usdz_scene)]
    print(f"[demo] assets built in {time.time() - t0:.1f}s, usdz ok={usdz_ok}", flush=True)
    for e in exports:
        print("[demo] export", e, flush=True)

    ctx = omni.usd.get_context()
    ctx.open_stage(str(scene_p))
    for _ in range(10):
        app.update()
    stage = ctx.get_stage()
    mover_ops = movers_mod.author_movers(stage, movers)   # before World(): physics parses them at reset

    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.utils.types import ArticulationAction
    from omni.physx import get_physx_scene_query_interface

    render = args.gui or not args.no_render
    world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 240.0,
                  rendering_dt=1.0 / args.fps if render else 1.0 / 240.0)
    art = SingleArticulation("/World/LegoCar", name="lego_car")
    world.reset()
    art.initialize()
    dof = art.dof_names
    i_steer = np.array([dof.index(n) for n in lego_car.JOINTS["steer"]])
    i_wheel = np.array([dof.index(n) for n in lego_car.JOINTS["wheel"]])
    print("[demo] dofs", dof, flush=True)

    p = NOMINAL
    model = car_model_class()(p, np.random.default_rng(args.seed if args.trial < 0 else 30_000 + args.trial))
    model.reset(*start)
    ctrl = make_controller(course)
    guard = make_guard(p)
    guard_steps = {}
    sqi = get_physx_scene_query_interface()
    L, T, R = lego_car.WHEELBASE, lego_car.TRACK, lego_car.WHEEL_R
    wheel_y = np.array([T / 2, -T / 2, T / 2, -T / 2])
    is_front = np.array([True, True, False, False])

    state = {"t": 0.0, "next_ctrl": 0.0, "traj": [], "done": None, "idx": None, "scan": None, "action": [0, -1]}

    def pose():
        pos, q = art.get_world_pose()
        w, x, y, z = q
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return float(pos[0]), float(pos[1]), float(yaw), pos

    def lidar_scan(x, y, th):
        """Raw ranges at RAW_OFFSETS (car frame), with datasheet noise; too-close returns read 0 as on the sensor."""
        c, s = np.cos(th), np.sin(th)
        o = (x + c * p.lidar_x, y + s * p.lidar_x, lego_car.LIDAR_Z)
        r = np.empty(N_RAW)
        for k, a in enumerate(th + RAW_OFFSETS):
            hit = sqi.raycast_closest(o, (float(np.cos(a)), float(np.sin(a)), 0.0), p.lidar_max_range)
            r[k] = hit["distance"] if hit["hit"] else p.lidar_max_range
        r = r + rng.normal(0, 1, N_RAW) * p.lidar_sigma(r)
        return np.where(r < p.lidar_min_range, 0.0, r)

    def on_physics(dt):
        if state["done"]:
            art.apply_action(ArticulationAction(joint_velocities=np.zeros(4), joint_indices=i_wheel))
            return
        x, y, th, pos = pose()
        for m, (op, rop) in zip(movers, mover_ops):    # kinematic carts follow their USD transform
            c = m.center(state["t"])
            op.Set(Gf.Vec3d(float(c[0]), float(c[1]), 0.0))
            if isinstance(m, movers_mod.Walker):          # walkers turn with the corridor
                rop.Set(Gf.Vec3f(0.0, 0.0, float(np.degrees(m.heading_at(state["t"])))))
        # contacts, every physics step (a short scrape fits between two control steps)
        part = collided(course, x, y, th)
        mpart = None if part else hits_mover(movers, state["t"], x, y, th)
        if part or mpart:
            state["done"], state["hit_part"] = "collision", part or mpart
            s_hit = course.project(np.array([x, y]), hint=state["idx"])[1]
            vel = art.get_linear_velocity()
            state["traj"].append((state["t"], x, y, th, float(np.hypot(vel[0], vel[1])), model.v, float(state["action"][0]), float(state["action"][1]),
                                  s_hit, float(pos[2])))
            if mpart:
                state["hit_mover"] = True
                state["mover_contact"] = mover_contact(movers, state["t"], x, y, th, state.get("prev_pose", (x, y, th)))
            print(f"[demo] collision at t={state['t']:.2f}s: {state['hit_part']}"
                  + (" touched a cart" if mpart else " touched a wall or box"), flush=True)
            return
        state["prev_pose"] = (x, y, th)
        if state["t"] >= state["next_ctrl"] - 1e-9:
            state["next_ctrl"] += CONTROL_DT
            raw = lidar_scan(x, y, th)
            state["scan"] = bin_scan(RAW_OFFSETS, raw, N_BEAMS, OBS_MAX)
            vel = art.get_linear_velocity()
            v_fwd = float(vel[0] * np.cos(th) + vel[1] * np.sin(th))   # what a wheel encoder would report
            a = ctrl(x, y, th, raw, v_fwd)
            state["action"] = a
            st, thr = float(a[0]), throttle_pct(a[1])
            if guard:
                st, thr, ginfo = guard(st, thr, RAW_OFFSETS, raw, state["t"])
                gs = ginfo["state"] + (f" ({ginfo['reason']})" if ginfo.get("reason") else "")
                guard_steps[ginfo["state"]] = guard_steps.get(ginfo["state"], 0) + 1
                quiet = {"go", "slow", "assist"}
                if gs != state.get("guard_state") and not (gs in quiet and state.get("guard_state", "go") in quiet):
                    j = ginfo["index"]
                    print(f"[demo] guard {gs} at t={state['t']:.1f}s: steer {st:+.2f}, throttle {thr:+.0f} %, path free "
                          f"{ginfo['d_path']:.2f} m" + (f" (beam {np.rad2deg(RAW_OFFSETS[j]):+.0f} deg, {raw[j]:.3f} m)"
                                                         if j is not None else ""), flush=True)
                state["guard_state"] = gs
            model.send(st, thr)
            state["idx"], s_now, lat = course.project(np.array([x, y]), hint=state["idx"])
            state["traj"].append((state["t"], x, y, th, float(np.hypot(vel[0], vel[1])), model.v, float(a[0]), float(a[1]), s_now, float(pos[2])))
            if s_now >= course.length - 0.2:
                state["done"] = "success"
            elif state["t"] > args.seconds:
                state["done"] = "timeout"
        model.step(dt)
        state["t"] += dt
        # actuator targets: Ackermann steering and per-wheel speeds
        kappa = model.steer * p.max_curvature * p.steer_gain
        v = model.v
        if abs(kappa) < 1e-4:
            steer = np.zeros(2)
            w = np.full(4, v / R)
        else:
            Rr = 1.0 / kappa
            lat_r = Rr - wheel_y                        # signed radius of each wheel's rear-axle line
            delta = np.arctan(L / lat_r)
            steer = delta[:2]
            rad = np.where(is_front, np.hypot(L, lat_r), np.abs(lat_r))
            w = v * rad / abs(Rr) / R
        art.apply_action(ArticulationAction(joint_positions=steer, joint_indices=i_steer))
        art.apply_action(ArticulationAction(joint_velocities=w, joint_indices=i_wheel))

    world.add_physics_callback("lego_ctrl", on_physics)

    vp = cam_path = None
    if render:
        from isaacsim.core.utils.viewports import set_camera_view
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        cam_path = "/World/ChaseCam"
        cam = UsdGeom.Camera.Define(stage, cam_path)
        cam.CreateFocalLengthAttr(24.0)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
        vp = get_active_viewport()
        vp.camera_path = cam_path

        def shoot(path, eye, target, settle=30):
            set_camera_view(eye=list(eye), target=list(target), camera_prim_path=cam_path)
            for _ in range(settle):
                app.update()
            capture_viewport_to_file(vp, str(path))
            for _ in range(5):
                app.update()

    if args.gui:
        # let the window and shaders come up before the car starts
        world.pause()
        x, y, th, _ = pose()
        cb, ch, ca = CHASE
        set_camera_view(eye=[x - cb * np.cos(th), y - cb * np.sin(th), ch],
                        target=[x + ca * np.cos(th), y + ca * np.sin(th), 0.05], camera_prim_path=cam_path)
        print(f"[demo] window up; driving starts in {args.gui_wait:.0f} s", flush=True)
        t_w = time.time()
        while time.time() - t_w < args.gui_wait and app.is_running():
            app.update()
        world.play()

    if render and not args.gui:
        # hero shots of the parked car (physics paused)
        world.pause()
        x, y, th, _ = pose()
        c, s = np.cos(th), np.sin(th)

        def rel(dx, dy, dz):
            return (x + c * dx - s * dy, y + s * dx + c * dy, dz)
        print("[demo] warming up renderer", flush=True)
        t_w = time.time()
        while time.time() - t_w < 45:
            app.update()
        shoot(out / "hero_front34.png", rel(0.42, 0.34, 0.24), rel(0.0, 0.0, 0.07), settle=60)
        shoot(out / "hero_side.png", rel(0.0, -0.62, 0.12), rel(0.0, 0.0, 0.07))
        shoot(out / "hero_rear34.png", rel(-0.45, 0.30, 0.28), rel(0.0, 0.0, 0.07))
        shoot(out / "hero_top.png", rel(0.0, 0.0, 0.85), rel(0.001, 0.0, 0.0))
        shoot(out / "hero_front.png", rel(0.55, 0.0, 0.10), rel(0.0, 0.0, 0.08))
        if ROOM_INFO:   # establishing shots from two room corners, eye height
            (rx0, ry0), (rx1, ry1) = ROOM_INFO["lo"], ROOM_INFO["hi"]
            mid = (0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1), 0.3)
            shoot(out / "room_sw.png", (rx0 + 0.5, ry0 + 0.5, 1.65), mid, settle=60)
            shoot(out / "room_ne.png", (rx1 - 0.5, ry1 - 0.5, 1.65), mid, settle=60)
            shoot(out / "room_start.png", rel(-0.9, -0.8, 1.7), rel(0.7, 0.0, 0.0), settle=60)   # sees over the start wall
        world.play()

    # ---------------------------------------------------------- drive
    frame = 0
    eye_s = None
    t_wall = time.time()
    while state["done"] is None and app.is_running():
        if render:
            x, y, th, _ = pose()
            d = np.array([np.cos(th), np.sin(th)])
            eye = np.array([x, y]) - CHASE[0] * d
            tgt = np.array([x, y]) + CHASE[2] * d
            eye3 = np.array([eye[0], eye[1], CHASE[1]])
            tgt3 = np.array([tgt[0], tgt[1], 0.05])
            eye_s = eye3 if eye_s is None else 0.85 * eye_s + 0.15 * eye3
            set_camera_view(eye=eye_s.tolist(), target=tgt3.tolist(), camera_prim_path=cam_path)
            world.step(render=True)
            if args.gui:            # real time: wait until the wall clock catches up with the sim clock
                lag = state["t"] - (time.time() - t_wall)
                if lag > 0:
                    time.sleep(lag)
            else:
                capture_viewport_to_file(vp, str(out / "frames" / f"f_{frame:05d}.png"))
                frame += 1
        else:
            world.step(render=False)
    sim_t = state["t"]
    if state["done"] is None:     # the window was closed mid-drive: no result (variety_loop.py stops on this)
        print("[demo] window closed during the drive; no result written", flush=True)
        return
    print(f"[demo] finished: {state['done']} at t={sim_t:.2f}s sim, {time.time() - t_wall:.1f}s wall, {frame} frames", flush=True)
    traj = np.array(state["traj"])

    if render:
        # draw the driven path and take an overview
        world.pause()
        pts = [(float(a), float(b), 0.004) for a, b in traj[:, 1:3]]
        if len(pts) >= 4:
            m = preview_material(stage, "/World/Looks/path", (0.0, 0.4, 1.0), emissive=(0.0, 0.6, 3.0))
            curve(stage, "/World/driven_path", pts, 0.012, m)
        allp = course.walls.reshape(-1, 2)
        c0 = 0.5 * (allp.min(0) + allp.max(0))
        sx, sy = allp.max(0) - allp.min(0)
        aspect = args.width / args.height
        h = 1.08 * max(sx / (2 * np.tan(np.radians(23.6))), sy * aspect / (2 * np.tan(np.radians(23.6))))
        if ROOM_INFO:   # look in from above: hide the drop ceiling
            UsdGeom.Imageable(stage.GetPrimAtPath("/World/Room/ceiling")).MakeInvisible()
        if args.gui:
            # show the whole course with the driven path; then exit after --hold s, or when the window closes
            set_camera_view(eye=[c0[0], c0[1] - 0.001, h], target=[c0[0], c0[1], 0.0], camera_prim_path=cam_path)
            print(f"[demo] result: {state['done']}. "
                  + ("Close the Isaac Sim window to exit." if args.hold is None else f"Next in {args.hold:.0f} s."), flush=True)
            t_hold = time.time()
            while app.is_running() and (args.hold is None or time.time() - t_hold < args.hold):
                app.update()
        else:
            shoot(out / "overview.png", (c0[0], c0[1] - 0.001, h), (c0[0], c0[1], 0.0), settle=60)
            for _ in range(30):
                app.update()
            # assemble the video
            n = len(list((out / "frames").glob("*.png")))
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", str(out / "frames" / "f_%05d.png"),
                   "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out / "drive.mp4")]
            try:
                subprocess.run(cmd, check=True)
                print(f"[demo] video: {out / 'drive.mp4'} ({n} frames)", flush=True)
            except Exception as e:  # noqa: BLE001
                print("[demo] ffmpeg failed:", e, flush=True)

    # ---------------------------------------------------------- compare with the 2D model
    ref = run_2d(course, start, args.seconds, movers)
    # lateral deviation: for each Isaac sample, distance to the nearest point of the 2D path
    dev = np.min(np.linalg.norm(traj[:, None, 1:3] - ref[None, :, 1:3], axis=2), axis=1) if len(ref) and len(traj) else np.array([np.nan])
    log = {
        "course": args.course, "seed": args.seed, "controller": args.controller, "floor": args.floor,
        "policy": Path(args.policy).name if POLICY else None, "trial": args.trial,
        "start_pose": [round(v, 4) for v in start],
        "result": state["done"], "hit_mover": bool(state.get("hit_mover", False)), "hit_part": state.get("hit_part"),
        "mover_contact": state.get("mover_contact"),
        "movers": [m.info() for m in movers], "sim_time_s": round(sim_t, 2),
        "guard": ({"mode": args.guard, "stops": guard.n_stops,
                   "seconds": {k: round(v * CONTROL_DT, 1) for k, v in guard_steps.items()},
                   **({"entered": dict(guard.counts)} if args.guard == "recover" else {})} if guard else {"mode": None}),
        "course_length_m": round(course.length, 2), "course_width_m": round(course.width, 2),
        "n_boxes": len(course.boxes),
        "progress": round(float(traj[-1, 8] / course.length), 3) if len(traj) else 0.0,
        "mean_speed_mps": round(float(traj[:, 4].mean()), 3) if len(traj) else 0.0,
        "mean_model_speed_mps": round(float(traj[:, 5].mean()), 3) if len(traj) else 0.0,
        "chassis_height_m": [round(float(traj[:, 9].min()), 4), round(float(traj[:, 9].max()), 4)] if len(traj) else None,
        "isaac_vs_2d_path_deviation_m": {"mean": round(float(np.mean(dev)), 3), "max": round(float(np.max(dev)), 3)},
        "2d_reference_time_s": round(float(ref[-1, 0]), 2) if len(ref) else None,
        "exports": exports, "usdz_ok": usdz_ok,
    }
    (out / "log.json").write_text(json.dumps(log, indent=2))
    mover_xy = (np.array([[m.center(t) for m in movers] for t in traj[:, 0]]) if movers and len(traj)
                else np.zeros((0, 0, 2)))
    np.savez(out / "traj.npz", isaac=traj, ref2d=ref, centerline=course.centerline, walls=course.walls,
             obstacles=course.obstacles, movers=mover_xy)
    print("[demo] log", json.dumps(log), flush=True)


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    sys.stdout.flush()
finally:
    app.close()
