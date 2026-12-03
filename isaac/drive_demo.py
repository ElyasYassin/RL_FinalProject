"""Build the LEGO car and a course in Isaac Sim, export them, and drive the course.

  isaac\\run.bat isaac\\drive_demo.py --seed 7 --controller pursuit
  isaac\\run.bat isaac\\drive_demo.py --seed 7 --controller ftg --no-render

Outputs
  isaac/assets/   lego_car.usd, track_<preset>_<seed>.usd, scene_<preset>_<seed>.usda,
                  textures/vct_tile.png        (open scene_*.usda in Isaac Sim)
  isaac/exports/  *.usdz                        (single-file packages of the same)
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
ap.add_argument("--course", default="train", help="train | narrow | empty")
ap.add_argument("--controller", default="pursuit", help="pursuit | ftg")
ap.add_argument("--seconds", type=float, default=60.0, help="time limit")
ap.add_argument("--no-render", action="store_true", help="physics only, no images")
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=720)
ap.add_argument("--fps", type=int, default=15)
ap.add_argument("--out", default=None)
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({
    "headless": True,
    "width": args.width,
    "height": args.height,
    "anti_aliasing": 3,
    "extra_args": ["--/app/vulkan=false", "--/app/viewport/grid/enabled=false",
                   "--/persistent/app/viewport/displayOptions=0"],
})

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils  # noqa: E402

from legocar.courses import generate_course  # noqa: E402
from legocar.dynamics import CarModel  # noqa: E402
from legocar.ftg import follow_the_gap  # noqa: E402
from legocar.geometry import cull_segments, rect_corners, rect_hits_segments  # noqa: E402
from legocar.obs import beam_centers, bin_scan  # noqa: E402
from legocar.params import NOMINAL  # noqa: E402
from legocar.pursuit import PurePursuit, planned_path  # noqa: E402

import lego_car  # noqa: E402
import track as track_mod  # noqa: E402
from usd_helpers import curve, preview_material  # noqa: E402

THROTTLE_RANGE = (30.0, 60.0)
CONTROL_DT = 0.1
N_BEAMS, N_RAW, OBS_MAX = 36, 180, 3.0
RAW_OFFSETS = -np.pi + (np.arange(N_RAW) + 0.5) * (2 * np.pi / N_RAW)


def throttle_pct(a):
    lo, hi = THROTTLE_RANGE
    return lo + (float(np.clip(a, -1, 1)) + 1.0) * 0.5 * (hi - lo)


def start_pose(course):
    i0 = int(np.searchsorted(course.s, 0.35))
    x, y = course.centerline[i0]
    return float(x), float(y), float(course.tangent[i0])


def collided(course, x, y, th):
    near = cull_segments(course.segments, np.array([x, y]), 0.3)
    return rect_hits_segments(rect_corners(x, y, th, NOMINAL.length, NOMINAL.width), near)


# ------------------------------------------------------------------ assets
def build_assets(course, tag):
    assets = HERE / "assets"
    exports = HERE / "exports"
    assets.mkdir(exist_ok=True)
    exports.mkdir(exist_ok=True)
    car = assets / "lego_car.usd"
    trk = assets / f"track_{tag}.usd"
    scene = assets / f"scene_{tag}.usda"
    for p in (car, trk, scene):
        if p.exists():
            p.unlink()
    lego_car.build_car(str(car))
    track_mod.build_track(str(trk), course)
    track_mod.build_scene(str(scene), "./" + car.name, "./" + trk.name, start_pose(course))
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
def run_2d(course, controller_name, seconds):
    """Same controller and actuator model, kinematic 2D car (the training simulator)."""
    p = NOMINAL.with_(latency_jitter=0.0)
    car = CarModel(p, np.random.default_rng(0))
    x, y, th = start_pose(course)
    car.reset(x, y, th)
    pp = PurePursuit(planned_path(course))
    traj = []
    from legocar.geometry import raycast
    for k in range(int(seconds / CONTROL_DT)):
        x, y, th = car.pose
        if controller_name == "pursuit":
            a = pp(x, y, th)
        else:
            c, s = np.cos(th), np.sin(th)
            o = np.array([x + c * p.lidar_x, y + s * p.lidar_x])
            r = raycast(o, th + RAW_OFFSETS, course.segments, p.lidar_max_range)
            a, _ = follow_the_gap(beam_centers(N_BEAMS), bin_scan(RAW_OFFSETS, r, N_BEAMS, OBS_MAX))
        car.send(a[0], throttle_pct(a[1]))
        for _ in range(10):
            car.step(0.01)
        x, y, th = car.pose
        traj.append((k * CONTROL_DT, x, y, th, car.v))
        if collided(course, x, y, th) or course.project(np.array([x, y]))[1] >= course.length - 0.2:
            break
    return np.array(traj)


# ------------------------------------------------------------------ main
def main():
    rng = np.random.default_rng(args.seed)
    course = generate_course(rng, args.course)
    tag = f"{args.course}_{args.seed}"
    out = Path(args.out) if args.out else HERE / "out" / f"{tag}_{args.controller}"
    (out / "frames").mkdir(parents=True, exist_ok=True)
    for f in (out / "frames").glob("*.png"):
        f.unlink()

    t0 = time.time()
    car_p, trk_p, scene_p, usdz_scene, usdz_car, usdz_ok = build_assets(course, tag)
    exports = [verify_export(p) for p in (car_p, scene_p, usdz_scene)]
    print(f"[demo] assets built in {time.time() - t0:.1f}s, usdz ok={usdz_ok}", flush=True)
    for e in exports:
        print("[demo] export", e, flush=True)

    ctx = omni.usd.get_context()
    ctx.open_stage(str(scene_p))
    for _ in range(10):
        app.update()
    stage = ctx.get_stage()

    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.utils.types import ArticulationAction
    from omni.physx import get_physx_scene_query_interface

    render = not args.no_render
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
    model = CarModel(p, np.random.default_rng(args.seed))
    model.reset(*start_pose(course))
    pp = PurePursuit(planned_path(course))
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
        c, s = np.cos(th), np.sin(th)
        o = (x + c * p.lidar_x, y + s * p.lidar_x, lego_car.LIDAR_Z)
        r = np.empty(N_RAW)
        for k, a in enumerate(th + RAW_OFFSETS):
            hit = sqi.raycast_closest(o, (float(np.cos(a)), float(np.sin(a)), 0.0), p.lidar_max_range)
            r[k] = hit["distance"] if hit["hit"] else p.lidar_max_range
        r = r + rng.normal(0, 1, N_RAW) * p.lidar_sigma(r)
        return bin_scan(RAW_OFFSETS, r, N_BEAMS, OBS_MAX)

    def on_physics(dt):
        if state["done"]:
            art.apply_action(ArticulationAction(joint_velocities=np.zeros(4), joint_indices=i_wheel))
            return
        x, y, th, pos = pose()
        if state["t"] >= state["next_ctrl"] - 1e-9:
            state["next_ctrl"] += CONTROL_DT
            scan = lidar_scan(x, y, th)
            state["scan"] = scan
            if args.controller == "pursuit":
                a = pp(x, y, th)
            else:
                a, _ = follow_the_gap(beam_centers(N_BEAMS), scan)
            state["action"] = a
            model.send(a[0], throttle_pct(a[1]))
            vel = art.get_linear_velocity()
            state["idx"], s_now, lat = course.project(np.array([x, y]), hint=state["idx"])
            state["traj"].append((state["t"], x, y, th, float(np.hypot(vel[0], vel[1])), model.v, float(a[0]), float(a[1]), s_now, float(pos[2])))
            if collided(course, x, y, th):
                state["done"] = "collision"
            elif s_now >= course.length - 0.2:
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
        world.play()

    # ---------------------------------------------------------- drive
    frame = 0
    eye_s = None
    t_wall = time.time()
    while state["done"] is None and app.is_running():
        if render:
            x, y, th, _ = pose()
            d = np.array([np.cos(th), np.sin(th)])
            eye = np.array([x, y]) - 0.95 * d
            tgt = np.array([x, y]) + 0.35 * d
            eye3 = np.array([eye[0], eye[1], 0.50])
            tgt3 = np.array([tgt[0], tgt[1], 0.05])
            eye_s = eye3 if eye_s is None else 0.85 * eye_s + 0.15 * eye3
            set_camera_view(eye=eye_s.tolist(), target=tgt3.tolist(), camera_prim_path=cam_path)
            world.step(render=True)
            capture_viewport_to_file(vp, str(out / "frames" / f"f_{frame:05d}.png"))
            frame += 1
        else:
            world.step(render=False)
    sim_t = state["t"]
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
    ref = run_2d(course, args.controller, args.seconds)
    # lateral deviation: for each Isaac sample, distance to the nearest point of the 2D path
    dev = np.min(np.linalg.norm(traj[:, None, 1:3] - ref[None, :, 1:3], axis=2), axis=1) if len(ref) and len(traj) else np.array([np.nan])
    log = {
        "course": args.course, "seed": args.seed, "controller": args.controller,
        "result": state["done"], "sim_time_s": round(sim_t, 2),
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
    np.savez(out / "traj.npz", isaac=traj, ref2d=ref, centerline=course.centerline, walls=course.walls,
             obstacles=course.obstacles)
    print("[demo] log", json.dumps(log), flush=True)


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    sys.stdout.flush()
finally:
    app.close()
