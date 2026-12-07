"""T5: the car loop on the Raspberry Pi. Lidar -> observation -> ONNX policy -> guard -> hub, once per scan.

    python3 pi/car_loop.py --dry-run --seconds 20                 # lidar + policy + guard, nothing sent
    python3 pi/car_loop.py --policy policies/ppo_all_seed0_nospeed.onnx --guard recover --seconds 30

Everything between the scan and the command is legocar/deploy.py (coord/INTERFACES.md) and
legocar/guard.py, the same code the 2D and Isaac evaluations ran. Safety:
- no new scan for 0.3 s -> stop command (watchdog); none for 1.5 s -> stop and quit;
- dead end (the guard stuck, or no progress for 10 s while it keeps stopping the car): pi/turnaround.py turns
  the car round in legs of 0.3 m at 30 % (each ends 8 cm before anything), then hands back to the policy;
- pressing the hub button ends its program: the loop sees that and stops; SIGTERM stops it cleanly too;
- power on but both drive motors still for 0.6 s (pi/stall.py) -> something the lidar can't see: a row of
  phantom points is remembered at that bumper and added to every later scan, and RecoveryGuard backs up;
- any exception, Ctrl-C, or the end of --seconds -> stop and straighten (twice), then disconnect;
- --max-throttle caps the policy's 30-60 % (default 60, i.e. no cap).
Writes logs/<time>_<policy>.npz (per step: time, raw action, command sent, guard state, path distance,
hub telemetry) and, with --save-scans, every raw scan too (data/ material for T4). With --map, a map of the
room is built at the same time in its own low-priority process (pi/mapper.py): logs/<time>_<policy>_map.png,
rewritten every 5 s; the loop never waits for it.

FORWARD_DEG = 0 measured on this build (T4, data/lidar_forward/): forward is raw 0, left raw 270. A part of
the car shows up 5-7 cm away at raw 126-140 (behind the lidar, right): --ignore-sector 120-142 hides it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from legocar.deploy import ObsBuilder, OnnxPolicy, raw_to_car_angles, to_command  # noqa: E402
from dataclasses import replace  # noqa: E402

from legocar.guard import REAL_CAR, FrontGuard, RecoveryGuard  # noqa: E402
from lidar import Lidar, resample  # noqa: E402
from stall import Odometry, StallCheck, StallMemory  # noqa: E402
from turnaround import TurnAround  # noqa: E402

FORWARD_DEG = 0.0      # raw lidar angle of the nose, measured 2026-12-06 (data/lidar_forward/); was 137, a placeholder
EXTRA_COLS = ("front_dps", "yaw_rate_dps", "heading_deg", "battery_mv", "power_pct", "hub_ms")   # new hub program
STATE_CODE = {"go": 0, "slow": 1, "assist": 2, "wait": 3, "around": 4, "back": 5, "stop": 6, "watchdog": 7, "turn": 8}


def parse_sectors(specs):
    out = []
    for s in specs or []:
        a, b = (float(v) for v in s.split("-"))
        out.append((a % 360.0, b % 360.0))
    return out


def mask(raw_deg, r, sectors, min_range):
    r = np.where(r < min_range, 0.0, r)
    for a, b in sectors:
        inside = ((raw_deg - a) % 360.0) <= ((b - a) % 360.0)
        r = np.where(inside, 0.0, r)
    return r


async def main(a):
    import signal
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)   # kill -> clean stop
    pol = OnnxPolicy(a.policy)
    ob = ObsBuilder(include_speed=pol.include_speed, forward_deg=a.forward_deg, n_beams=pol.n_beams)
    gcfg = replace(REAL_CAR, slow_m=a.slow_m, stop_m=a.stop_m, resume_m=a.resume_m, route_m=a.route_m)
    guard = {"none": None, "stop": FrontGuard(cfg=gcfg), "recover": RecoveryGuard(cfg=gcfg)}[a.guard]
    sectors = parse_sectors(a.ignore_sector)
    logdir = Path(a.logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    name = f"{stamp}_{Path(a.policy).stem}_{a.guard}" + ("_dry" if a.dry_run else "")

    live_map = None
    if a.map:
        try:
            from mapper import LiveMap
            live_map = LiveMap(logdir / f"{name}_map", a.forward_deg)
        except Exception as e:              # no map is no reason not to drive
            print(f"[map] not started: {e!r}", flush=True)
    lid = Lidar(a.port).start()
    loop = asyncio.get_running_loop()
    if not await loop.run_in_executor(None, lid.wait, 3.0):
        lid.stop()
        raise SystemExit(f"no lidar scan in 3 s on {a.port} ({lid.error or 'nothing received'})")
    print(f"[car] lidar ok, {lid.rpm_hz:.1f} Hz; policy {Path(a.policy).name}, guard {a.guard}, "
          f"forward {a.forward_deg} deg, ignored sectors {sectors or 'none'}, min range {a.min_range} m", flush=True)

    hub = None
    if not a.dry_run:
        from hub import Hub
        hub = Hub(log=lambda m: print(m, flush=True), response=a.ble_confirm)
        try:
            await hub.connect(scan_timeout=a.scan_timeout)
        except RuntimeError as e:          # hub off or out of range: one line, the start-up service retries
            lid.stop()
            print(f"[hub] {e}", flush=True)
            raise SystemExit(2)
        if a.wait_button:
            # T23 start-up service: nothing moves until someone presses the hub button. The program then
            # starts (its Car() swings the steering to find its range), its telemetry begins, and we drive.
            print("[hub] connected; press the hub button to drive (press it again to stop)", flush=True)
            while not hub.n_data:
                if not hub.client.is_connected:
                    raise SystemExit("hub disconnected while waiting for the button")
                await asyncio.sleep(0.1)
            print("[hub] button pressed: driving", flush=True)
        else:
            await hub.start_program(timeout=a.ready_timeout)
        await hub.stop()
    odo, stall_check = Odometry(), StallCheck()
    stall_mem = StallMemory(forward_deg=a.forward_deg)
    use_stall = hub is not None and not a.no_stall
    n_stalls, last_thr = 0, 0.0
    turn = TurnAround(guard) if (use_stall and isinstance(guard, RecoveryGuard) and not a.no_turn) else None

    rows, scans = [], []
    t0 = time.monotonic()
    t_last_scan = t0
    last_print = -1.0
    reason = "time up"
    try:
        seen_running = False
        while time.monotonic() - t0 < a.seconds:
            if hub and hub.program_running:
                seen_running = True
            if hub and ((seen_running and hub.program_running is False) or not hub.client.is_connected):
                reason = "hub program ended (button) or BLE lost"
                break
            got = await loop.run_in_executor(None, lid.wait, 0.3)
            now = time.monotonic()
            if not got:
                if hub:
                    await hub.stop()
                rows.append([now - t0, np.nan, np.nan, 0.0, 0.0, STATE_CODE["watchdog"], np.nan, np.nan, np.nan, 0.0]
                            + [np.nan] * len(EXTRA_COLS) + [0, odo.x, odo.y, odo.yaw, np.nan, np.nan])
                last_thr = 0.0
                print(f"[car] {now - t0:6.2f}s watchdog: no scan for {now - t_last_scan:.2f} s -> stop", flush=True)
                if now - t_last_scan > 1.5:
                    reason = "lidar lost"
                    break
                continue
            t_last_scan = now
            t_scan, raw_pts, r_pts = lid.latest()
            r_pts = mask(raw_pts, r_pts, sectors, a.min_range)
            map_scan = (raw_pts, r_pts)              # before any remembered stall points are added
            stalled = 0
            if use_stall:
                odo.update(now, hub.speed_mps, hub.extra.get("heading_deg", np.nan))
                stalled = stall_check(now, last_thr, hub.extra.get("power_pct", np.nan), hub.motor_dps,
                                      hub.extra.get("front_dps", np.nan))
                if stalled:
                    n_stalls += 1
                    stall_mem.add(odo, now, stalled)
                    print(f"[car] {now - t0:6.2f}s STALL {'ahead' if stalled > 0 else 'behind'}: power on, wheels still "
                          f"for {stall_check.hold_s} s; remembering an obstacle at the {'nose' if stalled > 0 else 'rear'}",
                          flush=True)
                    if turn is not None and turn.active:
                        turn.on_stall(now - t0, odo.x, odo.y)
                    elif isinstance(guard, RecoveryGuard):
                        if stalled > 0 and guard.backups < guard.cfg.max_backups:
                            guard.backups += 1
                            guard.back_steer = 0.0
                            guard._enter("back", now - t0)
                        else:
                            guard._enter("wait", now - t0)
                pd, pr = stall_mem.raw_points(odo, now)
                if len(pd):
                    raw_pts, r_pts = np.r_[raw_pts, pd], np.r_[r_pts, pr]
            if live_map is not None:                 # the odometry is up to date here; put() never blocks
                odo_now = (odo.x, odo.y, odo.yaw) if use_stall else (np.nan, np.nan, np.nan)
                live_map.put(now - t0, odo_now, *map_scan)
            raw_deg, r = resample(raw_pts, r_pts)
            speed = hub.speed_mps if (hub and pol.include_speed) else (0.0 if pol.include_speed else None)
            obs = ob.build(raw_deg, r, speed)
            act = pol(obs)
            ob.record(act)
            steer, thr = to_command(act)
            thr = min(thr, a.max_throttle)
            info = {"state": "go", "d_path": np.inf}
            car_ang = raw_to_car_angles(raw_deg, a.forward_deg)
            out = None
            if turn is not None and turn.active:
                out = turn.step(now - t0, odo.x, odo.y, odo.yaw, car_ang, r)
                if out is None:
                    print(f"[car] {now - t0:6.2f}s turn-around done ({turn.last}, {np.degrees(turn.turned):.0f} deg)", flush=True)
                    if turn.fails >= 2:
                        if hub:
                            await hub.stop()
                        reason = "stuck, needs help (two turn-arounds in a row did not finish)"
                        break
            if out is not None:
                steer, thr, info = out
            elif guard is not None:
                steer, thr, info = guard(steer, thr, car_ang, r, now - t0)
                if turn is not None and turn.watch(now - t0, odo.x, odo.y, info["state"], info.get("reason", "")):
                    turn.start(now - t0, odo.x, odo.y, odo.yaw, car_ang, r)
                    print(f"[car] {now - t0:6.2f}s DEAD END ({info['state']} {info.get('reason', '')}): turning around "
                          f"{'left' if turn.dir > 0 else 'right'}", flush=True)
                    steer, thr, info = turn.step(now - t0, odo.x, odo.y, odo.yaw, car_ang, r)
            if hub:
                await hub.drive(steer, thr)
            last_thr = thr
            j = info.get("index")             # the scan point that limits the free path, lidar frame (x ahead, y left)
            hit = (r[j] * np.cos(car_ang[j]), r[j] * np.sin(car_ang[j])) if j is not None else (np.nan, np.nan)
            rows.append([now - t0, float(act[0]), float(act[1]), steer, thr, STATE_CODE.get(info["state"], -1),
                         float(info.get("d_path", np.inf)), hub.motor_dps if hub else np.nan,
                         hub.steer_deg if hub else np.nan, 1e3 * (time.monotonic() - t_scan)]
                        + [hub.extra.get(k, np.nan) if hub else np.nan for k in EXTRA_COLS]
                        + [stalled, odo.x, odo.y, odo.yaw, *hit])
            if a.save_scans:
                scans.append((now - t0, raw_pts.astype(np.float32), r_pts.astype(np.float32)))
            if now - t0 - last_print >= a.print_every:
                last_print = now - t0
                front = np.min(np.where(np.cos(raw_to_car_angles(raw_deg, a.forward_deg)) > 0.97, np.where(r > 0, r, 9), 9))
                print(f"[car] {now - t0:6.2f}s steer {steer:+.2f} thr {thr:+5.1f}% {info['state']:6s} "
                      f"path {min(info.get('d_path', np.inf), 9):.2f} m  front {front:.2f} m"
                      + (f"  hub {hub.motor_dps:+.0f} deg/s, steer motor {hub.steer_deg:+.0f} deg" if hub else ""), flush=True)
    except (KeyboardInterrupt, asyncio.CancelledError):
        reason = "stopped by user"
    finally:
        if hub:
            await hub.close()
        lid.stop()
        if live_map is not None:
            live_map.close()                    # the mapper writes the final map (up to 15 s)
            print(f"[map] {logdir / name}_map.png ({live_map.dropped} scans left out while it was busy)", flush=True)
        cols = ["t", "act_steer", "act_throttle", "cmd_steer", "cmd_throttle_pct", "guard_state", "d_path",
                "hub_motor_dps", "hub_steer_deg", "scan_to_cmd_ms"] + ["hub_" + k for k in EXTRA_COLS] + ["stall", "odo_x", "odo_y", "odo_yaw", "hit_x_lidar", "hit_y_lidar"]
        arr = np.array(rows, dtype=np.float64).reshape(-1, len(cols))
        extra = {}
        if scans:
            extra = {"scan_t": np.array([s[0] for s in scans]),
                     "scan_deg": np.array([s[1] for s in scans], dtype=object),
                     "scan_m": np.array([s[2] for s in scans], dtype=object)}
        np.savez(logdir / f"{name}.npz", log=arr, cols=np.array(cols), **extra)
        meta = {"policy": a.policy, "guard": a.guard, "guard_m": {k: getattr(gcfg, k) for k in ("slow_m", "stop_m", "resume_m", "route_m")}, "dry_run": a.dry_run, "forward_deg": a.forward_deg,
                "ignore_sector": a.ignore_sector, "min_range": a.min_range, "max_throttle": a.max_throttle,
                "steps": len(rows), "end": reason, "stalls": n_stalls, "stall_check": bool(use_stall),
                "turnarounds": turn.count if turn else None, "lidar_scans": lid.n_scans, "lidar_bad_crc": lid.bad_crc,
                "states": {k: int(np.sum(arr[:, 5] == v)) for k, v in STATE_CODE.items() if np.any(arr[:, 5] == v)},
                "scan_to_cmd_ms_mean": float(np.nanmean(arr[:, 9])) if len(arr) else None,
                "hub_write_ms_mean": float(np.mean(hub.write_ms)) if hub and hub.write_ms else None,
                "hub_data_msgs": hub.n_data if hub else None,
                "hub_battery_mv": hub.extra.get("battery_mv") if hub else None}
        (logdir / f"{name}.json").write_text(json.dumps(meta, indent=2))
        print(f"[car] {reason}; {len(rows)} steps; log {logdir / name}.npz; {json.dumps(meta['states'])}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=str(ROOT / "policies" / "ppo_all_seed0_nospeed.onnx"))
    ap.add_argument("--guard", choices=["none", "stop", "recover"], default="recover")
    ap.add_argument("--slow-m", type=float, default=REAL_CAR.slow_m, help="guard: free path (m) below which the throttle is capped at 30 %%")
    ap.add_argument("--stop-m", type=float, default=REAL_CAR.stop_m, help="guard: free path (m) below which the car stops")
    ap.add_argument("--resume-m", type=float, default=REAL_CAR.resume_m, help="guard: after a stop, go again above this (m)")
    ap.add_argument("--route-m", type=float, default=REAL_CAR.route_m, help="guard: free path (m) that counts as a way through")
    ap.add_argument("--dry-run", action="store_true", help="no hub: run lidar, policy and guard and print the commands")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--forward-deg", type=float, default=FORWARD_DEG, help="raw lidar angle of the car's nose")
    ap.add_argument("--ignore-sector", action="append", metavar="A-B",
                    help="raw lidar degrees to treat as no return (parts of the car in view); repeatable")
    ap.add_argument("--min-range", type=float, default=0.03, help="returns closer than this (m) count as none")
    ap.add_argument("--max-throttle", type=float, default=60.0)
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--ready-timeout", type=float, default=60.0)
    ap.add_argument("--ble-confirm", action="store_true",
                    help="write commands with response (~78 ms each, blocks the loop); default without (3 ms; resent every scan)")
    ap.add_argument("--print-every", type=float, default=0.5)
    ap.add_argument("--save-scans", action="store_true")
    ap.add_argument("--map", action="store_true", help="build a map of the room while driving (pi/mapper.py)")
    ap.add_argument("--wait-button", action="store_true",
                    help="T23: connect, then wait for the hub button instead of starting its program (start-up service)")
    ap.add_argument("--scan-timeout", type=float, default=20.0, help="seconds to look for the hub")
    ap.add_argument("--no-turn", action="store_true", help="no turn-around at dead ends (pi/turnaround.py)")
    ap.add_argument("--no-stall", action="store_true",
                    help="no stall check (pi/stall.py: power on but wheels still for 0.6 s -> obstacle at the bumper)")
    ap.add_argument("--logdir", default=str(ROOT / "logs"))
    asyncio.run(main(ap.parse_args()))
