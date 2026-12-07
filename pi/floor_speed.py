"""Floor speed against power: straight runs, ground speed from the lidar and wheel speed from the hub.

    python3 pi/floor_speed.py [--powers 30,45,60] [--dist 0.7] [--margin 0.45]

Needs about --dist + --margin + 0.3 m clear straight ahead of the nose (and as much behind for the way
back). For each power: drive straight ("l000") until the wheels have turned --dist, or the nearest thing
in the car's lane (0.26 m wide) is closer than --margin, or 6 s; stop; back up the same distance at 30 %;
stop. Ground speed = slope of that lane distance over time in the steady part (from 0.6 s after the
command to the stop), so it includes wheel slip; wheel speed = rear motor deg/s through hub.py's gear
ratio and wheel diameter. Their ratio checks both. Raw data: logs/floor_speed_<time>.npz.
"""
import argparse
import asyncio
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hub import Hub, throttle_cmd  # noqa: E402
from lidar import Lidar  # noqa: E402

LIDAR_X, NOSE, REAR, LANE = 0.14, 0.175, 0.175, 0.13     # m: lidar ahead of the body centre, bumpers, lane half width


def lane(raw_deg, r):
    """(clearance ahead of the nose, clearance behind the rear bumper) in the car's lane, m."""
    th = -np.deg2rad(raw_deg)                 # forward = raw 0, angles clockwise (data/lidar_forward/)
    ok = r > 0.03
    x, y = LIDAR_X + r[ok] * np.cos(th[ok]), r[ok] * np.sin(th[ok])
    inl = np.abs(y) < LANE
    ahead, behind = inl & (x > NOSE), inl & (x < -REAR)
    return (float(np.min(x[ahead]) - NOSE) if ahead.any() else 9.0,
            float(-REAR - np.max(x[behind])) if behind.any() else 9.0)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--powers", default="30,45,60")
    ap.add_argument("--dist", type=float, default=0.7, help="wheel distance per run, m")
    ap.add_argument("--margin", type=float, default=0.45, help="stop when the lane ahead is this close, m")
    a = ap.parse_args()
    powers = [float(p) for p in a.powers.split(",")]

    lid = Lidar().start()
    loop = asyncio.get_running_loop()
    if not await loop.run_in_executor(None, lid.wait, 3.0):
        raise SystemExit("no lidar")
    _, deg, r = lid.latest()
    ahead0, behind0 = lane(deg, r)
    print(f"lane clear {ahead0:.2f} m ahead of the nose, {behind0:.2f} m behind", flush=True)
    if ahead0 < a.margin + 0.3:
        lid.stop()
        raise SystemExit("not enough room ahead: not moving")

    hub = Hub(log=lambda m: print(m, flush=True), response=False)
    await hub.connect()
    await hub.start_program()
    await hub.stop()
    await asyncio.sleep(0.5)

    rows = []            # t, phase (power, negative = way back), lane ahead, lane behind, rear dps, front dps, heading
    t0 = time.monotonic()

    async def run(pct, dist, check):
        """Drive at pct until the wheels did dist, check() says stop, or 6 s. Returns (start, stop, why)."""
        ts, last, moved, why = time.monotonic(), time.monotonic(), 0.0, "6 s"
        t_still = None
        while time.monotonic() - ts < 6.0:
            await hub.send(throttle_cmd(pct) + "l000")
            got = await loop.run_in_executor(None, lid.wait, 0.15)
            now = time.monotonic()
            moved += abs(hub.speed_mps) * (now - last)
            last = now
            _, deg, r = lid.latest()
            ah, be = lane(deg, r)
            if got:
                rows.append((now - t0, pct, ah, be, hub.motor_dps, hub.extra.get("front_dps", np.nan),
                             hub.extra.get("heading_deg", np.nan)))
            stop = check(ah, be)
            if abs(hub.extra.get("power_pct", 0.0)) > 0 and abs(hub.motor_dps) < 40:
                t_still = t_still if t_still is not None else now
                if now - t_still > 1.0:
                    stop = "stalled (power on, wheels still 1 s)"
            else:
                t_still = None
            if stop:
                why = stop
                break
            if moved >= dist:
                why = "distance"
                break
        tstop = time.monotonic()
        await hub.stop()
        tw = time.monotonic()
        while time.monotonic() - tw < 1.0:              # stand still, keep recording
            got = await loop.run_in_executor(None, lid.wait, 0.15)
            if got:
                _, deg, r = lid.latest()
                ah, be = lane(deg, r)
                rows.append((time.monotonic() - t0, 0.0, ah, be, hub.motor_dps, hub.extra.get("front_dps", np.nan),
                             hub.extra.get("heading_deg", np.nan)))
        return ts - t0, tstop - t0, why, moved

    results = []
    try:
        for p in powers:
            s, e, why, moved = await run(p, a.dist, lambda ah, be: f"lane ahead {ah:.2f} m" if ah < a.margin else None)
            results.append((p, s, e, why, moved))
            print(f"  {p:.0f} %: stopped after {e - s:.1f} s ({why}), wheels {moved:.2f} m", flush=True)
            s2, e2, why2, moved2 = await run(-30, moved, lambda ah, be: f"lane behind {be:.2f} m" if be < 0.15 else None)
            print(f"  back at 30 %: {why2}, wheels {moved2:.2f} m", flush=True)
    finally:
        await hub.close()
        lid.stop()

    R = np.array(rows)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = Path(__file__).resolve().parent.parent / "logs" / f"floor_speed_{stamp}.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez(out, rows=R, cols=np.array(["t", "power", "lane_ahead_m", "lane_behind_m", "rear_dps", "front_dps", "heading_deg"]),
             runs=np.array([(p, s, e, m) for p, s, e, _, m in results]))
    print(f"\nraw data {out}")
    print(f"{'power':>5} {'ground m/s':>10} {'wheel m/s':>9} {'ratio':>6} {'rear deg/s':>10} {'heading change':>14}  points")
    from hub import GEAR_RATIO, WHEEL_DIAMETER
    for p, s, e, why, moved in results:
        m = (R[:, 0] >= s + 0.6) & (R[:, 0] <= e) & (R[:, 1] == p)
        if m.sum() < 4:
            print(f"{p:5.0f}  too short a steady part ({m.sum()} scans)")
            continue
        g = -np.polyfit(R[m, 0], R[m, 2], 1)[0]
        dps = np.median(R[m, 4])
        w = dps / GEAR_RATIO / 360 * np.pi * WHEEL_DIAMETER
        hd = R[m, 6]
        print(f"{p:5.0f} {g:10.3f} {w:9.3f} {g / w:6.2f} {dps:10.0f} {hd[-1] - hd[0]:+13.1f}°  {m.sum()}")


if __name__ == "__main__":
    asyncio.run(main())
