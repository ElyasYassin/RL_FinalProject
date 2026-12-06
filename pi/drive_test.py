"""Rack test of the drive motors: WHEELS IN THE AIR. Power steps, reverse, and the hub program's watchdog.

    python3 pi/drive_test.py [--max 60] [--scan 20]

Commands repeat every 100 ms like car_loop.py (pi/hub_program.py stops the motors after 0.5 s without a
command). For each step: the steady rear and front motor speed (median of the last second), the time from
the first command to 63 % and 90 % of it, and the wheel speed that would give with no slip (hub.py's gear
ratio and wheel diameter). Unloaded wheels spin faster than on the floor: this is an upper bound.
Then the watchdog: drive at 30 %, stop sending, and time until the hub reports power 0 and the motor slows.
Raw telemetry goes to logs/drive_test_<time>.npz.
"""
import argparse
import asyncio
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hub import GEAR_RATIO, WHEEL_DIAMETER, Hub, throttle_cmd  # noqa: E402


def to_mps(dps):
    return dps / GEAR_RATIO / 360.0 * np.pi * WHEEL_DIAMETER


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=float, default=60.0, help="highest power step, percent")
    ap.add_argument("--scan", type=float, default=20.0)
    a = ap.parse_args()
    hub = Hub(log=lambda m: print(m, flush=True), response=False)
    rec = []                                   # (pi time, rear deg/s, front deg/s, hub power %, battery mV)
    orig = hub._on_note

    def note(s, d):
        n0 = hub.n_data
        orig(s, d)
        if hub.n_data > n0:
            e = hub.extra
            rec.append((hub.t_data, hub.motor_dps, e.get("front_dps", np.nan), e.get("power_pct", np.nan),
                        e.get("battery_mv", np.nan)))
    hub._on_note = note
    await hub.connect(scan_timeout=a.scan)
    await hub.start_program()
    await hub.stop()
    await asyncio.sleep(1.0)

    async def hold(pct, seconds):
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            await hub.send(throttle_cmd(pct) + "l000")
            await asyncio.sleep(0.1)
        return t0

    steps = [p for p in (20, 30, 45, 60) if p <= a.max] + [-30]
    marks = []                                 # (power, start time, duration)
    t_silent = None
    try:
        for p in steps:
            marks.append((p, await hold(p, 2.5), 2.5))
            marks.append((0, await hold(0, 2.0), 2.0))
        await hold(30, 1.5)
        t_silent = time.monotonic()            # no command from here on
        await asyncio.sleep(2.0)
    finally:
        await hub.close()

    r = np.array(rec)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = Path(__file__).resolve().parent.parent / "logs" / f"drive_test_{stamp}.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez(out, t=r[:, 0], rear_dps=r[:, 1], front_dps=r[:, 2], power=r[:, 3], battery_mv=r[:, 4],
             marks=np.array([(p, t, d) for p, t, d in marks]), t_silent=t_silent if t_silent else np.nan)
    print(f"\n{len(r)} samples, raw telemetry in {out}")
    print(f"{'power':>6} {'rear deg/s':>10} {'front deg/s':>11} {'wheel m/s':>9} {'63 % at':>8} {'90 % at':>8}")
    prev = 0.0
    for p, t0, dur in marks:
        seg = r[(r[:, 0] >= t0) & (r[:, 0] < t0 + dur)]
        late = seg[seg[:, 0] >= t0 + dur - 1.0]
        steady, front = np.median(late[:, 1]), np.median(late[:, 2])
        if p != 0:
            target, base = steady, prev
        else:
            target, base = 0.0, prev
        span = target - base
        def reach(frac):
            hit = seg[np.abs(seg[:, 1] - base) >= frac * abs(span)] if abs(span) > 20 else seg[:0]
            return f"{1e3 * (hit[0, 0] - t0):6.0f} ms" if len(hit) else "      -"
        print(f"{p:>5}% {steady:>10.0f} {front:>11.0f} {to_mps(steady):>9.3f} {reach(0.63):>8} {reach(0.9):>8}")
        prev = steady
    if t_silent is not None:
        before = r[(r[:, 0] >= t_silent - 0.6) & (r[:, 0] < t_silent)]
        after = r[r[:, 0] >= t_silent]
        v0 = np.median(before[:, 1])
        p0 = after[after[:, 3] == 0]
        slow = after[np.abs(after[:, 1]) < 0.1 * abs(v0)]
        print(f"\nwatchdog: driving at {v0:.0f} deg/s, last command at 0; hub power 0 reported at "
              f"{1e3 * (p0[0, 0] - t_silent):.0f} ms" if len(p0) else "\nwatchdog: power never went to 0 (!)", end="")
        print(f", motor under 10 % at {1e3 * (slow[0, 0] - t_silent):.0f} ms" if len(slow) else ", motor still turning")
    print(f"battery {np.nanmin(r[:, 4]):.0f}-{np.nanmax(r[:, 4]):.0f} mV during the test")


if __name__ == "__main__":
    asyncio.run(main())
