"""Bench test of the hub with ALL WHEELS OFF THE GROUND: steering both ways, then the drive motors
forward and back, recording the hub's DATA telemetry. About 25 s.

    python3 pi/hub_test.py

Sequence (2 s each, stop/straight between): l100, r100, l050, straight, f030, f060, stop, b030, stop.
Prints the steering motor angle and the drive motor speed (deg/s and m/s at the wheel, unloaded) per
phase, and the time from each command to the first DATA that shows the change.
"""
import asyncio
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hub import GEAR_RATIO, WHEEL_DIAMETER, Hub  # noqa: E402

SEQ = [("l100", 2.0), ("l000", 1.5), ("r100", 2.0), ("l000", 1.5), ("l050", 2.0), ("l000", 1.5),
       ("f030", 2.0), ("f060", 2.0), ("f000", 1.5), ("b030", 2.0), ("f000", 1.5)]


async def main():
    hub = Hub(log=lambda m: print(m, flush=True))
    rec = []                                     # (t, motor_dps, steer_deg)
    orig = hub._on_note

    def note(s, d):
        orig(s, d)
        if hub.t_data is not None and (not rec or rec[-1][0] != hub.t_data):
            rec.append((hub.t_data, hub.motor_dps, hub.steer_deg))
    hub._on_note = note
    await hub.connect()
    try:
        await hub.wait_ready(60)
    except asyncio.TimeoutError:
        print("no 'rdy' (press the hub button); trying anyway")
    await hub.stop()
    await asyncio.sleep(1.0)
    marks = []
    try:
        for cmd, dur in SEQ:
            t = time.monotonic()
            await hub.send(cmd)
            marks.append((cmd, t, dur))
            print(f"[test] {cmd}", flush=True)
            await asyncio.sleep(dur)
    finally:
        await hub.close()
    rec = np.array(rec)
    print(f"\n{len(rec)} DATA messages; BLE write {np.mean(hub.write_ms):.0f} ms mean, {np.max(hub.write_ms):.0f} ms max")
    print(f"{'command':8s} {'steer motor deg':>16s} {'drive deg/s':>12s} {'wheel m/s':>10s}  first change after")
    prev = None
    for cmd, t, dur in marks:
        sel = rec[(rec[:, 0] > t + 0.6 * dur) & (rec[:, 0] < t + dur)]          # settled part of the phase
        after = rec[rec[:, 0] > t]
        lag = None
        if prev is not None and len(after):
            col = 2 if cmd[0] in "lrc" else 1
            moved = np.flatnonzero(np.abs(after[:, col] - prev[col]) > (3 if col == 2 else 20))
            if len(moved):
                lag = after[moved[0], 0] - t
        if len(sel):
            st, sp = np.median(sel[:, 2]), np.median(sel[:, 1])
            v = sp / GEAR_RATIO / 360.0 * np.pi * WHEEL_DIAMETER
            print(f"{cmd:8s} {st:16.0f} {sp:12.0f} {v:10.2f}  " + (f"{1e3 * lag:.0f} ms" if lag is not None else "-"))
            prev = np.array([0.0, sp, st])


if __name__ == "__main__":
    asyncio.run(main())
