"""T1: steering timing from the hub's telemetry (wheels off the ground; steering only, no throttle).

    python3 pi/steer_timing.py

Sends l100 / r100 alternately (2 s each, 3 times each way, then straight) and, for each switch, finds in the
DATA stream: the dead time (command to the first sample that moved > 3 deg) and the travel time (first move
to 90 % of the way to the new lock). Prints the telemetry rate too, since that sets the time resolution.
legocar/params.py: steer_rate = 4.0 normalized units/s (lock to lock 0.5 s) is a PLACEHOLDER.
"""
import asyncio
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hub import Hub  # noqa: E402


def recorder(hub):
    """Install before hub.connect(): records (time, steering deg) of every DATA message."""
    rec = []
    orig = hub._on_note

    def note(s, d):
        n0 = hub.n_data
        orig(s, d)
        if hub.n_data > n0:
            rec.append((hub.t_data, hub.steer_deg))
    hub._on_note = note
    return rec


async def run(hub, rec):
    await hub.send("f000l100")
    await asyncio.sleep(2.0)
    marks = []
    for k in range(6):
        cmd = "r100" if k % 2 == 0 else "l100"
        marks.append((time.monotonic(), cmd))
        await hub.send("f000" + cmd)
        await asyncio.sleep(2.0)
    await hub.send("f000l000")
    r = np.array(rec)
    dt = np.diff(r[:, 0])
    print(f"{len(r)} DATA samples, every {1e3 * np.median(dt):.0f} ms (median)")
    dead, travel, span = [], [], []
    for t, cmd in marks:
        seg = r[(r[:, 0] >= t - 0.3) & (r[:, 0] < t + 1.9)]
        start = np.median(seg[seg[:, 0] < t][:, 1]) if np.any(seg[:, 0] < t) else seg[0, 1]
        end = np.median(seg[-5:, 1])
        after = seg[seg[:, 0] >= t]
        moved = after[np.abs(after[:, 1] - start) > 3]
        reach = after[np.abs(after[:, 1] - start) >= 0.9 * abs(end - start)]
        if len(moved) and len(reach):
            dead.append(moved[0, 0] - t)
            travel.append(reach[0, 0] - moved[0, 0])
            span.append(end - start)
            print(f"{cmd}: {start:+.0f} -> {end:+.0f} deg, dead time {1e3 * dead[-1]:.0f} ms, travel to 90 % {1e3 * travel[-1]:.0f} ms")
    if dead:
        lock_to_lock = np.mean(travel) / 0.9
        print(f"mean dead time {1e3 * np.mean(dead):.0f} ms (includes up to one telemetry interval), lock to lock about "
              f"{lock_to_lock:.2f} s -> steer_rate about {2.0 / lock_to_lock:.1f} normalized units/s "
              f"(params.py placeholder 4.0); travel {np.mean(np.abs(span)):.0f} motor deg")


async def main():
    hub = Hub(log=lambda m: print(m, flush=True), response=False)
    rec = recorder(hub)
    await hub.connect()
    try:
        await hub.wait_ready(30)
    except asyncio.TimeoutError:
        print("no rdy; continuing")
    await run(hub, rec)
    await hub.close()


if __name__ == "__main__":
    asyncio.run(main())
