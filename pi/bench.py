"""Rack bench test over ONE BLE connection (the hub stops advertising after each disconnect, so every
new connection needs a button press). Wheels off the ground; steering only, throttle stays 0.

    python3 pi/bench.py [--scan 180] [--quick]

--scan: seconds to look for the hub (time to press its button); --quick: part 1 only, 10 s of telemetry.

1. telemetry: rate and the fields of pi/hub_program.py (front motor, IMU, battery, power, hub clock);
2. steering timing (pi/steer_timing.py): dead time, lock-to-lock time, steer_rate;
3. command latency (pi/ble_latency.py): write durations, command -> steering seen, round trip to the ack.
"""
import argparse
import asyncio
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ble_latency  # noqa: E402
import steer_timing  # noqa: E402
from hub import Hub  # noqa: E402


def check_stream(raw):
    """Does every DATA line arrive whole, and does the Pi keep up with the hub's clock?"""
    stdout = [(t, d[1:].decode(errors="replace")) for t, d in raw if d and d[0] == 0x01]
    other = [d[:1].hex() for t, d in raw if not d or d[0] != 0x01]
    sizes = [len(d) for t, d in raw]
    print(f"\n   {len(raw)} notifications, sizes {min(sizes)}-{max(sizes)} bytes, non-stdout events {sorted(set(other))}")
    buf, lines = "", []
    for t, txt in stdout:
        buf += txt
        *done, buf = buf.split("\n")
        lines += [(t, x) for x in done]
    data = [(t, x) for t, x in lines if "DATA:" in x]
    good, bad = [], []
    for t, x in data:
        f = x[x.index("DATA:") + 5:].split(":")
        (good if len(f) == 8 and x.startswith("DATA:") else bad).append((t, x, f))
    print(f"   {len(lines)} lines, {len(data)} with DATA, {len(good)} whole (8 fields), {len(bad)} not")
    for t, x, f in bad[:5]:
        print(f"     not whole: {x!r}")
    if len(good) > 2:
        hub_ms = np.array([float(f[-1]) for t, x, f in good])
        tp = np.array([t for t, x, f in good])
        d = np.diff(hub_ms)
        print(f"   hub clock steps between whole lines: median {np.median(d):.0f} ms, min {d.min():.0f}, max {d.max():.0f}, "
              f"backwards {int(np.sum(d < 0))}")
        lag = (tp - tp[0]) - (hub_ms - hub_ms[0]) / 1e3
        print(f"   hub clock {hub_ms[0]:.0f} -> {hub_ms[-1]:.0f} ms over {tp[-1] - tp[0]:.1f} s on the Pi; "
              f"Pi minus hub time drifts {1e3 * (lag[-1] - lag[0]):+.0f} ms (growing = a backlog)")
    print("   first 300 characters of stdout:", repr("".join(x for _, x in stdout)[:300]))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", type=float, default=20.0)
    ap.add_argument("--quick", action="store_true", help="telemetry only")
    a = ap.parse_args()
    hub = Hub(log=lambda m: print(m, flush=True), response=False)
    rec = steer_timing.recorder(hub)
    raw = []                                    # every notification: (time.monotonic(), bytes)
    inner = hub._on_note

    def keep(s_, d):
        raw.append((time.monotonic(), bytes(d)))
        inner(s_, d)
    hub._on_note = keep
    await hub.connect(scan_timeout=a.scan)
    await hub.start_program()
    await hub.stop()
    n0, t1 = hub.n_data, time.monotonic()
    await asyncio.sleep(10.0 if a.quick else 3.0)
    rate = (hub.n_data - n0) / (time.monotonic() - t1)
    print(f"\n== 1. telemetry: {rate:.1f} DATA/s; latest: motor {hub.motor_dps:.0f} deg/s, steering {hub.steer_deg:.0f} deg, "
          f"extra {hub.extra if hub.extra else '(none: old hub program)'}", flush=True)
    if hub.acks:
        print(f"   acks so far: {len(hub.acks)}, last {hub.acks[-1][1:]}")
    if a.quick:
        await hub.close()
        check_stream(raw)
        return
    print("\n== 2. steering timing", flush=True)
    await steer_timing.run(hub, rec)
    await asyncio.sleep(1.0)
    print("\n== 3. latency", flush=True)
    await ble_latency.run(hub)
    if hub.extra:
        print(f"\nbattery at the end {hub.extra.get('battery_mv', float('nan')):.0f} mV")
    await hub.close()


if __name__ == "__main__":
    asyncio.run(main())
