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


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", type=float, default=20.0)
    ap.add_argument("--quick", action="store_true", help="telemetry only")
    a = ap.parse_args()
    hub = Hub(log=lambda m: print(m, flush=True), response=False)
    rec = steer_timing.recorder(hub)
    await hub.connect(scan_timeout=a.scan)
    print("[bench] waiting for the program (press the hub button if it is not running) ...", flush=True)
    t0 = time.monotonic()
    while not hub.ready.is_set() and hub.n_data == 0 and time.monotonic() - t0 < 60:
        await asyncio.sleep(0.05)
    if hub.n_data == 0 and not hub.ready.is_set():
        print("[bench] nothing from the hub in 60 s"); await hub.close(); return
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
