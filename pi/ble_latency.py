"""How fast do commands reach the hub? Steering only (small angles), wheels off the ground is still safest.

    python3 pi/ble_latency.py

Compares (a) one 4-byte write with response, (b) two commands in one 8-byte write with response
(the hub program reads 4 bytes per command, so "f000l030" is two commands), (c) the same without
response. For each: the write call's duration, and the time from the write to the first DATA message
whose steering angle moved (DATA comes every 100 ms, so this includes 0-100 ms of waiting, ~50 ms mean).
"""
import asyncio
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hub import PYBRICKS_CHAR, Hub  # noqa: E402


async def main():
    hub = Hub(log=lambda m: print(m, flush=True))
    await hub.connect()
    ch = hub.client.services.get_characteristic(PYBRICKS_CHAR)
    print("characteristic properties:", ch.properties, flush=True)
    try:
        await hub.wait_ready(30)
    except asyncio.TimeoutError:
        print("no rdy; continuing")
    await hub.stop()
    await asyncio.sleep(1.0)

    async def trial(payload: bytes, response: bool, target: float):
        t = time.monotonic()
        await hub.client.write_gatt_char(PYBRICKS_CHAR, payload, response=response)
        tw = time.monotonic() - t
        while time.monotonic() - t < 1.0:
            if hub.t_data and hub.t_data > t and abs(hub.steer_deg - target) < 8:
                return tw, hub.t_data - t
            await asyncio.sleep(0.002)
        return tw, np.nan

    modes = {"4 B, response": (lambda c: b"\x06" + c[4:].encode(), True),
             "8 B, response": (lambda c: b"\x06" + c.encode(), True),
             "8 B, no response": (lambda c: b"\x06" + c.encode(), False)}
    for name, (make, resp) in modes.items():
        tws, lags = [], []
        for k in range(8):
            cmd, target = ("f000l030", -33.0) if k % 2 == 0 else ("f000l000", 0.0)
            try:
                tw, lag = await trial(make(cmd), resp, target)
            except Exception as e:
                print(f"{name}: {type(e).__name__} {e}")
                break
            tws.append(tw); lags.append(lag)
            await asyncio.sleep(0.4)
        if tws:
            print(f"{name:18s} write {1e3 * np.mean(tws):5.0f} ms   command -> DATA shows it {1e3 * np.nanmean(lags):5.0f} ms "
                  f"(min {1e3 * np.nanmin(lags):4.0f}, max {1e3 * np.nanmax(lags):4.0f}, missed {int(np.sum(np.isnan(lags)))})", flush=True)
    await hub.close()


if __name__ == "__main__":
    asyncio.run(main())
