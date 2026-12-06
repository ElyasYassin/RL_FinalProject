"""Connect to the Pybricks hub over BLE and listen: no driving unless --wiggle.

    python3 pi/ble_check.py [seconds]            listen for "rdy" and DATA telemetry, send stop + straight
    python3 pi/ble_check.py 15 --wiggle          WHEELS OFF THE GROUND: steer l030 / r030 / straight, no throttle

Protocol (from ~/Lego/lego_bridge_real.py and test_drive.py): characteristic c5f50002-...; write
b"\\x06" + ascii command ("f050" forward 50 %, "b030" back 30 %, "f000" stop, "l045"/"r045" steer,
"l000" straight); notifications are b"\\x01" + text: "rdy" once the hub program runs (press the hub
button), then "DATA:<drive motor deg/s>:<steering motor deg>".
"""
import asyncio
import sys
import time

from bleak import BleakClient, BleakScanner

HUB_NAME = "Pybricks Hub"
CHAR = "c5f50002-8280-46da-89f4-6d8051e4aeef"


async def main(seconds: float, wiggle: bool):
    print(f"scanning for '{HUB_NAME}' (turn the hub on) ...", flush=True)
    dev = await BleakScanner.find_device_by_name(HUB_NAME, timeout=20.0)
    if not dev:
        print("hub not found in 20 s")
        return
    print(f"found {dev.address}; connecting ...", flush=True)
    t0 = time.monotonic()
    data, ready = [], asyncio.Event()

    def on_note(_, b: bytearray):
        text = bytes(b[1:]).decode(errors="replace").strip()
        t = time.monotonic() - t0
        if text == "rdy":
            print(f"{t:6.2f}s rdy", flush=True)
            ready.set()
        elif text.startswith("DATA"):
            data.append((t, text))
            if len(data) <= 5 or len(data) % 20 == 0:
                print(f"{t:6.2f}s {text}", flush=True)
        else:
            print(f"{t:6.2f}s other: {text!r}", flush=True)

    async with BleakClient(dev) as c:
        print(f"connected in {time.monotonic() - t0:.1f} s; press the hub button to start its program", flush=True)
        await c.start_notify(CHAR, on_note)

        async def send(cmd):
            t = time.monotonic()
            await c.write_gatt_char(CHAR, b"\x06" + cmd.encode(), response=True)
            print(f"{t - t0:6.2f}s sent {cmd} (write took {1e3 * (time.monotonic() - t):.0f} ms)", flush=True)

        try:
            await asyncio.wait_for(ready.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            print("no 'rdy' yet (is the hub program running?)")
        if ready.is_set():
            await send("f000")
            await send("l000")
            if wiggle:
                for cmd in ("l030", "l000", "r030", "l000"):
                    await asyncio.sleep(1.5)
                    await send(cmd)
            await asyncio.sleep(max(2.0, seconds - (time.monotonic() - t0)))
            await send("f000")
            await send("l000")
    if len(data) > 1:
        ts = [d[0] for d in data]
        print(f"{len(data)} DATA messages, {len(data) / (ts[-1] - ts[0] + 1e-9):.1f} per s; last: {data[-1][1]}")


if __name__ == "__main__":
    secs = float(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else 15.0
    asyncio.run(main(secs, "--wiggle" in sys.argv))
