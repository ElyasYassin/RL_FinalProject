"""BLE link to the LEGO hub running the team's Pybricks program. Needs bleak.

Protocol, taken from the working Pi scripts in ~/Lego (lego_bridge_real.py, test_drive.py):
- the hub advertises as "Pybricks Hub"; one characteristic, PYBRICKS_CHAR, carries both directions;
- commands: write b"\\x06" + ASCII, 4 characters: "f050" forward at 50 %, "b030" backward at 30 %,
  "f000" stop, "l045" / "r045" steer left / right 45, "l000" straight;
- notifications: b"\\x01" + text. "rdy" once the hub program is running (after the hub button is
  pressed), then "DATA:<drive motor deg/s>:<steering motor deg>".

The steering number's scale (is l100 full lock?) is not documented in the Pi scripts: the bridge sent
angular.z x 100. Check it with pi/ble_check.py --wiggle and the DATA steering angle before trusting it.
"""

from __future__ import annotations

import asyncio
import math
import time

HUB_NAME = "Pybricks Hub"
PYBRICKS_CHAR = "c5f50002-8280-46da-89f4-6d8051e4aeef"
GEAR_RATIO = 1.58          # drive motor deg per wheel deg (lego_bridge_real.py, "calibrated")
WHEEL_DIAMETER = 0.081     # m (lego_bridge_real.py; legocar/params.py uses the same tyre)


def steer_cmd(steer: float) -> str:
    """steer in [-1, 1], +1 = full left (coord/INTERFACES.md) -> 'l###' / 'r###' (0..100)."""
    v = int(round(min(abs(steer), 1.0) * 100))
    return f"l{v:03d}" if steer >= 0 else f"r{v:03d}"


def throttle_cmd(pct: float) -> str:
    """throttle in percent, negative = backwards (RecoveryGuard) -> 'f###' / 'b###'."""
    v = int(round(min(abs(pct), 100.0)))
    return f"f{v:03d}" if pct >= 0 else f"b{v:03d}"


class Hub:
    def __init__(self, name: str = HUB_NAME, log=print):
        self.name, self.log = name, log
        self.client = None
        self.ready = asyncio.Event()
        self.motor_dps = 0.0           # drive motor speed from DATA, deg/s
        self.steer_deg = 0.0           # steering motor angle from DATA, deg
        self.t_data = None             # time.monotonic() of the last DATA
        self.n_data = 0
        self.write_ms = []             # how long each command write took

    @property
    def speed_mps(self) -> float:
        """Forward speed from the drive motor (no wheel slip assumed)."""
        return self.motor_dps / GEAR_RATIO / 360.0 * math.pi * WHEEL_DIAMETER

    def _on_note(self, _, data: bytearray):
        text = bytes(data[1:]).decode(errors="replace").strip()
        if text == "rdy":
            self.ready.set()
        elif text.startswith("DATA"):
            try:
                _, a, b = text.split(":")[:3]
                self.motor_dps, self.steer_deg = float(a), float(b)
                self.t_data = time.monotonic()
                self.n_data += 1
            except ValueError:
                pass

    async def connect(self, scan_timeout: float = 20.0):
        from bleak import BleakClient, BleakScanner
        self.log(f"[hub] scanning for '{self.name}' ...")
        dev = await BleakScanner.find_device_by_name(self.name, timeout=scan_timeout)
        if dev is None:
            raise RuntimeError(f"hub '{self.name}' not found in {scan_timeout:.0f} s: is it on?")
        self.client = BleakClient(dev)
        await self.client.connect()
        await self.client.start_notify(PYBRICKS_CHAR, self._on_note)
        self.log(f"[hub] connected to {dev.address}")

    async def wait_ready(self, timeout: float = 60.0):
        self.log("[hub] waiting for 'rdy': press the hub button to start its program")
        await asyncio.wait_for(self.ready.wait(), timeout)
        self.log("[hub] ready")

    async def send(self, cmd: str):
        t = time.monotonic()
        await self.client.write_gatt_char(PYBRICKS_CHAR, b"\x06" + cmd.encode(), response=True)
        self.write_ms.append(1e3 * (time.monotonic() - t))

    async def drive(self, steer: float, throttle_pct: float):
        await self.send(throttle_cmd(throttle_pct))
        await self.send(steer_cmd(steer))

    async def stop(self):
        if self.client is not None and self.client.is_connected:
            for _ in range(2):
                try:
                    await self.send("f000")
                    await self.send("l000")
                except Exception:
                    pass

    async def close(self):
        await self.stop()
        if self.client is not None:
            try:
                await self.client.disconnect()
            except Exception:
                pass
