"""BLE link to the LEGO hub running the team's Pybricks program (pi/hub_program.py). Needs bleak.

Protocol (the team's program, unchanged in pi/hub_program.py; Pi side as in ~/Lego/lego_bridge_real.py):
- the hub advertises as "Pybricks Hub"; one characteristic, PYBRICKS_CHAR, carries both directions;
- commands: write b"\\x06" + ASCII, 4 characters each: "f050" forward at 50 % power, "b030" backward
  at 30 %, "f000" stop, "l045" / "r045" steer left / right 45 % of the steering range, "l000" straight;
- notifications: b"\\x01" + text: "rdy" (at start and after each command) and
  "DATA:<rear drive motor deg/s>:<steering motor deg>", possibly several run together.

Rack test 2026-12-06 (pi/hub_test.py, old program): l100 -> steering motor -111 deg (wheels to the left),
r100 -> +113, l050 -> -59, so l100 is full lock and the scale is linear. Each write with response took
~110 ms, so throttle and steering go in ONE write ("f045l030"); the hub reads 4 bytes per command.
"""

from __future__ import annotations

import asyncio
import math
import re
import time

HUB_NAME = "Pybricks Hub"
PYBRICKS_CHAR = "c5f50002-8280-46da-89f4-6d8051e4aeef"
GEAR_RATIO = 1.58          # drive motor deg per wheel deg (lego_bridge_real.py, "calibrated")
WHEEL_DIAMETER = 0.081     # m (lego_bridge_real.py)
_NUM = r"(?:-?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?|-?nan|-?inf)"   # the IMU can print 1.2e-05
_DATA = re.compile(rf"DATA:({_NUM}(?::{_NUM})*)")             # old program: 2 fields; pi/hub_program.py: 8
_ACK = re.compile(r"ack:(\w{4}):(\d+)")
CMD_START_PROGRAM = b""  # Pybricks command START_USER_PROGRAM: runs the program stored on the hub, like its button
STATUS_PROGRAM_RUNNING = 1 << 6   # flag in the status report (event 0x00 + uint32 flags, little endian)
EXTRA = ("front_dps", "yaw_rate_dps", "heading_deg", "battery_mv", "power_pct", "hub_ms")


def steer_cmd(steer: float) -> str:
    """steer in [-1, 1], +1 = full left (coord/INTERFACES.md) -> 'l###' / 'r###' (0..100)."""
    v = int(round(min(abs(steer), 1.0) * 100))
    return f"l{v:03d}" if steer >= 0 else f"r{v:03d}"


def throttle_cmd(pct: float) -> str:
    """throttle in percent, negative = backwards (RecoveryGuard) -> 'f###' / 'b###'."""
    v = int(round(min(abs(pct), 100.0)))
    return f"f{v:03d}" if pct >= 0 else f"b{v:03d}"


class Hub:
    def __init__(self, name: str = HUB_NAME, log=print, response: bool = True):
        self.name, self.log = name, log
        self.response = response       # write with response (confirmed, ~110 ms measured) or without
        self.client = None
        self.ready = asyncio.Event()
        self.motor_dps = 0.0           # drive motor speed from DATA, deg/s
        self.steer_deg = 0.0           # steering motor angle from DATA, deg
        self.t_data = None             # time.monotonic() of the last DATA
        self.n_data = 0
        self.extra = {}                # the new program's extra DATA fields (EXTRA), latest values
        self.acks = []                 # (time.monotonic() the ack arrived, command, hub ms)
        self.write_ms = []             # how long each command write took
        self._buf = ""                 # stdout text after the last newline
        self.program_running = None    # from the hub's status reports, None until one arrives

    @property
    def speed_mps(self) -> float:
        """Forward speed from the drive motor (no wheel slip assumed)."""
        return self.motor_dps / GEAR_RATIO / 360.0 * math.pi * WHEEL_DIAMETER

    def _on_note(self, _, data: bytearray):
        # Stdout arrives as event 0x01 + up to 19 bytes per notification (bench test 2026-12-06): a DATA
        # line of pi/hub_program.py spans 2-3 notifications, so text is buffered and parsed by whole lines.
        # Other events (0x00 status reports) are not text. The old program wrote "rdy" with no newline, so
        # it ends up at the start of the next DATA line, which the checks below still find.
        if data and data[0] == 0x00 and len(data) >= 5:
            self.program_running = bool(int.from_bytes(bytes(data[1:5]), "little") & STATUS_PROGRAM_RUNNING)
            return
        if not data or data[0] != 0x01:
            return
        chunk = bytes(data[1:]).decode(errors="replace")
        if "rdy" in chunk:
            self.ready.set()
        self._buf += chunk
        *lines, self._buf = self._buf.split("\n")
        if len(self._buf) > 400:       # no newline for a long time: drop it rather than grow
            self._buf = ""
        text = "\n".join(lines)
        if "rdy" in text:
            self.ready.set()
        now = time.monotonic()
        for m in _DATA.finditer(text):
            vals = [float(v) for v in m.group(1).split(":")]
            if len(vals) < 2:
                continue
            self.motor_dps, self.steer_deg = vals[0], vals[1]
            self.extra = dict(zip(EXTRA, vals[2:]))
            self.t_data = now
            self.n_data += 1
        for m in _ACK.finditer(text):
            self.acks.append((now, m.group(1), int(m.group(2))))

    async def connect(self, scan_timeout: float = 20.0):
        from bleak import BleakClient, BleakScanner
        self.log(f"[hub] scanning for '{self.name}' ...")
        dev = await BleakScanner.find_device_by_name(self.name, timeout=scan_timeout)
        if dev is None:
            raise RuntimeError(f"hub '{self.name}' not found in {scan_timeout:.0f} s: is it on and its program running?")
        self.client = BleakClient(dev)
        await self.client.connect()
        await self.client.start_notify(PYBRICKS_CHAR, self._on_note)
        self.log(f"[hub] connected to {dev.address}")

    async def start_program(self, timeout: float = 15.0, look: float = 1.5):
        """Make sure the hub program runs, without anyone pressing the button: if no telemetry comes within
        `look` s and no status report says it runs, start the stored program over BLE and wait for it.
        At start the program's Car() turns the steering to both ends to find its range (steering only;
        the drive motors do not move). Returns True if this call started it."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < look and self.n_data == 0 and not self.program_running:
            await asyncio.sleep(0.05)
        if self.n_data or self.program_running:
            return False
        self.log("[hub] program not running: starting it over BLE (the steering calibrates, wheels do not turn)")
        self.ready.clear()
        await self.client.write_gatt_char(PYBRICKS_CHAR, CMD_START_PROGRAM, response=True)
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout and not self.ready.is_set() and self.n_data == 0:
            await asyncio.sleep(0.05)
        if not (self.ready.is_set() or self.n_data):
            raise RuntimeError("started the hub program but heard nothing back")
        self.log("[hub] program running")
        return True

    async def wait_ready(self, timeout: float = 60.0):
        self.log("[hub] waiting for 'rdy': press the hub button to start its program")
        await asyncio.wait_for(self.ready.wait(), timeout)
        self.log("[hub] ready")

    async def send(self, cmds: str):
        """One write; cmds is one or more 4-character commands back to back."""
        t = time.monotonic()
        await self.client.write_gatt_char(PYBRICKS_CHAR, b"\x06" + cmds.encode(), response=self.response)
        self.write_ms.append(1e3 * (time.monotonic() - t))

    async def drive(self, steer: float, throttle_pct: float):
        await self.send(throttle_cmd(throttle_pct) + steer_cmd(steer))

    async def stop(self):
        if self.client is not None and self.client.is_connected:
            for _ in range(2):
                try:
                    await self.send("f000l000")
                except Exception:
                    pass

    async def close(self, end_program: bool = True):
        """Stop the motors and disconnect. end_program sends "a000", which ends the hub program (it stops
        its motors when it ends): the hub then advertises again, so the next connection needs no button
        press (while the program runs after a disconnect, the hub does not advertise)."""
        await self.stop()
        if end_program and self.client is not None and self.client.is_connected:
            try:
                await self.send("a000")
                await asyncio.sleep(0.3)
            except Exception:
                pass
        if self.client is not None:
            try:
                await self.client.disconnect()
            except Exception:
                pass
