"""STL-19P (LD19) lidar straight from the serial port, no ROS. NumPy + pyserial.

    lid = Lidar("/dev/ttyUSB0"); lid.start()
    t, raw_deg, ranges_m = lid.latest()      # newest complete revolution (about 500 points at 10 Hz)

Packet (LDROBOT datasheet): 47 bytes = 0x54, 0x2C, speed (deg/s, u16), start angle (0.01 deg, u16),
12 x (distance mm u16, intensity u8), end angle (0.01 deg, u16), timestamp (ms, u16), CRC8.
Angles increase clockwise, as legocar.deploy.raw_to_car_angles expects. Distance 0 = no return.
"""

from __future__ import annotations

import struct
import threading
import time

import numpy as np

_CRC = [
    0x00, 0x4D, 0x9A, 0xD7, 0x79, 0x34, 0xE3, 0xAE, 0xF2, 0xBF, 0x68, 0x25, 0x8B, 0xC6, 0x11, 0x5C, 0xA9, 0xE4, 0x33, 0x7E,
    0xD0, 0x9D, 0x4A, 0x07, 0x5B, 0x16, 0xC1, 0x8C, 0x22, 0x6F, 0xB8, 0xF5, 0x1F, 0x52, 0x85, 0xC8, 0x66, 0x2B, 0xFC, 0xB1,
    0xED, 0xA0, 0x77, 0x3A, 0x94, 0xD9, 0x0E, 0x43, 0xB6, 0xFB, 0x2C, 0x61, 0xCF, 0x82, 0x55, 0x18, 0x44, 0x09, 0xDE, 0x93,
    0x3D, 0x70, 0xA7, 0xEA, 0x3E, 0x73, 0xA4, 0xE9, 0x47, 0x0A, 0xDD, 0x90, 0xCC, 0x81, 0x56, 0x1B, 0xB5, 0xF8, 0x2F, 0x62,
    0x97, 0xDA, 0x0D, 0x40, 0xEE, 0xA3, 0x74, 0x39, 0x65, 0x28, 0xFF, 0xB2, 0x1C, 0x51, 0x86, 0xCB, 0x21, 0x6C, 0xBB, 0xF6,
    0x58, 0x15, 0xC2, 0x8F, 0xD3, 0x9E, 0x49, 0x04, 0xAA, 0xE7, 0x30, 0x7D, 0x88, 0xC5, 0x12, 0x5F, 0xF1, 0xBC, 0x6B, 0x26,
    0x7A, 0x37, 0xE0, 0xAD, 0x03, 0x4E, 0x99, 0xD4, 0x7C, 0x31, 0xE6, 0xAB, 0x05, 0x48, 0x9F, 0xD2, 0x8E, 0xC3, 0x14, 0x59,
    0xF7, 0xBA, 0x6D, 0x20, 0xD5, 0x98, 0x4F, 0x02, 0xAC, 0xE1, 0x36, 0x7B, 0x27, 0x6A, 0xBD, 0xF0, 0x5E, 0x13, 0xC4, 0x89,
    0x63, 0x2E, 0xF9, 0xB4, 0x1A, 0x57, 0x80, 0xCD, 0x91, 0xDC, 0x0B, 0x46, 0xE8, 0xA5, 0x72, 0x3F, 0xCA, 0x87, 0x50, 0x1D,
    0xB3, 0xFE, 0x29, 0x64, 0x38, 0x75, 0xA2, 0xEF, 0x41, 0x0C, 0xDB, 0x96, 0x42, 0x0F, 0xD8, 0x95, 0x3B, 0x76, 0xA1, 0xEC,
    0xB0, 0xFD, 0x2A, 0x67, 0xC9, 0x84, 0x53, 0x1E, 0xEB, 0xA6, 0x71, 0x3C, 0x92, 0xDF, 0x08, 0x45, 0x19, 0x54, 0x83, 0xCE,
    0x60, 0x2D, 0xFA, 0xB7, 0x5D, 0x10, 0xC7, 0x8A, 0x24, 0x69, 0xBE, 0xF3, 0xAF, 0xE2, 0x35, 0x78, 0xD6, 0x9B, 0x4C, 0x01,
    0xF4, 0xB9, 0x6E, 0x23, 0x8D, 0xC0, 0x17, 0x5A, 0x06, 0x4B, 0x9C, 0xD1, 0x7F, 0x32, 0xE5, 0xA8]


def crc8(b: bytes) -> int:
    c = 0
    for x in b:
        c = _CRC[(c ^ x) & 0xFF]
    return c


def parse_packet(p: bytes):
    """One 47-byte packet -> (speed deg/s, angles deg (12,), ranges m (12,), intensity (12,)), or None if bad."""
    if len(p) != 47 or p[0] != 0x54 or p[1] != 0x2C or crc8(p[:46]) != p[46]:
        return None
    speed, a0 = struct.unpack_from("<HH", p, 2)
    a1 = struct.unpack_from("<H", p, 42)[0]
    a0, a1 = a0 / 100.0, a1 / 100.0
    span = (a1 - a0) % 360.0
    d = np.frombuffer(p[6:42], dtype=np.uint8).reshape(12, 3)
    dist = (d[:, 0].astype(np.uint16) | (d[:, 1].astype(np.uint16) << 8)) / 1000.0
    ang = (a0 + span * np.arange(12) / 11.0) % 360.0
    return speed, ang, dist, d[:, 2].copy()


N_BINS = 180    # as the simulators' raycast (2 deg); the guard compares scans beam by beam


def resample(raw_deg, ranges_m, n: int = N_BINS):
    """One revolution (about 500 points, a few more or fewer each time) -> n fixed bins of 360/n deg, nearest
    return per bin, 0 where a bin has none. Returns (bin centre angles in raw degrees, ranges)."""
    w = 360.0 / n
    idx = (np.asarray(raw_deg) // w).astype(np.int64) % n
    r = np.asarray(ranges_m, dtype=np.float64)
    ok = r > 0
    out = np.full(n, np.inf)
    np.minimum.at(out, idx[ok], r[ok])
    out[np.isinf(out)] = 0.0
    return (np.arange(n) + 0.5) * w, out


class Lidar:
    """Background reader that assembles full revolutions (a new one starts when the angle wraps past 0)."""

    def __init__(self, port: str = "/dev/ttyUSB0", baud: int = 230400):
        self.port, self.baud = port, baud
        self._lock = threading.Lock()
        self._scan = None                    # (t_monotonic, raw_deg, ranges_m)
        self._new = threading.Event()
        self.n_scans = self.bad_crc = 0
        self.rpm_hz = 0.0
        self._stop = False
        self._thread = None
        self.error = None

    def start(self):
        import serial
        self._ser = serial.Serial(self.port, self.baud, timeout=0.05)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop = True
        if self._thread:
            self._thread.join(timeout=1.0)
        self._ser.close()

    def _run(self):
        buf = b""
        ang, rng = [], []
        n_pts = 0
        last_a = None
        try:
            while not self._stop:
                buf += self._ser.read(2048)
                while True:
                    i = buf.find(b"\x54\x2c")
                    if i < 0 or len(buf) - i < 47:
                        buf = buf[i:] if i >= 0 else buf[-1:]
                        break
                    pkt = parse_packet(buf[i:i + 47])
                    if pkt is None:
                        self.bad_crc += 1
                        buf = buf[i + 1:]
                        continue
                    buf = buf[i + 47:]
                    speed, a, d, _ = pkt
                    self.rpm_hz = speed / 360.0
                    if last_a is not None and a[0] < last_a - 180.0 and n_pts > 100:   # wrapped: revolution done
                        with self._lock:
                            self._scan = (time.monotonic(), np.concatenate(ang), np.concatenate(rng))
                            self.n_scans += 1
                        self._new.set()
                        ang, rng, n_pts = [], [], 0
                    ang.append(a)
                    rng.append(d)
                    n_pts += len(a)
                    last_a = a[0]
        except Exception as e:          # the control loop sees no new scans and its watchdog stops the car
            self.error = e

    def wait(self, timeout: float):
        """Block until a new revolution arrives (True) or timeout (False)."""
        ok = self._new.wait(timeout)
        self._new.clear()
        return ok

    def latest(self):
        with self._lock:
            return self._scan
