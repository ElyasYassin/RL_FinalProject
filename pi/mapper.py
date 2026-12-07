"""A map of the room from the lidar, built while the car drives (its own low-priority process) or from a saved drive.

    python pi/mapper.py logs/<run>.npz [--out map.png]       # offline: a drive saved with --save-scans
    python3 pi/car_loop.py ... --map                          # live: logs/<run>_map.png, rewritten every 5 s

Pose: the car's odometry (rear motor speed and hub heading, pi/stall.py Odometry) as the guess, corrected by
matching each scan against the map built so far (search +-9 cm and +-6 deg around the guess, then finer). Map:
log-odds grid of 3 cm cells, 24 x 24 m around the start; each ray marks its cells free up to 4 m and its end
occupied. Returns closer than 12 cm (the car itself) and farther than 6 m are left out.

Live, car_loop.py hands each scan over through a queue and never waits: when the mapper is busy the scans in
between are dropped (the odometry still links them), so the car's 10 Hz loop is not slowed. The mapper
process runs at nice 19. Output: <prefix>.png (white free, black occupied, grey unknown, red the car's path,
blue the car now) and <prefix>.npz (grid, cell size, origin, poses).
"""
from __future__ import annotations

import math
import os
import queue
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from legocar.deploy import raw_to_car_angles  # noqa: E402
from legocar.params import NOMINAL  # noqa: E402

RES = 0.03            # m per cell
SIZE_M = 24.0         # grid side (m), centred on the start
L_HIT, L_FREE, L_MIN, L_MAX = 0.9, -0.4, -2.0, 3.5
MIN_R, MAX_R, FREE_R = 0.12, 6.0, 4.0


def _compose(p, d):
    """Pose p then the motion d (dx, dy in p's frame, dyaw)."""
    c, s = math.cos(p[2]), math.sin(p[2])
    return (p[0] + c * d[0] - s * d[1], p[1] + s * d[0] + c * d[1], p[2] + d[2])


def _between(a, b):
    """The motion from pose a to pose b, in a's frame."""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return (c * dx + s * dy, -s * dx + c * dy, math.atan2(math.sin(b[2] - a[2]), math.cos(b[2] - a[2])))


def _dilate(b):
    """Grow a boolean grid by one cell (4-neighbours), with slices (no scipy on the Pi)."""
    out = b.copy()
    out[1:, :] |= b[:-1, :]
    out[:-1, :] |= b[1:, :]
    out[:, 1:] |= b[:, :-1]
    out[:, :-1] |= b[:, 1:]
    return out


def _field(occ):
    """Match score per cell: 1 on an occupied cell, 0.6 one cell away, 0.25 two cells away."""
    d1 = _dilate(occ)
    d2 = _dilate(d1)
    return np.where(occ, 1.0, np.where(d1, 0.6, np.where(d2, 0.25, 0.0))).astype(np.float32)


class Mapper:
    def __init__(self, forward_deg: float = 0.0, params=NOMINAL):
        self.forward_deg = forward_deg
        self.lx, self.ly = params.lidar_x, params.lidar_y
        self.n = int(round(SIZE_M / RES))
        self.L = np.zeros((self.n, self.n), np.float32)        # [row = y, col = x]
        self.origin = -SIZE_M / 2                               # world coordinate of cell 0's edge
        self.pose = None                                        # corrected pose (x, y, yaw) of the car
        self.odo_last = None
        self.poses = []                                         # (t, x, y, yaw)
        self.n_scans = 0
        self.ms = []
        self._f = None             # cached match field: (field, x0, y0, centre cell, scans since)

    # ---------------------------------------------------------------- geometry
    def _points(self, raw_deg, r):
        """Car-frame points (x ahead, y left) of the usable returns."""
        r = np.asarray(r, np.float64)
        ang = raw_to_car_angles(np.asarray(raw_deg, np.float64), self.forward_deg)
        ok = np.isfinite(r) & (r > MIN_R) & (r < MAX_R)
        return np.c_[self.lx + r[ok] * np.cos(ang[ok]), self.ly + r[ok] * np.sin(ang[ok])]

    @staticmethod
    def _to_world(pose, pts):
        c, s = math.cos(pose[2]), math.sin(pose[2])
        return np.c_[pose[0] + c * pts[:, 0] - s * pts[:, 1], pose[1] + s * pts[:, 0] + c * pts[:, 1]]

    def _cells(self, xy):
        return np.floor((xy - self.origin) / RES).astype(np.int64)

    # ---------------------------------------------------------------- matching
    def _match(self, guess, pts):
        """Best pose near guess: correlative search on a blurred occupancy patch around the car."""
        cx, cy = self._cells(np.array([[guess[0], guess[1]]]))[0]
        f = self._f
        if f is None or f[4] >= 5 or max(abs(cx - f[3][0]), abs(cy - f[3][1])) > 10:
            half = int(MAX_R / RES) + 16              # the car may move 10 cells before it is rebuilt
            x0, y0 = max(cx - half, 0), max(cy - half, 0)
            occ = self.L[y0:min(cy + half, self.n), x0:min(cx + half, self.n)] > 0.5
            f = self._f = [_field(occ), x0, y0, (cx, cy), 0, int(occ.sum())]
        f[4] += 1
        field, x0, y0 = f[0], f[1], f[2]
        if f[5] < 30:
            return guess, 0.0
        if len(pts) > 180:
            pts = pts[np.linspace(0, len(pts) - 1, 180).astype(int)]
        h, w = field.shape

        def score(cands):
            best, best_s = None, -1.0
            for th in sorted({c[2] for c in cands}):
                c, s = math.cos(th), math.sin(th)
                rx, ry = c * pts[:, 0] - s * pts[:, 1], s * pts[:, 0] + c * pts[:, 1]
                xy = np.array([(cc[0], cc[1]) for cc in cands if cc[2] == th])
                gx = np.floor((xy[:, :1] + rx[None, :] - self.origin) / RES).astype(np.int64) - x0
                gy = np.floor((xy[:, 1:] + ry[None, :] - self.origin) / RES).astype(np.int64) - y0
                inside = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)
                v = np.where(inside, field[np.clip(gy, 0, h - 1), np.clip(gx, 0, w - 1)], 0.0).sum(axis=1)
                i = int(np.argmax(v))
                if v[i] > best_s:
                    best_s, best = float(v[i]), (float(xy[i, 0]), float(xy[i, 1]), th)
            return best, best_s

        def grid(center, dxy, nxy, dth, nth):
            return [(center[0] + i * dxy, center[1] + j * dxy, center[2] + k * dth)
                    for i in range(-nxy, nxy + 1) for j in range(-nxy, nxy + 1) for k in range(-nth, nth + 1)]

        _, s0 = score([tuple(guess)])
        best, s1 = score(grid(guess, 0.03, 3, math.radians(1.5), 4))
        best, s2 = score(grid(best, 0.01, 2, math.radians(0.5), 2))
        # keep the odometry unless the match is clearly better (corridors can slide along their length)
        return (best, s2) if s2 > 1.05 * s0 + 1.0 else (tuple(guess), s0)

    # ---------------------------------------------------------------- map update
    def _insert(self, pose, pts):
        o = np.array([pose[0] + math.cos(pose[2]) * self.lx - math.sin(pose[2]) * self.ly,
                      pose[1] + math.sin(pose[2]) * self.lx + math.cos(pose[2]) * self.ly])
        w = self._to_world(pose, pts)
        d = w - o
        dist = np.hypot(d[:, 0], d[:, 1])
        m = int(np.ceil(FREE_R / RES))
        f = (np.arange(m) * RES)[None, :]                                   # samples along each ray
        use = f < (np.minimum(dist, FREE_R + RES)[:, None] - RES)          # stop a cell short of the hit
        u = d / dist[:, None]
        fx = (o[0] + u[:, :1] * f)[use]
        fy = (o[1] + u[:, 1:] * f)[use]
        fc = self._cells(np.c_[fx, fy])
        hc = self._cells(w)
        ok_f = np.all((fc >= 0) & (fc < self.n), axis=1)
        ok_h = np.all((hc >= 0) & (hc < self.n), axis=1)
        free = np.unique(fc[ok_f, 1] * self.n + fc[ok_f, 0])
        hit = np.unique(hc[ok_h, 1] * self.n + hc[ok_h, 0])
        free = np.setdiff1d(free, hit, assume_unique=True)
        flat = self.L.reshape(-1)
        flat[free] = np.maximum(flat[free] + L_FREE, L_MIN)
        flat[hit] = np.minimum(flat[hit] + L_HIT, L_MAX)

    def add(self, t, odo, raw_deg, r):
        """One scan: odo = (x, y, yaw) from the car's odometry at that scan (NaN -> none)."""
        t0 = time.perf_counter()
        pts = self._points(raw_deg, r)
        odo = tuple(float(v) if np.isfinite(v) else 0.0 for v in odo)
        if self.pose is None:
            guess = odo
        else:
            guess = _compose(self.pose, _between(self.odo_last, odo))
        self.odo_last = odo
        if len(pts) < 20:
            self.pose = guess
        else:
            self.pose = self._match(guess, pts)[0] if self.n_scans else guess
            self._insert(self.pose, pts)
        self.poses.append((float(t), *self.pose))
        self.n_scans += 1
        self.ms.append(1e3 * (time.perf_counter() - t0))

    # ---------------------------------------------------------------- output
    def image(self, scale=3):
        known = np.abs(self.L) > 0.1
        if not known.any():
            return np.full((10, 10, 3), 205, np.uint8)
        rows, cols = np.flatnonzero(known.any(axis=1)), np.flatnonzero(known.any(axis=0))
        r0, r1 = max(rows[0] - 10, 0), min(rows[-1] + 10, self.n - 1)
        c0, c1 = max(cols[0] - 10, 0), min(cols[-1] + 10, self.n - 1)
        L = self.L[r0:r1 + 1, c0:c1 + 1]
        g = np.full(L.shape, 205, np.uint8)
        g[L < -0.1] = 255
        g[L > 0.5] = 0
        img = np.repeat(g[:, :, None], 3, axis=2)
        if self.poses:
            P = np.array(self.poses)[:, 1:3]
            c = self._cells(P) - [c0, r0]
            ok = (c[:, 0] >= 0) & (c[:, 0] < img.shape[1]) & (c[:, 1] >= 0) & (c[:, 1] < img.shape[0])
            img[c[ok, 1], c[ok, 0]] = (220, 30, 30)
            x, y = c[-1]
            img[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3] = (30, 60, 230)
        img = img[::-1]                                     # north (+y, the car's start-left) up
        return np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)

    def save(self, prefix):
        prefix = str(prefix)
        _write_png(prefix + ".png", self.image())
        np.savez_compressed(prefix + ".npz", logodds=self.L.astype(np.float16), res=RES, origin=self.origin,
                            poses=np.array(self.poses, np.float32), forward_deg=self.forward_deg)


def _write_png(path, rgb):
    """RGB uint8 array -> PNG, with zlib only (no matplotlib or PIL needed on the Pi)."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[i].tobytes() for i in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                 + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    os.replace(tmp, path)                                    # a reader never sees half a file


# -------------------------------------------------------------------- live, in its own process
def _live(q, prefix, forward_deg, every_s):
    try:
        os.nice(19)
    except (AttributeError, OSError):
        pass
    m = Mapper(forward_deg)
    last = time.monotonic()
    end = False
    while not end:
        item = q.get()
        while item is not None:                    # busy -> only the newest scan is mapped
            try:
                nxt = q.get_nowait()
            except queue.Empty:
                break
            if nxt is None:
                end = True
                break
            item = nxt
        if item is None:
            break
        t, x, y, yaw, raw_deg, r = item
        try:
            m.add(t, (x, y, yaw), raw_deg, r)
        except Exception as e:                       # never let one bad scan end the map
            print(f"[map] scan at {t:.1f} s skipped: {e!r}", flush=True)
        if time.monotonic() - last >= every_s:
            m.save(prefix)
            last = time.monotonic()
    m.save(prefix)
    if m.ms:
        print(f"[map] {m.n_scans} scans mapped, {np.mean(m.ms):.0f} ms each (max {np.max(m.ms):.0f}); "
              f"{prefix}.png", flush=True)


class LiveMap:
    """car_loop.py side: put() never blocks; close() lets the mapper write the final map."""

    def __init__(self, prefix, forward_deg=0.0, every_s=5.0):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")                # a fresh interpreter: nothing of the BLE/asyncio state
        self.q = ctx.Queue(maxsize=3)
        self.p = ctx.Process(target=_live, args=(self.q, str(prefix), forward_deg, every_s), daemon=True)
        self.p.start()
        self.dropped = 0

    def put(self, t, odo, raw_deg, r):
        try:
            self.q.put_nowait((t, odo[0], odo[1], odo[2], np.asarray(raw_deg, np.float32), np.asarray(r, np.float32)))
        except queue.Full:
            self.dropped += 1

    def close(self, timeout=15.0):
        try:
            self.q.put(None, timeout=2.0)
        except queue.Full:
            pass
        self.p.join(timeout)
        if self.p.is_alive():
            self.p.terminate()


# -------------------------------------------------------------------- offline
def from_drive(path, forward_deg=None):
    d = np.load(path, allow_pickle=True)
    cols = [str(c) for c in d["cols"]]
    L = d["log"]
    if forward_deg is None:
        meta = Path(str(path).replace(".npz", ".json"))
        forward_deg = 0.0
        if meta.exists():
            import json
            forward_deg = float(json.loads(meta.read_text()).get("forward_deg", 0.0))
    m = Mapper(forward_deg)
    t_log = L[:, cols.index("t")]
    has_odo = "odo_x" in cols
    scan_t, scan_deg, scan_m = d["scan_t"], d["scan_deg"], d["scan_m"]      # load once (npz reads lazily)
    for k, ts in enumerate(scan_t):
        i = int(np.argmin(np.abs(t_log - ts)))
        odo = (L[i, cols.index("odo_x")], L[i, cols.index("odo_y")], L[i, cols.index("odo_yaw")]) if has_odo else (0, 0, 0)
        m.add(float(ts), odo, scan_deg[k], scan_m[k])
    return m


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("drive", help="logs/<run>.npz saved with --save-scans")
    ap.add_argument("--out", default=None, help="prefix of the .png and .npz (default: next to the drive, _map)")
    ap.add_argument("--forward-deg", type=float, default=None)
    a = ap.parse_args()
    m = from_drive(a.drive, a.forward_deg)
    out = a.out or str(a.drive).replace(".npz", "_map")
    m.save(out)
    print(f"{m.n_scans} scans, {np.mean(m.ms):.1f} ms each on this machine (max {np.max(m.ms):.1f}); {out}.png")
