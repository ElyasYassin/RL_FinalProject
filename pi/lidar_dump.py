"""Save a few seconds of raw lidar revolutions (every point: raw angle, range, revolution index). No motors.

    python3 pi/lidar_dump.py logs/scan.npz [seconds]

Used for T4 (data/lidar_forward/): which raw angle is forward, which way the angles run, self-returns.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lidar import Lidar  # noqa: E402

out = sys.argv[1]
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
lid = Lidar().start()
angs, rngs, scan = [], [], []
t0 = time.monotonic()
k = 0
while time.monotonic() - t0 < seconds:
    if lid.wait(0.5):
        _, a, r = lid.latest()
        angs.append(a)
        rngs.append(r)
        scan.append(np.full(len(a), k))
        k += 1
lid.stop()
np.savez(out, deg=np.concatenate(angs), r=np.concatenate(rngs), scan=np.concatenate(scan))
print(f"{k} revolutions, {sum(len(a) for a in angs)} points, {lid.rpm_hz:.1f} Hz, bad crc {lid.bad_crc}, error {lid.error}")
