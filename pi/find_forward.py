"""T4: measure which raw lidar angle points along the car's nose.

    python3 pi/find_forward.py capture base.npz      # nothing in front of the car
    (put a box or book upright about 30 cm straight in front of the nose, centred)
    python3 pi/find_forward.py compare base.npz      # prints the box's raw angle = FORWARD_DEG

Each capture is the per-bin median of 2 s of scans (180 bins of 2 deg). The box shows up as bins that
got at least 10 cm nearer; their range-weighted centre is reported, with the range, so it can be checked
against the 30 cm. Also prints which way the angles run if the box is moved a little to the left: run
compare again with the box ~10 cm to the left of centre (raw angle should DEcrease if angles increase
clockwise, as INTERFACES.md says).
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lidar import Lidar, resample  # noqa: E402


def capture(seconds=2.0):
    lid = Lidar().start()
    rows = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        if lid.wait(0.5):
            _, deg, r = lid.latest()
            rows.append(resample(deg, r)[1])
    lid.stop()
    rows = np.array(rows)
    rows[rows == 0] = np.nan
    with np.errstate(all="ignore"):
        return (np.arange(180) + 0.5) * 2.0, np.nanmedian(rows, axis=0), len(rows)


if __name__ == "__main__":
    cmd, path = sys.argv[1], sys.argv[2]
    deg, r, n = capture()
    if cmd == "capture":
        np.savez(path, deg=deg, r=r)
        print(f"baseline saved ({n} scans)")
    else:
        base = np.load(path)["r"]
        nearer = np.nan_to_num(base, nan=12.0) - np.nan_to_num(r, nan=12.0)
        hit = (nearer > 0.10) & np.isfinite(r) & (r < 1.0)
        if not hit.any():
            print("nothing new within 1 m (is the box there?)")
            sys.exit(1)
        # biggest contiguous group of changed bins (wrapping at 360)
        idx = np.flatnonzero(hit)
        groups, cur = [], [idx[0]]
        for i in idx[1:]:
            if i == cur[-1] + 1:
                cur.append(i)
            else:
                groups.append(cur)
                cur = [i]
        groups.append(cur)
        if len(groups) > 1 and groups[0][0] == 0 and groups[-1][-1] == 179:
            groups[0] = groups.pop() + groups[0]
        g = max(groups, key=len)
        ang = np.unwrap(np.deg2rad(deg[g]))
        centre = np.rad2deg(np.mean(ang)) % 360.0
        print(f"new object at raw {centre:.1f} deg (bins {deg[g[0]]:.0f}-{deg[g[-1]]:.0f}), range {np.nanmedian(r[g]):.2f} m, "
              f"{len(g)} bins; other changed groups: {len(groups) - 1}")
