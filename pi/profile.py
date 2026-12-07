"""Median range per 10-degree raw sector over a saved car_loop log (--save-scans). usage: profile.py <log.npz> [forward_deg]"""
import sys
import numpy as np
d = np.load(sys.argv[1], allow_pickle=True)
fwd = float(sys.argv[2]) if len(sys.argv) > 2 else 137.0
deg = np.concatenate(d["scan_deg"]); m = np.concatenate(d["scan_m"])
print(f"raw deg : median range (m) per 10-deg sector; F = assumed forward ({fwd:.0f})")
cells = []
for a0 in range(0, 360, 10):
    sel = (deg >= a0) & (deg < a0 + 10) & (m > 0)
    mark = "F" if a0 <= fwd < a0 + 10 else " "
    cells.append(f"{a0:3d}{mark}:{(np.median(m[sel]) if sel.any() else 0):4.2f}")
for k in range(0, 36, 6):
    print("  ".join(cells[k:k + 6]))
