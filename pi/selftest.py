"""Pi self-test: can this machine run the car-side pipeline fast enough? No hardware needed.

    python3 pi/selftest.py          (from the repo or bundle root: legocar/ and policies/ next to pi/)

For each ONNX policy in policies/: builds observations from synthetic STL-19P scans (a 1 m corridor
with a box ahead, 1 cm noise) through legocar.deploy exactly as the car loop will, runs the policy
and the RecoveryGuard, and times both. The car loop runs at 10 Hz, so policy + guard must stay well
under 100 ms per scan.
"""
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent   # repo root (or the bundle root on the Pi)
sys.path.insert(0, str(HERE))
from legocar.deploy import ObsBuilder, OnnxPolicy, car_to_raw_degrees, raw_to_car_angles, to_command  # noqa: E402
from legocar.guard import RecoveryGuard  # noqa: E402

FORWARD_DEG = 0.0            # STL-19P angle that points along the car's nose, measured (data/lidar_forward/)


def corridor_scan(rng, n=450, width=1.0, box_at=0.8):
    """Ranges (m) a lidar in the middle of a straight corridor would see, plus a box ahead on the left."""
    a = -np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n          # car frame, CCW from forward
    with np.errstate(divide="ignore"):
        r_wall = np.where(np.abs(np.sin(a)) > 1e-6, (width / 2) / np.abs(np.sin(a)), np.inf)
    r = np.minimum(r_wall, 12.0)
    box = (np.cos(a) > 0) & (np.abs(np.tan(a) * box_at) < 0.2) & (np.sin(a) > -0.05)
    r = np.where(box, box_at / np.maximum(np.cos(a), 1e-3), r)
    r = r + rng.normal(0, 0.01, n)
    return car_to_raw_degrees(a, FORWARD_DEG), r


def main():
    import onnxruntime as ort
    print(f"python {platform.python_version()} on {platform.machine()} ({platform.platform()})")
    print(f"numpy {np.__version__}, onnxruntime {ort.__version__}")
    rng = np.random.default_rng(0)
    worst = 0.0
    scans = [corridor_scan(rng) for _ in range(50)]
    for f in sorted((HERE / "policies").glob("*.onnx")):
        pol = OnnxPolicy(str(f))
        ob = ObsBuilder(include_speed=pol.include_speed, forward_deg=FORWARD_DEG, n_beams=pol.n_beams)
        ob.reset()
        guard = RecoveryGuard()
        t_pol, t_guard = [], []
        for k in range(300):
            raw_deg, r = scans[k % len(scans)]
            t0 = time.perf_counter()
            obs = ob.build(raw_deg, r, 0.3 if pol.include_speed else None)   # with-speed policies: 0.3 m/s
            a = pol(obs)
            ob.record(a)
            t1 = time.perf_counter()
            steer, thr = to_command(a)
            guard(steer, thr, raw_to_car_angles(raw_deg, FORWARD_DEG), r, k * 0.1)
            t2 = time.perf_counter()
            t_pol.append(t1 - t0); t_guard.append(t2 - t1)
        tp, tg = np.array(t_pol[20:]) * 1e3, np.array(t_guard[20:]) * 1e3
        worst = max(worst, float((tp + tg).max()))
        print(f"{f.stem:44s} obs+policy {tp.mean():5.2f} ms (max {tp.max():5.2f})   guard {tg.mean():5.2f} ms "
              f"(max {tg.max():5.2f})   last command steer {steer:+.2f} throttle {thr:.0f} %")
    print(f"worst policy + guard time per scan: {worst:.1f} ms -> " + ("OK for 10 Hz" if worst < 50 else "TOO SLOW for 10 Hz"))


if __name__ == "__main__":
    main()
