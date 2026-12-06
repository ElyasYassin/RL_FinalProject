"""Drive an exported ONNX policy in the simulator through the car's code path.

  python scripts/eval_onnx_sim.py policies/ppo_all_seed0_nospeed.onnx --course real_a --episodes 20

Each step, the simulator's raw 180-beam scan is converted to STL-19P degrees (clockwise,
with a FORWARD_DEG offset), then legocar.deploy rebuilds the observation exactly as the Pi
will: raw_to_car_angles -> bin_scan -> ObsBuilder -> OnnxPolicy -> to_command. Two checks:
  1. the rebuilt observation equals the simulator's own observation at every step;
  2. the success rate matches scripts/eval_policy.py for the same policy and courses.
If both hold, the Pi-side pipeline has no angle, sign, ordering or scaling bug.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from legocar.deploy import N_BEAMS, N_SCANS, STOP_BELOW, ObsBuilder, OnnxPolicy, car_to_raw_degrees, to_command  # noqa: E402
from legocar.params import NOMINAL  # noqa: E402
from train.common import SHIFTS, TEST_SEED0, make_env  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("--course", default="real_a")
    ap.add_argument("--shift", default="nominal", choices=list(SHIFTS))
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--forward-deg", type=float, default=137.0,
                    help="any value: the check must pass whatever the sensor's forward angle is")
    a = ap.parse_args()

    policy = OnnxPolicy(a.onnx)
    ver = policy.version
    env = make_env("none", a.course, policy.include_speed, **({"obs_version": ver} if ver != 1 else {})).unwrapped
    builder = ObsBuilder(policy.include_speed, a.forward_deg, version=ver)
    i_speed = N_SCANS[ver] * N_BEAMS
    raw_deg = car_to_raw_degrees(env._raw_offsets, a.forward_deg)
    outcomes, max_diff = [], 0.0
    for ep in range(a.episodes):
        sim_obs, _ = env.reset(seed=TEST_SEED0 + ep, options={"params": SHIFTS[a.shift] or NOMINAL})
        builder.reset()
        done = False
        while not done:
            speed = float(sim_obs[i_speed]) if policy.include_speed else None   # the "measured" speed
            obs = builder.build(raw_deg, env._last_raw, speed)
            max_diff = max(max_diff, float(np.abs(obs - sim_obs).max()))
            action = policy(obs)
            builder.record(action)
            steer, thr = to_command(action, ver)
            # back to the env's action units (the env applies the same throttle map)
            if ver == 1:
                a_thr = (thr - 30.0) / 15.0 - 1.0
            else:
                a_thr = -1.0 if thr == 0.0 else STOP_BELOW + (thr - 30.0) / 30.0 * (1.0 - STOP_BELOW)
            sim_obs, _, term, trunc, info = env.step(np.array([steer, a_thr]))
            done = term or trunc
        outcomes.append("S" if info["success"] else "C" if info["collision"] else "T")
    succ = outcomes.count("S") / len(outcomes)
    print(f"{Path(a.onnx).name} on {a.course}:{a.shift}, forward_deg={a.forward_deg}: "
          f"success {succ:.0%} ({''.join(outcomes)}), max |pi obs - sim obs| = {max_diff:.1e}")
    if max_diff > 1e-5:
        print("FAIL: the car-side observation differs from the simulator's")
        sys.exit(1)


if __name__ == "__main__":
    main()
