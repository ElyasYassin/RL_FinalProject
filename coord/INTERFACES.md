# Interfaces (contract between the simulator and the car)

A policy trained in simulation only works on the car if both sides build the
observation and read the action identically. Change this file only by agreement
(see AGENTS.md); record changes in DECISIONS.md.

## Timing

- Control rate: **10 Hz**, one action per lidar scan.

## Lidar scan → binned ranges

- Function: `legocar.obs.bin_scan(angles, ranges, n_beams=36, max_range=3.0)`.
- Angles: **radians, counter-clockwise from the car's forward direction**. The
  STL-19P reports degrees increasing clockwise, so on the car use
  `angle = -deg2rad(raw_deg - FORWARD_DEG)`. `FORWARD_DEG` (the raw angle that
  points forward) is still to be measured (T4).
- Invalid returns (0, NaN, under 0.03 m) are ignored. A sector with no valid return
  reads `max_range`.
- Sector `k` covers `[-pi + k*w, -pi + (k+1)*w)` with `w = 2*pi/36`. Sector 0 looks
  straight back; sector 18 starts straight ahead.

## Observation vector (float32, length 43)

| Index | Content | Scaling |
|---|---|---|
| 0–35 | binned ranges | meters / 3.0, in [0, 1] |
| 36 | measured forward speed | m/s / 1.0, clipped to [0, 2] |
| 37–42 | last 3 actions, oldest first: `[steer, throttle] × 3` | raw actions in [-1, 1] |

- After a reset the action history is `[0, -1]` three times.
- **Open (T2):** if the Pi can't measure speed, index 36 is removed and the
  observation length becomes 42. Training waits for this answer.

## Action

- `[steer, throttle]`, each in [-1, 1].
- Steering: linear map onto ±full lock. +1 is full left (counter-clockwise).
- Throttle: `throttle_pct = 30 + (a + 1) / 2 * 30`, so -1 → 30%, +1 → 60%.
  The car never commands below 30%, because it may not start from rest below about 25%.

## Policy file (for the Pi)

- Format: **ONNX**, input `obs` of shape `[1, 43]` float32, output `action` of shape
  `[1, 2]` float32 in [-1, 1] (deterministic: the mean action, already squashed).
- File: `policies/<algo>_<dr_mode>_seed<k>.onnx`, plus a matching `.json` file giving
  the observation length, commit, training steps and evaluation results.
