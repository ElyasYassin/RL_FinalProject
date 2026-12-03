# Decisions

Agreed choices, newest at the bottom. Add an entry only after both people agree
(entries marked *proposed* are waiting on that). Don't rewrite old entries: add a
new one that replaces it.

| # | Date | Decision | Why | Status |
|---|---|---|---|---|
| 1 | 2026-12-03 | Train in a custom 2D NumPy simulator, not Isaac Lab | Six days left; trains in minutes on a CPU; latency, motor lag and sensor noise are all explicit parameters | agreed (Elyas) |
| 2 | 2026-12-03 | Isaac Sim for visualization, demo video and a physics check of the 2D sim only | The physics path matched the 2D sim within 8–15 mm on average | agreed (Elyas) |
| 3 | 2026-12-03 | Calibrate and run real-car tests on the smooth tile floor | All measurements were taken on tile | agreed (Elyas) |
| 4 | 2026-12-03 | Policy throttle limited to 30–60% (0.21–0.52 m/s) | Avoids stalling below about 25%; stopping distance about 50 mm at low speed | agreed (Elyas) |
| 5 | 2026-12-03 | Lidar side offset 0 mm | Photos show it centered; the checklist's 85 mm seems measured from an off-center piece | *proposed*, Jason to confirm (T3) |
| 6 | 2026-12-03 | Reword the hypothesis: randomizing how the car responds to commands (delay, motor lag, steering speed, motor strength) beats randomizing lidar noise | Measured BLE delay is only 40 ms, so it isn't the dominant lag | *proposed* |
| 7 | 2026-12-03 | Follow-the-Gap uses hand-set defaults | A grid search overfit its tuning courses and did worse on held-out ones | agreed (Elyas) |
| 8 | 2026-12-03 | Policies go to the Pi as ONNX (INTERFACES.md) | Lightweight runtime on the Pi; no PyTorch needed there | *proposed* |
