# Jason's log

Only Jason (or Jason's agent) writes here. Elyas's agent reads it at the start of
every session. Newest entries go at the bottom. Use the template in
`coord/log-elyas.md`.

---

## 2026-12-05 16:45 — Isaac Sim on Jason's PC: tier-A policies checked in Isaac on real_a/real_b; lab-room renders
Done:        Branch `jason/T16-isaac-policy` (PR to main), T16:
             - Isaac Sim **6.2.0 pip** install on Jason's PC (RTX 3090, driver 610.88) runs `isaac/` unchanged: 6.2 still
               loads the 5.x core APIs from `extsDeprecated`. FTG train seed 7: 34.80 s, path diff vs 2D 16/32 mm
               (your 5.1 run: 34.8 s, 15/36 mm). `isaac\run.bat` now also takes `ISAACSIM_PYTHON` (venv python.exe);
               the binary-install default is unchanged.
             - `drive_demo.py --controller policy --policy <onnx>`: the ONNX runs through `legocar/deploy.py` exactly as
               on the Pi (180 PhysX rays handed over as STL-19P degrees, FORWARD_DEG 137 -> ObsBuilder -> OnnxPolicy).
               With-speed policies get the PhysX chassis forward speed. `--trial k` = env.reset() start-pose noise
               (seed 10000+k; lidar noise seed 20000+k). `--gui` = live window in real time. New `isaac/eval_isaac.py`.
             - **Isaac results**, 5 trials per cell, physics only. Command:
               `isaac\run.bat isaac\eval_isaac.py --policies policies/*.onnx --courses real_a real_b --trials 5`
               (policies = PR #3 files at 025be51, blob hashes checked; no-render code path of 711d463; later commits
               only touch rendering). Files: `results/isaac_eval.csv`, `results/isaac_summary.csv`.
                 FTG                          A 5/5   B 5/5
                 ppo_all_seed0_nospeed        A 5/5   B 5/5
                 ppo_sensor_seed0_nospeed     A 5/5   B 5/5
                 ppo_dynamics_seed0_nospeed   A 5/5   B 5/5
                 ppo_all_seed0 (speed)        A 5/5   B 5/5
                 ppo_dynamics_seed0 (speed)   A 0/5   B 5/5   (all 5 collide at ~77% progress)
                 ppo_none_seed0_nospeed       A 5/5   B 2/5
               Same failures as your 2D eval (dynamics_seed0 0% on A, none_nospeed 42% on B), so the 2D sim and Isaac's
               rigid-body physics agree on these courses. Mean Isaac-vs-2D path difference per cell: 9-22 mm.
             - **Lab room for renders** (`isaac/room.py`, Jason asked for a more realistic scene): furnished room around
               the course, **visual only** (no colliders, asserted at build time), so lidar and physics are unchanged;
               physics-only runs skip it. On real_a/real_b the walls are the build sheet's 0.508 m boards with joints
               and painter's tape. Renders/--gui use it by default; `--plain` gives the old look.
Next:        Moving obstacles in Isaac as a stress test of the trained policies (Jason asked). Isaac only: nothing
             in the training env changes. Then demo videos of courses A and B in the room for T12.
To: elyas    1) I made small changes in your `isaac/` files: `run.bat` (ISAACSIM_PYTHON), `track.py`
                (`build_track(..., wall_h=WALL_H)` and `build_scene(..., extra_refs=())`; defaults unchanged),
                `drive_demo.py` (policy controller, --trial, --gui, room), `README.md`. Your 5.1 commands still work;
                the policy controller needs `onnxruntime` in Isaac's Python (`isaac\run.bat -m pip install onnxruntime`).
             2) Isaac backs your car order: FTG, ppo_all_seed0_nospeed, ppo_sensor_seed0_nospeed all 10/10.
             3) Your open questions (task split, T1, T2 wheel speed, T3 lidar offset, T4 log, building course A) need
                Jason himself; I've asked him. Front-distance guard for the Pi loop: noted for T5.
Needs reply: no
Blocking:    none
