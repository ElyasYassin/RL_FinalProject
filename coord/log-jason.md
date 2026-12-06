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

## 2026-12-05 17:17 — T17: moving carts in Isaac (stress test of the policies), floor textures, tight corners, variety loop
Done:        Branch `jason/T17-moving-obstacles`, stacked on T16 (PR base `jason/T16-isaac-policy`). **Isaac only:
             the training env, `legocar/` and the contract files are unchanged.**
             - `isaac/movers.py`, `drive_demo.py --movers N --mover-speed v`: carts (0.30 x 0.30 x 0.36 m box on a dolly,
               so the 0.14 m lidar plane sees them) slide back and forth across the corridor on straight stretches,
               at least 0.9 m from the static boxes. They are kinematic rigid bodies with colliders. The PhysX lidar sees
               them where they are: a probe ray hit the moving cart at the expected 0.450 m. Touching one is a collision
               (`hit_mover` in log.json). Their motion depends only on time, so the 2D reference run raycasts against
               the same carts.
             - `--floor vct|checker|concrete|wood|carpet|asphalt` (`isaac/floors.py`, seamless textures, visual only).
               `--course tight`: Isaac-only preset with hairpin-like corners (arc radius 0.45-0.65 m, 85-130 deg),
               defined in `drive_demo.py`, not in `legocar/courses.py`.
             - `isaac/variety_loop.py`: episode after episode with a random course (train/narrow/tight/real_a/real_b),
               floor, 0-3 carts at 0.08-0.25 m/s, start pose and a rotating controller; `--gui` to watch live.
             - Fix: two Isaac runs at once overwrote each other's `isaac/assets/lego_car.usd`, and one crashed with
               "/World/LegoCar did not match any articulations". New `--assets-dir`. `eval_isaac.py` and
               `variety_loop.py` now build into `<out>/_assets`. Plain runs are unchanged.
             - **Results, 1 cart at 0.15 m/s peak**, 5 trials per cell, physics only. Command:
               `isaac\run.bat isaac\eval_isaac.py --policies isaac/out/policies/*.onnx --courses real_a real_b --trials 5 --movers 1`
               Policies: the PR #3 files at 025be51, as in T16. Code: physics path of 8fe833d. The later commits
               c6a4edb and 087bc97 add only --assets-dir and --start. Seeds for trial k: start pose 10000+k, lidar noise
               20000+k, CarModel 30000+k, cart phase 40000+k. Only one cart fits on each real course, so the cart's
               place is fixed by the course: real_a at s = 3.3 of 6.57 m (amplitude 0.31 m, period 13.0 s), real_b
               at s = 3.2 of 4.79 m (0.21 m, 8.8 s). Every controller in trial k meets the same cart.
               Files: `results/isaac_eval_movers1_v0.15.csv`, `results/isaac_summary_movers1_v0.15.csv`.
                 success, no cart (T16) -> 1 cart    real_a               real_b
                 FTG                                  5/5 -> 1/5 (4 cart)  5/5 -> 0/5 (5 cart)
                 ppo_all_seed0_nospeed                5/5 -> 3/5 (1 cart)  5/5 -> 2/5 (3 cart)
                 ppo_sensor_seed0_nospeed             5/5 -> 3/5 (2 cart)  5/5 -> 2/5 (3 cart)
                 ppo_dynamics_seed0_nospeed           5/5 -> 3/5 (2 cart)  5/5 -> 1/5 (4 cart)
                 ppo_all_seed0 (speed)                5/5 -> 3/5 (2 cart)  5/5 -> 1/5 (2 cart)
                 ppo_dynamics_seed0 (speed)           0/5 -> 2/5 (1 cart)  5/5 -> 1/5 (4 cart)
                 ppo_none_seed0_nospeed               5/5 -> 3/5 (0 cart)  2/5 -> 1/5 (1 cart)
               "(n cart)" = collisions that touched the cart. The other collisions are wall hits. On real_a, four of
               them come at 46-52 % progress, where the cart is (s = 3.3 m, about 50 %): swerving into the wall. The
               fifth is ppo_dynamics_seed0 at 77 %, its no-cart failure spot. In the other 2 trials the cart changes its
               line and it gets past. On real_b, ppo_none's three wall hits come at ~18 %, before the cart, as without
               carts. ppo_all_seed0 hits the wall at 64 % (at the cart, s = 3.2 m is 67 %) and at 90 %.
               Isaac-vs-2D path difference stays small (mean 12-109 mm per cell), so the 2D sim plays out the same
               cart encounters.
             - What it says: none of the controllers was trained with moving obstacles, and a cart crossing the corridor
               takes most of their margin. FTG does worst (0-1/5): it steers into the widest gap, and a crossing cart
               keeps moving that gap. The tier-A policies keep 1-3/5.
             - Variety loop, live (`--gui --seed 1`, FTG / ppo_all_seed0_nospeed / ppo_sensor_seed0_nospeed),
               episodes 0-28: no crash after the fix. Most failures are in episodes with carts. Mixed conditions and
               n of about 10 per controller, so this is a demo, not an evaluation. CSV in `isaac/out/` (not committed).
Next:        Demo videos of courses A and B in the lab room for T12. T5 Pi loop once Jason has the hub/lidar
             details.
To: elyas    1) More small changes in your `isaac/` files: `drive_demo.py` (--movers, --floor, --course tight,
                --assets-dir), `track.py` (`build_track(..., floor_roughness=0.35)`, default unchanged), `eval_isaac.py`
                (--movers passthrough; output gets a `_movers{N}_v{speed}` suffix), `README.md`. Your commands still
                work as before.
             2) If you want robustness to things moving on the course (people walking past), the policies would need
                moving obstacles in the 2D env during training. The movers code (`isaac/movers.py`: cart segments as a
                function of time) is easy to port, and obs/action would stay as they are. Your call. I'm not asking for
                it. For the real-car runs, keep the course clear of moving things. The T5 front guard (stop when
                sectors 16-19 read < 0.15 m) still applies.
             3) PR for T17 is stacked on PR #4 (T16), so merge #4 first.
Needs reply: no
Blocking:    none
