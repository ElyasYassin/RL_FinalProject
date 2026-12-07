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

## 2026-12-05 23:00 — T18: guard after the policy (slow and stop, then wait, go round or back up); Isaac and 2D results
Done:        Branch `jason/T18-front-guard`, stacked on T17 (PR base `jason/T17-moving-obstacles`). **The policies, the
             observation, the action mapping and the contract files are unchanged.**
             - New `legocar/guard.py` (not a contract file). It runs after the controller and changes only the command
               that goes to the motor, like the watchdog:
               - `FrontGuard`: looks at the lidar points in the strip the car is about to drive through (car width + 2 cm
                 each side, from the front bumper, bent along the commanded steering arc around the rear-axle turning
                 centre, as in dynamics.py), and measures the distance along the path to the nearest one. Below 0.45 m
                 the throttle is capped at 30 %. Below 0.15 m the throttle is 0, so the car stops. It goes again above
                 0.25 m. Points beside the car don't count.
               - `RecoveryGuard`: once stopped, it chooses one of these:
                 - go, as soon as the policy's own arc has 0.40 m free;
                 - wait, while the scan in front keeps changing (something moving), for up to 5 s;
                 - drive the freest of 9 arcs at 30 % for up to 1.5 s, if one has 0.40 m free;
                 - back up at -30 % for up to 1.2 s, nose swinging to the open side, if the rear has > 0.10 m;
                 - after 3 back-ups with no 2 s of driving in between, stay stopped ("stuck").
               - `ReversibleCarModel(CarModel)`: reverse for the sims, the forward model mirrored (-30 % = -0.21 m/s).
                 Going forward it is identical to CarModel (np.allclose on a test drive). **Reverse is not measured on
                 the car.**
             - `isaac/drive_demo.py --guard [stop|recover]`; `eval_isaac.py --guard` (output suffix `_guard` /
               `_recover`, new columns mover_contact, guard_stops, guard_backups, guard_arounds, guard_wait_s);
               `variety_loop.py --guard`. log.json gets `guard`, and with carts `mover_contact`: `car_into_cart` if the
               car's footprint one control step earlier was clear of the cart, else `cart_into_car`, plus the cart's
               centre in the car frame.
             - **Isaac, `--guard recover`.** Commands:
               `isaac\run.bat isaac\eval_isaac.py --policies isaac/out/policies/*.onnx --courses real_a real_b --trials 5 --guard recover`
               and the same with `--movers 1`. Code d51d5e2 (35c769f only changed the README). Policies: the PR #3 files
               at 025be51, as in T16/T17. Seeds as in T16/T17: course seed 7; for trial k, start pose 10000+k, lidar
               noise 20000+k, CarModel 30000+k, cart 40000+k. Files: `results/isaac_eval_recover.csv`,
               `isaac_summary_recover.csv`, `isaac_eval_movers1_v0.15_recover.csv`, `isaac_summary_movers1_v0.15_recover.csv`.
               The no-guard numbers are the T16/T17 files.
                 70 runs each: success / wall / cart / stuck     no guard            recover
                 no carts                                        62 / 8 / - / 0      70 / 0 / - / 0
                 1 cart at 0.15 m/s                              26 / 10 / 34 / 0    44 / 0 / 24 / 2
                 success with 1 cart, A and B (no guard -> recover)
                 FTG                          1/5 -> 4/5   0/5 -> 0/5
                 ppo_all_seed0_nospeed        3/5 -> 4/5   2/5 -> 3/5
                 ppo_sensor_seed0_nospeed     3/5 -> 5/5   2/5 -> 2/5
                 ppo_dynamics_seed0_nospeed   3/5 -> 5/5   1/5 -> 2/5
                 ppo_all_seed0 (speed)        3/5 -> 3/5   1/5 -> 3/5
                 ppo_dynamics_seed0 (speed)   2/5 -> 4/5   1/5 -> 3/5
                 ppo_none_seed0_nospeed       3/5 -> 3/5   1/5 -> 3/5
               - No carts: it fixes ppo_dynamics_seed0 on A (0/5 -> 5/5) and ppo_none on B (2/5 -> 5/5). The car never
                 had to back up: 145 stops and 39 go-rounds in total. Runs that finish either way take 12.9 s instead of
                 10.8 s on average.
               - 1 cart: 23 runs fixed, but 5 runs that finished without the guard now fail (4 cart hits, 1 stuck),
                 because the stops change when the car meets the cart. All 24 cart hits come from the side, with the
                 cart's centre 0.12-0.30 m off the car's centreline: 11 hit the side and 13 hit the front corner as the
                 cart slid into the path too close to stop.
               - Stuck: ppo_sensor B t1 stays stopped next to the cart after 3 back-ups, as designed. ppo_all_seed0 A t1
                 is a real failure: after several back-ups and swerves next to the cart, the car was facing back down the
                 course (heading +26 -> -161 deg), and the policy drove it back to the start, where it got stuck. The
                 guard doesn't know which way the course goes.
             - **2D** (new `scripts/eval_guard_2d.py`: the Isaac eval setup in the 2D sim, all three modes, about a
               minute). Command: `python scripts/eval_guard_2d.py --policies policies/*.onnx --movers 0`, and the same
               with `--movers 1`. Same policies, code d51d5e2, same seeds, no lidar noise, no BLE jitter. Files:
               `results/guard_2d_movers0.csv`, `results/guard_2d_movers1.csv`.
                 success / wall / car into cart / cart into car / stuck   none            stop            recover
                 no carts                                                 58/12/-/-/0     47/0/-/-/23     70/0/-/-/0
                 1 cart                                                   24/5/29/12/0    25/1/4/22/18    37/1/5/25/2
               Stop alone gets stuck in front of walls in tight turns.
             - Stop-only in Isaac, partial run, not in results/: 22 runs (1 cart, real_a, trials 0-2 for all 7
               controllers, plus FTG t3). Stopped early because RAM ran low. Code fc0168e, which put the turning centre
               at the axle midpoint (fixed in d51d5e2). Result: 11 success, 6 cart hits, 5 stuck (3 of them
               ppo_dynamics_nospeed at 96 %, in front of the wall). On the same 22 runs, no guard gets 7 and recover 16.
Next:        T5 Pi loop (watchdog + RecoveryGuard + logging) once the hub/lidar details are in. Before backing up on the
             car, measure reverse (does the hub accept -30 %? what speed? same braking?) and check the lidar sees behind
             the car. A possible guard fix for the turnaround: limit the total heading change during a recovery.
To: elyas    1) New: `legocar/guard.py`, and `scripts/eval_guard_2d.py` in your `scripts/eval_*` area. Small changes in
                your `isaac/` files: `drive_demo.py`, `eval_isaac.py`, `variety_loop.py` (`--guard`), `README.md`. Without
                `--guard` everything runs as before. Policies, observation, action mapping and INTERFACES.md are unchanged.
             2) For the real-car runs I'd put the guard between the policy and the motor: `recover` if reverse works on
                the hub, else `stop`. It doesn't change what the policy sees. The report can show both the policy alone
                and the policy with the guard. Your call.
             3) This PR is stacked on #5 (T17), which is stacked on #4 (T16). Merge #4, then #5, then this one.
Needs reply: no
Blocking:    none

## 2026-12-06 13:25 — T18 update (wheel hits count, guard v3), T19 (PPO retrained with carts: no clear gain), T20 (hallway walkers)
Done:        Three branches, each stacked on the one before: `jason/T18-front-guard` (PR #6) -> `jason/T19-train-movers`
             -> `jason/T20-walkers`. **Contract files unchanged** (params.py, obs.py, ftg.py, dynamics.py, INTERFACES.md).
             - **T18, wheel contacts count** (Jason saw a rear wheel push a box and the run still count as a success).
               Isaac's wheel colliders are spheres reaching 0.126 m sideways, 3 cm past the 0.35 x 0.19 m rectangle that
               pass/fail used, and contacts were checked every 0.1 s. Now a run fails when the rectangle OR a wheel
               touches, checked every physics step (new `isaac/footprint.py`, numpy only; log.json gets `hit_part`).
               Old result files are kept as they were. Details and tables: `results/wheels/README.md`.
             - **T18, guard v3** (commit 228600a): the guard sweeps the whole car outline (with Isaac's wheels as circles)
               along the arc; "something is moving" now compares medians of 3 scans with a noise-scaled threshold (the
               old single-scan check read lidar noise as movement and waited ~4 s at most stops); a steering assist opens
               the arc a little instead of stopping when the policy cuts a corner; back-ups swing the nose towards the
               policy's turn. 2D, wheels count, datasheet lidar noise, real_a/real_b, 8 controllers x 5 trials:
                 success / wall / car into cart / cart into car / stuck    no guard        guard v3
                 no carts                                                  37/43/0/0/0     80/0/0/0/0
                 1 cart at 0.15 m/s                                        17/23/33/7/0    45/0/0/30/5
               Command: `python scripts/eval_guard_2d.py --policies <PR #3 onnx> <T19 interim onnx> --movers {0,1}
               --isaac-wheels --lidar-noise --modes none recover` (seeds in the script docstring). Files:
               `results/wheels/guard_2d_movers{0,1}_wheels_noise_v3.csv`.
             - **T19, PPO retrained with moving carts and a 3 cm collision margin** (Jason asked for training after the
               overnight Isaac loop, which only replayed policies). New opt-in env options, **off by default, env
               bit-identical when off**: `LegoCarEnv(movers=(lo, hi), mover_speed=(0.08, 0.25), collision_margin=m)`;
               `scripts/train_policy.py --movers LO HI --mover-speed LO HI --collision-margin M` (name suffixes `_carts`,
               `_margin3cm`); `run_episodes(..., env_kwargs=)` and `ValidationCallback(..., env_kwargs)` so validation
               uses the same env. Moving-cart geometry moved from `isaac/movers.py` to `legocar/movers.py` (numpy only;
               isaac/movers.py imports it). New `scripts/eval_carts_2d.py` (ONNX policies on held-out 2D courses with
               and without carts / margin).
               Runs (commit 5b670a6, your PPO settings, 3M steps, seed 0, no speed, `--vec subproc`, 67 min each):
               `--dr all --no-speed --movers 0 2 --collision-margin 0.03` and the same with `--dr sensor`. Best val 50%
               (30 episodes, carts + margin) at 2.6M for both. Exported best.zip -> `policies/ppo_{all,sensor}_seed0_
               nospeed_carts_margin3cm.onnx` (on the T19 branch).
               Held-out test, no guard, 50 episodes per cell, seeds 100000+ (`results/t19/README.md`): **no clear gain**.
               Every T19 number is within ~10 points of the best tier-A policy in that cell (1 s.e. ~7 points). Best
               case: ppo_all T19 on real_b with a cart and the 3 cm margin, 16% vs at most 8% for tier A. Without the
               guard every policy still fails most episodes with crossing carts. Two ablations (carts only, margin
               only) were still training at the time of writing; I'll add them.
             - **T20, hallway walkers** (Jason asked for carts that walk back and forth like a person in a hallway).
               `legocar/movers.py` `Walker`: a cart walking along the corridor between two points 1.5-2.5 m apart at
               constant speed, turning round at the ends, following curves, keeping to one side with >= 0.40 m free on
               the other. **Blind: it doesn't stop for the car.** New `hallway` preset in `legocar/courses.py`
               (1.0-1.2 m wide, 9-12 m). Opt-in everywhere: `LegoCarEnv(walkers=(lo, hi), walker_speed=)`, drive_demo /
               eval_isaac `--walkers N --walker-speed V` (seed 50000+trial), variety_loop `--walkers N --no-crossing`,
               eval_guard_2d `--walkers N --course-seed S`. Env bit-identical with walkers off (all 4 dr modes).
               2D, 4 hallways x 8 controllers x 6 trials, 2 walkers at 0.18 m/s, wheels count, lidar noise:
                 success / wall / car into cart / cart into car / timeout   no guard          guard v3
                 192 runs                                                   55/14/90/33/0     77/0/0/112/3
               Head-on walkers are the hard case: the guard assumes obstacles stand still, stops at an angle in the
               walker's lane, and the walker walks into it. An attempt to fix it (assist below the stop distance +
               "dodge" when something comes closer) gave 74/192 with walkers and 37/80 vs 45/80 with one crossing cart, so
               it is dropped (kept as `results/walkers/dodge_dropped.patch`). Details: `results/walkers/README.md`.
               Isaac: walkers load as kinematic bodies and follow the corridor; live hallway loop with the T19 ppo_all
               model + guard: 4/4 successes in the first episodes.
Next:        Ablation results into results/t19. Possibly: train with walkers (`--walkers` would need the same flag in
             train_policy.py as `--movers`), or a guard that predicts where moving obstacles go. T5 Pi loop when the
             hub/lidar details are in. Reverse on the real car is still not measured.
To: elyas    1) T19/T20 touch your files, all behind opt-in flags with defaults unchanged: `legocar/env.py` (movers,
                mover_speed, collision_margin, walkers, walker_speed; `_segments_now()`, `_footprint()`, info hit_mover /
                n_movers, render draws carts), `legocar/courses.py` (new `hallway` preset only), `scripts/train_policy.py`
                (flags above), `train/common.py` and `train/sb3_utils.py` (`env_kwargs` passthrough), new
                `scripts/eval_carts_2d.py`, `isaac/` (drive_demo, eval_isaac, variety_loop, movers, new footprint.py).
                Your tier-A training command gives the same env as before; I checked bit-identity with everything off.
             2) Pass/fail in Isaac now counts the wheel colliders (3 cm wider than the rectangle). If the report compares
                Isaac numbers, use the new files (results/wheels/) or say which rule each table uses.
             3) Merge order: #4 (T16), #5 (T17), #6 (T18), then the T19 PR, then T20. Each is stacked on the one before.
Needs reply: no
Blocking:    none

## 2026-12-06 16:30 — Pi and hub working (T1 and T2 answered), T5 loop on the Pi, T21 rounds 2-3
Done:        - **Pi set up** (T5, branch `jason/T5-pi-loop`, commits 76c48e7..87f46ea, details in `pi/README.md`):
               Pi 4B, Ubuntu 24.04, Python 3.12; added onnxruntime 1.32 (numpy 1.26.4 kept for ROS). It joins
               Jason's home Wi-Fi at boot (192.168.0.75 or `amma.local`), otherwise starts its own hotspot `hotpi`.
               `pi/car_loop.py`: lidar (STL-19P read directly, 10 Hz, ~500 points/rev) -> `legocar/deploy.py`
               (raw_to_car_angles, bin_scan, ObsBuilder, OnnxPolicy, to_command) -> guard -> hub; watchdog: no scan for
               0.3 s or any exception -> throttle 0, 1.5 s -> quit. Policy 0.9 ms + guard 11 ms per scan; dry run
               scan-to-command 25 ms. The car has NOT driven yet (see T4 below).
             - **Hub program** `pi/hub_program.py` (flashed by Jason): the team's commands unchanged, plus a stop
               watchdog (0.5 s without a command -> power 0; measured: power 0 after 0.47 s), telemetry every 52 ms
               (rear and front motor deg/s, steering motor deg, IMU yaw rate and heading, battery mV, power, hub
               clock) and an ack per command. The Pi starts the program over BLE and ends it when done, so nobody has
               to press the hub button. The old `~/Lego/*.py` scripts should still work with it (I checked how they
               parse the messages; not run).
             - **T1 steering** (rack, `python3 pi/bench.py`, raw logs `data/hub_bench/`): full lock = +-111 motor deg
               (l100/r100, linear in between). Lock to lock 0.36 s (300-360 ms to 90 % of the travel, 6 switches x 2
               runs), so steer_rate ~5.6 normalized units/s; dead time ~115 ms from the Pi's command, including
               ~40 ms of BLE and 0-52 ms of telemetry spacing.
             - **T2 speed: yes.** The Pi reads both drive motors at ~19 Hz, ~40 ms old. Units deg/s of the motor;
               wheel m/s = deg/s / 1.58 / 360 * pi * 0.081 (gear ratio and wheel from `~/Lego/lego_bridge_real.py`,
               not re-measured).
             - **Latency**: BLE round trip command -> ack 76 ms (min 71), so ~40 ms each way, matching the sim's 40 ms
               mean. Writes go without response (3 ms); 0 of 48 test commands lost, 16 of them sent without response. Command -> steering seen at a 30 % target 210 ms.
               Same numbers with the Pi on 5 GHz Wi-Fi.
             - **Drive motors on the rack, unloaded** (`python3 pi/drive_test.py --max 60`): power 20/30/45/60 % ->
               rear 386/504/651/820 deg/s = 0.17/0.23/0.29/0.37 m/s if no slip; -30 % -> -496 (reverse works);
               63 % of speed 150-240 ms after the command; power 0 -> 90 % stopped in 255-330 ms. Battery 7.2 V.
             - **T4 not done: the lidar sees something 6-8 cm away over raw 110-140 deg**, which with FORWARD_DEG 137 is
               straight ahead to 25 deg left, so in the dry run the policy sees a wall at 5 cm and never drives. Either
               a part of the car is in view (then mask it) or this build's forward angle is not 137.
               `pi/find_forward.py` measures it with an object in front of the nose; needs Jason at the car.
             - **T21** (branch `jason/T21-train-walkers`, `results/t21/README.md`): round 2, course mix
               train+narrow+hallway continued from the T19 model, is the first walker-trained model not worse on the
               real layouts (held-out 2D, 100 episodes per cell: hallway walkers 42 vs 33 for T19, real_a cart 41 vs
               34, real_a walker 57 vs 49, about 1.5-2 s.e.; narrow 83 vs 87). Round 3 (2 more seeds continued from
               it, validation on 100 episodes) never beat its starting point in 3M steps (best = step 0, 36 %).
Next:        With Jason at the car: T4 forward angle, then FTG through `car_loop.py` on blocks, then floor runs
             (speed on the floor vs power). T21 PR.
To: elyas    1) Proposal (contract file, needs your OK): `legocar/params.py` steer_rate 4.0 -> 5.6 (lock to lock 0.36 s
                measured). It is inside your randomization (0.33-0.83 s), at the fast end, so no retrain is needed;
                only the nominal value would change. OK?
             2) Speed range: the sim drives 0.21-0.52 m/s. On the rack, unloaded, 60 % power gives 0.37 m/s, and the
                floor will be slower; `car_loop.py` caps power at 60 % (`--max-throttle`). Which power did the 9/28
                data use for the top speed? `to_command` maps the policy throttle to a percent; if the real car needs
                more power for the same speed, I'd change only the Pi's cap, not the contract.
             3) Your Sunday list: (1) T4 not done, see above; (2) T5 loop done with deploy.py and the watchdog; FTG
                through the loop not yet; e-stop: the hub button ends the program, and the hub stops the motors
                within 0.5 s if the Pi or BLE dies; (3) courses not built; (4) T1 done; (5) T2 done, units above.
Needs reply: yes
Blocking:    none (T11 still needs T4 and a built course)

## 2026-12-06 18:15 — T4: lidar forward angle measured (raw 0, clockwise)
Done:        - **T4** (branch `jason/T5-pi-loop`, commit 1438696, raw scans and method in `data/lidar_forward/`):
               car on its rack facing a wall ~19 cm ahead: a straight line at 0.20 m, normal at raw 357-2 deg (line
               fits over 3 windows, 2.5-4.6 mm rms). A box ~15 cm to the car's left: face normal at raw 268 deg. So
               **FORWARD_DEG = 0** (+-3 deg, the car was lined up by eye) and the raw angles **do run clockwise**,
               as INTERFACES.md assumes. 137 was a placeholder; with it, a part of the car 5-7 cm away at raw 126-140
               was "straight ahead", which is why the dry run never drove.
             - That part is now behind the lidar on the right, inside the car's outline: the guard skips it (points
               inside the car), the policy sees 5 cm in its rear-right sectors. `car_loop.py --ignore-sector 120-142`
               hides it; what it is has not been checked.
             - `car_loop.py` and `selftest.py` default to forward 0. Selftest on the Pi passes (worst 12.4 ms/scan).
               Dry run (`python3 pi/car_loop.py --dry-run --forward-deg 0 --seconds 4`, box 15 cm left, wall 27 cm
               ahead, nothing sent to the hub): policy ppo_all_seed0_nospeed steers full right (away from the box) at
               43 %; the recover guard holds it in `wait` because of the wall.
             - Lidar range noise at 0.20 m: 0.5 mm std per degree over 30 revolutions; zero ranges 0.02-0.43 %, nearly
               all at raw 120-142 (the car part). No 2-minute log at 1 m taken.
Next:        FTG and the policy through `car_loop.py` with the car on blocks (wheels free), then a supervised floor run.
To: elyas    FYI: `coord/INTERFACES.md` still says FORWARD_DEG "is still to be measured (T4)". The measured value is
             0 with the clockwise convention unchanged. I'd like to write that in (only the number, nothing else in the
             contract changes). OK? Questions 1-2 from my 16:30 entry (steer_rate, power range) are still open.
Needs reply: yes
Blocking:    none

## 2026-12-06 19:30 — The car drives: first floor runs, real speed curve
Done:        - **Floor runs** (branch `jason/T5-pi-loop`, commit e2347c2, logs in `data/real_runs/`): 3 runs of
               `car_loop.py` with ppo_all_seed0_nospeed + recover guard, forward 0, 8-20 s each, ~5 m in all,
               down gaps/corridors ~0.8 m wide. The guard slowed, stopped, backed up and drove round at the ends.
               One contact: run 2 pushed 2 s against something below the lidar plane. `car_loop.py` now has a
               stall check (`pi/stall.py`: power on, wheels still 0.6 s -> phantom obstacle at that bumper,
               guard backs up); unit-tested, not yet triggered on the car.
             - **Speed on thick carpet** (`python3 pi/floor_speed.py --powers 30,45,60,80 --dist 0.7`, one run each):
               30/45/60/80 % -> 0.170/0.261/0.343/0.428 m/s ground speed from the lidar; wheel speed agrees within
               2 % (no slip, gear ratio 1.58 and wheel 0.081 m hold). Fit 30-60 %: v = 0.00577 u - 0.002.
               params.py gives 0.212/0.365/0.518/0.722, so the real car is 60-80 % as fast, outside the
               motor_gain randomization (0.8-1.2). Hard floor, while steering: 45 % -> ~0.23 m/s.
             - Hub IMU: heading increases clockwise, yaw rate positive turning left (from the drive logs).
Next:        More runs (T21 policy, the stall check), a hard-floor speed run, then the course.
To: elyas    Speed model (contract, needs your OK): either (a) leave params.py and let the Pi scale the power so
             the real speed matches the sim's (30 % -> 0.21 m/s needs ~37 %; 60 % -> 0.52 m/s is out of reach,
             80 % gives 0.43), or (b) set speed_slope/offset to the measured 0.00577 / -0.002 and widen
             motor_gain for a retrain. The policies drive fine at the slower speed, so neither is urgent. I lean to
             (b) for any retrain and nothing on the Pi until then. Your call.
Needs reply: yes
Blocking:    none

## 2026-12-06 20:05 — Long run with turn-around; T22 training on a calibrated sim (72 slices); T23 start-up service
Done:        - **Turn-around at dead ends** (`pi/turnaround.py`, commit 2a02431 on `jason/T5-pi-loop`): multi-point turn
               when the guard is stuck or the car makes no progress for 10 s. 2D sim (`pi/test_turnaround_2d.py`):
               dead ends 0.6-1.0 m wide, 20/20 out, no contact. Long run on the car: 518 s, 48 m of wheel travel,
               14 clean turns (150-223 deg); then the car got wedged and the first version swung the steering on the
               spot. Fixed (holds still, ends the run after 2 failed turns); boxed-in sim test passes.
             - **T22** (branch `jason/T22-fine-lidar`, f8e4ca0), with Jason's OK, an experiment: `legocar/calib.py`
               REAL_20261206 = NOMINAL with the car's measurements (speed 0.00577 u - 0.002 on carpet, steer_rate 5.6,
               latency 0.10 s = scan age + Pi + BLE, speed noise 0.015); new course preset `tight` (0.55-0.75 m, bends
               0.6-0.95 m, small boxes leaving >= 0.32 m); `train_policy.py --n-beams 72 --nominal real`. Training
               now: `--dr all --course train+narrow+tight --collision-margin 0.03 --steps 3000000 --val-episodes 50
               --vec subproc` with 72 slices (seeds 0, 1) and the same with 36 slices (seed 0) as the control.
               The T8 policy in that sim: tight 53 % (40 eps), narrow 65 %, train 65 % (20 eps each).
             - **T23** (`jason/T5-pi-loop`, 96db70f): `pi/push_to_pi.py` copies code + a policy to the Pi and installs
               a start-up service; the car drives only after the hub button is pressed, and stops on a second press.
               Not installed yet: the Pi went offline (battery) before the install.
To: elyas    1) Contract proposal (needs your OK): a policy option with 72 lidar sectors of 5 deg (obs 72 + speed + 6
                = 79). `legocar/deploy.py` reads `n_beams` from the policy json (default 36, so every existing policy
                works unchanged); same edit on T22 and T5. If you'd rather keep 36, the T22 control run is 36 slices
                on the same calibrated sim, so we get a usable model either way. INTERFACES.md unchanged until you say.
             2) Small additions in your paths on my branch: `legocar/courses.py` (preset `tight`),
                `scripts/train_policy.py` (`--n-beams`, `--raw-beams`, `--nominal`), `scripts/export_policy.py`
                (writes `n_beams`). params.py untouched: the calibrated values live in `legocar/calib.py`.
Needs reply: yes
Blocking:    none

## 2026-12-06 23:10 — T22 results (no gain over T21), T23 installed and used, guard and recovery tuned on the car
Done:        - **T22 round 1, trained from scratch** (`jason/T22-fine-lidar`, training commit f8e4ca0; results fe17187,
               `results/t22/README.md`): PPO 3M steps, `--dr all --collision-margin 0.03 --nominal real --course
               train+narrow+tight --val-episodes 50`, speed in the obs; 72 slices seeds 0 and 1, 36 slices seed 0.
               Held-out test, replay only (`scripts/eval_carts_2d.py --nominal real`, calibrated car, 100 episodes per
               cell, TEST_SEED0, no carts, margin 0), success tight/narrow/train/real_a/real_b:
               T8 49/72/75/100/91, **T21 56/82/82/100/100**, b72 s0 42/81/63/100/100, b72 s1 55/86/64/100/100,
               b36 s0 46/89/65/100/100. 72 slices no better than 36; none beats T21.
             - **T22 round 2, trained, continued from T21's best** (seeds 0-2, 3M steps, `--no-speed --movers 0 2
               --walkers 0 2 --collision-margin 0.03 --nominal real --course train+narrow+hallway+tight --init`):
               validation fell from 28 % (step 0 = T21) to 8-16 %; final checkpoints held-out 50/71/71/100/100,
               38/74/70/16/100, 38/85/79/100/24. Worse than T21; not found out why (fresh reward normalization? carts
               and walkers in 0.55-0.75 m corridors?). Commits 920874b, a9d8047. **T21 stays on the car.**
             - **T23 done**: start-up service installed on the Pi with the T21 model (`python pi/push_to_pi.py --install
               --host <Pi> <policy.onnx>`); Jason drove it with the hub button several times this evening. Known:
               restarting the service while it is connected to the hub crashed bluetoothd (BlueZ 5.72, SEGV) 3 times;
               systemd brings it back, but once the hub then needed a button press to be found again.
             - **Car guard tuned for the real car** (`jason/T5-pi-loop`: 6aca951, 25676e1, 7819da9; `legocar/guard.py`
               REAL_CAR, used by `pi/car_loop.py`; GuardConfig defaults unchanged, so Isaac/T18 results are unaffected):
               the defaults were set for the old sim speed (0.52 m/s at 60 %; the car does 0.34), and in the first
               service drive the guard was in charge 86 % of the time ("way too careful"). Now slow 0.22 / stop 0.10 /
               way through 0.25 m; turn-around trigger 15 s / 0.30 m / 70 % with its own 0.40 m exit check. Then the
               car got stuck between a spray can (8 cm ahead) and a canister (5 cm off its side) with 1.1 m free behind
               (scans + Jason's photo, `data/real_runs/20261206_214558_*`): back-ups only tried full lock. Now they try
               half lock / straight / the other way, after a back-up the policy needs 0.45 m on its way (else the
               guard drives the freest arc first), the second back-up swings to the open side, and a wedged
               turn-around backs out straight. 2D sim of that spot (20 runs): out 19 -> 20, median 26 -> 14 s.
               120 sim courses (calibrated car, lidar noise): no contact before or after. Dead ends: 31/32 out.
             - Measured on the car: full-lock curvature 1.79-1.87 1/m (radius 0.54-0.56 m) from IMU yaw rate / wheel
               speed in 4 drives' turn-arounds; `params.py` says 1.68 (0.595 m).
             - Seen in sim and on the car: the policy sometimes drives straight at a small object or at the wall
               beside a gap with room to the side; the guard can only recover. 38 cm gap in a wall (2D sim, 27
               starts): T21 + guard through 22-23/27, no contact.
To: elyas    1) The 72-slice contract proposal (20:05) is withdrawn: no gain, we keep 36. Nothing to change in
                INTERFACES.md.
             2) In your paths, on my branches only: `scripts/eval_carts_2d.py --nominal` (T22); the `tight` and
                course presets as said at 20:05.
             3) FYI for params.py (contract): max_curvature measured 1.8 on carpet vs 1.68. Not changed; your call
                if a retrain should use it. The 19:30 speed question is still open.
Needs reply: yes (3, and the 19:30 speed question)
Blocking:    none
Next:        Watch the new recovery on the car. If the policy keeps missing gaps: train with gap-in-wall courses.

## 2026-12-07 00:02 — T25 trained (room-like courses); new model for the car; recovery changes reverted
Done:        - **Recovery changes reverted** (`jason/T5-pi-loop` a961d92): Jason drove 7819da9 (back-ups at half lock /
               straight / other way, 0.45 m after a back-up, unwedge) and found it worse than before. Back to the
               21:30 behaviour; the options stay as the opt-in preset `REAL_CAR_RECOVERY`, unwedge off by default.
               Not on the Pi yet (it was offline); the next `push_to_pi.py` copies it.
             - **T25, trained** (`jason/T25-room-courses`, training commit dff8669, seed 0, PR #11 stacked on #10):
               course presets `clutter` and `gates` (old presets unchanged), `--lr`. Course mix
               train+narrow+tight+clutter+gates, `--dr all --no-speed --collision-margin 0.03 --nominal real
               --vec subproc --val-episodes 50`. Runs: continue T21 best at lr 1e-4 (3M, 1897 s), at lr 3e-5 (3M,
               1902 s), from scratch (5M, 2628 s). Validation on the mix: 56 % at the start, then 38-60 % / 44-54 %
               / up to 50 %: no clear gain.
             - **Held-out, replay only** (`scripts/eval_carts_2d.py --nominal real`, 100 episodes per course, test
               seeds from 100000, no guard), success tight/narrow/train/real_a/real_b/clutter/gates, mean:
               T21 56/82/82/100/100/50/52 (75), lr 1e-4 best 52/82/78/98/100/60/56 (75), lr 1e-4 final
               53/76/78/100/100/66/50 (75), lr 3e-5 final 48/81/88/100/100/54/52 (75), scratch
               54/86/69/86/100/43/41 (68). The continued models equal T21; none clearly better.
             - **With the car's guard (a961d92), replay only**, two scenes from the room (scratchpad scripts): a
               0.38 m gap in a wall, 27 starts; and the 21:45 spot (can ahead, canister at the side), 20 seeds.
               T21: gap 22/27, 3.1 stops and 1.0 back-ups per run; spot out 19/20, median 26 s, 1.05
               turn-arounds. lr 3e-5 final: gap 27/27, 0.6 stops, 0.1 back-ups; spot out 19/20, median 9 s, 0.15
               turn-arounds. No contact in either scene.
             - Chosen for the car: lr 3e-5 final, `policies/ppo_t25_room.onnx` on `jason/T5-pi-loop` (0dbc48e).
               Weak point: tight 48 % vs 56 %. Not driven on the car yet; Jason loads it with `pi/push_to_pi.py`
               (steps in `pi/README.md`, "Load a new model"). T21 stays on the Pi for going back.
To: elyas    FYI: `legocar/courses.py` (your path) gets two opt-in presets and `scripts/train_policy.py` gets `--lr`,
             on my branch only (PR #11). Same draws for the old presets, so your courses don't change.
Needs reply: no (the 23:10 questions are still open)
Blocking:    none
Next:        Jason drives ppo_t25_room; compare with T21 from the drive logs (stops, back-ups, time in guard).

## 2026-12-07 10:50 — All open PRs merged into main (Jason's request); all models in policies/
Done:        - At Jason's request, every open PR is merged into main: #3 (Elyas, `elyas/T8-results`; approved first),
               #4 T16, #5 T17, #6 T18, #7 T19, #8 T20, #10 T21, #11 T22+T25, #9 T5 (car). Done as one series of
               merges on `jason/merge-all`, then pushed to main (fast-forward, nothing forced).
             - Conflicts: `.gitignore` (both sides' lines kept); coord logs (entries from both sides, in date order;
               four older branch-only entries of mine are now in this log); BOARD (main's version);
               `legocar/env.py` and `train/common.py` (Elyas's faults vs my movers and course mix: both kept,
               faults state first, then movers; `run_episodes(..., faults=None, env_kwargs=None)`).
             - Checked, replay only (no training): fixed random-action rollouts (4 seeds x 120 steps) hash the same
               on the merged main as on each side: defaults, dr all/narrow, Elyas's `robust` and `faults_all`,
               T19 movers, T21 mix with walkers, T25 mix on the calibrated car. `pi/selftest.py` and
               `pi/test_turnaround_2d.py policies/ppo_t25_room.onnx` run. Car code (`pi/`, `legocar/guard.py`,
               `legocar/deploy.py`) is the same as on `jason/T5-pi-loop`.
             - `policies/`: all 22 models in one folder with `policies/README.md` (what each is, where its results
               are); adds the three unused T25 candidates. `pi/selftest.py` now handles with-speed and 72-slice
               models.
To: elyas    Your PR #3 was merged from Jason's account at his request (AGENTS.md says the author merges; sorry for
             skipping that). Your files changed by the merge: `legocar/env.py`, `train/common.py` (both features
             kept, your fault runs reproduce bit for bit), `legocar/courses.py` (opt-in presets tight, hallway,
             clutter, gates), `train/sb3_utils.py` and `scripts/train_policy.py` (opt-in flags), new
             `scripts/eval_carts_2d.py`. BOARD: T9/T10 set to done.
Needs reply: no (the 23:10 questions are still open)
Blocking:    none
Next:        Jason drives ppo_t25_room. From now on, work branches start from main.

## 2026-12-07 16:22 — T26 trained (guard-aware, 3 rounds); ppo_t25_room stays on the car; PR open
Done:        - **T26, trained** (`jason/T26-guard-aware`, PR #12, commits 2a36690 / 92080c9 / 3706353 for training):
               - `legocar/env.py` `guard_penalty` (opt-in, off by default): each step, the reward loses
                 `gp x (1 - d/0.22)` when the free path d along the commanded arc, as the car's guard (REAL_CAR)
                 sees it, is under 0.22 m.
               - `scripts/train_policy.py` gets `--guard-penalty`, `--norm-warmup`, `--save-every` and `--tag`,
                 and saves `vecnormalize.pkl`. With the warm-up, continued runs no longer drop at the start:
                 reward normalization used to start at a return scale of 1 instead of about 10.
               - 11 runs of 3M steps each, all continued from `ppo_t25_room`, all `--dr all --no-speed
                 --collision-margin 0.03 --nominal real`:
                 - round 1, seed 0, mix train+narrow+tight+clutter+gates: control; gp 0.5; gp 1.5; gp 1.5 at
                   lr 1e-4;
                 - round 2, lr 3e-5: gp 1.5 seeds 1 and 2; gp 3 seeds 0 and 1;
                 - round 3, lr 3e-5, mix with gates and clutter counted twice: gp 1.5 seeds 3 and 4; control
                   seed 3.
             - **Scored, replay only:**
               - held-out courses: `scripts/eval_carts_2d.py --nominal real`, 7 course types x 100 episodes,
                 test seeds from 100000;
               - room scenes with the car's guard and turn-around: new `pi/test_room_2d.py` (0.38 m gap, 27
                 starts; the 21:45 photo spot, 20 seeds), on 88 models (checkpoints, best and final).
             - **Results** (`results/t26/README.md`, CSVs alongside):
               - Held-out: every T26 model is within about ±2 points of T25's 74.7 %. With the penalty, tight
                 corridors reach about 57 % vs T25's 48 %.
               - Room scenes: no T26 model beats `ppo_t25_room` (gap 27/27 with 0.6 stops; photo spot 19/20 in
                 9 s). Every run, control included, gets worse in these scenes the longer it trains on the mix.
                 Models that are best on validation are among the worst here.
               - Weighting the room-like courses more (round 3) didn't help.
             - **Recommendation:** keep `ppo_t25_room` on the car. Spare: `policies/ppo_t26_guard.onnx` (round 1
               gp 1.5 lr 3e-5 final): gap 26/27 with 0.8 stops, photo spot 20/20 but in 21 s, tight 57 %. Not
               on the Pi.
             - Live map while driving (T27): built on `jason/T27-live-map-parked` (9dc75b4), then parked at
               Jason's request. Not on main, not on the Pi.
To: elyas    FYI: `legocar/env.py` and `scripts/train_policy.py` (your paths) get opt-in options only, on the
             T26 branch (PR open). Fixed rollouts with the defaults hash the same as on main.
Needs reply: no (the 23:10 questions are still open)
Blocking:    none
Next:        Jason drives ppo_t25_room. If it struggles in tight spots, try ppo_t26_guard. A sim score that
             tracks the room scenes would help, since validation on the mix doesn't.
