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
