# Swimming in the mounted Core showcase

Use `--hyper showcase --arrival 8907` with the current private mount. At the pool, walk forward to the first deck and sidestep right past the two entry piles. Jump forward over the lip, then release Space. While swimming, hold X or Space to dive and Z to rise. Swim with W or S and hold left Shift to accelerate. The sloping exit leads to the far deck. The shallow approach, piles and ramp are solid.

## Evidence and behavior

* The supplied `LI_Swimming` has a Water-tagged physics volume and a matching visible `BP_HyperWater_C` actor with no static mesh. The optional `BP_TranslucentWater_C` alternate is hidden. The physics volume and water actor agree at all four upper corners. The derived footprint is 11 by 12.5 metres, five metres deep. Both the standalone map and the rotated, translated showcase instance are checked in world space. Outside the footprint the original coastal waterline applies, when present.
* The two branches of `AC_CH_Swimming::In And Underwater Binds` set and clear `ConsumeOxygen` on the underwater event after a component check. The mounted game now passes the expedition controller's submerged-head signal to survival. Surface swimming alone leaves oxygen full. The meter starts at 100, drains 4 per second underwater and regenerates 30 per second in air. Low oxygen affects Energy at 10. Empty oxygen triggers a 4-point health pulse each second until recovery. At starting regeneration this costs 3.8 health per second. The existing controller's 0–30 breath indicator follows the mounted gauge while swimming.
* The [motion adapter](motion-mount.md) and the expedition collision and buoyancy solver drive motion. Sprint uses the existing expedition stamina reserve. The general attribute pad's Stamina meter is separate. Water matching only supports upright, paired box volumes in this project. The checks cover supplied graph connections and observed local behavior. They do not establish identical physical simulation, AI, camera, particles or network play.
* Existing negative findings for [rideable actors and fishing](scope.md) still apply. This route uses local walking and swimming.

## Verification

Run from the repository root with the private project archive. The Python check reads class properties, paired graph pins, the local map and survival data. It writes no files.

```sh
python3 -B scripts/ue_hyper_swimming.py
FOREPLAY_HYPER_ARCHIVE="$PWD/port_mounts/port-archives/hyper-gamedev-suite" \
  cargo test --offline --locked --release -j2 -p foreplay-player --lib -- hyper::session::swimming:: --include-ignored --nocapture
```

The public `hyper::session::swimming_tour` sends ordinary controls for 1,676 ticks at 120 Hz. It checks six milestones, collision clearance, movement continuity, air use, sprint stamina and the final grounded exit. The test also exports and replays the command tape, restores an underwater save, continues through the ramp, then exercises sustained oxygen depletion and recovery independently.
