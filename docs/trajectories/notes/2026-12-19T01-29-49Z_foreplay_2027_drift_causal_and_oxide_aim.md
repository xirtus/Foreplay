# 2026-12-19T01-29-49Z_foreplay_2027_drift_causal_and_oxide_aim

- **Timestamp:** `2026-12-19T01:29:49Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `vehicle-gameplay-and-oxide-integration`
- **Verifier:** `PASS` via `CARGO_BUILD_JOBS=4 CARGO_INCREMENTAL=0 cargo test --offline --locked -p foreplay-gameplay --lib && CARGO_BUILD_JOBS=4 CARGO_INCREMENTAL=0 cargo test --offline --locked -p foreplay-player --lib oxide_mst::weapons && CARGO_BUILD_JOBS=4 CARGO_INCREMENTAL=0 cargo test --offline --locked -p foreplay-player --bin foreplay-player oxide_mst_lan_two_clients_fight_giant -- --nocapture` (repaired=True)

## Task
Audit Foreplay driving, drifting and CausalFields against issue 6, make a 2027 sandbox plan informed by racing references, and start adding the highest-value shared and Oxide mechanics.

## Context
fp-engine shared working tree on gemini-wip-2026-12-17; foreplay-gameplay vehicle and surface, foreplay-player Oxide weapon, and design docs. Hud, rigs, and other project work already existed.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Use the hub handoffs to identify a shared rig, the projects that already use it, and the live coverage gaps.
**Action:**
```
Fetch all xirtus/Foreplay issue #6 comments via GitHub connector. Inspect the Kotor worktree, foreplay-gameplay vehicle and surface, Fernbank vehicles, Athenaion vehicles, and the Oxide avatar and weapon paths.
```
**Observation:**
```
Issue #6 identifies shared avatar and vehicle entry points and the verified Kotor reverse-and-pass replay. The current workspace also has dedicated Fernbank and Athenaion vehicle solvers. The Oxide island has the shared avatar and a separate arsenal with no car or board path in its accepted LAN route.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Build a short reference list for feel and repeatable verification while retaining one shared Foreplay simulation.
**Action:**
```
Inspect STRADA, LibreCorsa, DrivePhysicsLab, VDrift, OpenRacer, rust-racer, formula-game, TLab and the EA and Forza activity references. Read the Costa GT Rally site title with urllib and HTMLParser.
```
**Observation:**
```
Costa GT Rally returned HTTP 200 and identified itself as Costa GT Rally · Nikodem 3D. STRADA is a distinct project. The strongest immediately reusable patterns are retryable drift routes and ghosts, headless numerical fixtures, and per-wheel telemetry.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Reproduce false heat from forward vehicle speed before changing terrain feedback.
**Action:**
```
CARGO_BUILD_JOBS=4 CARGO_INCREMENTAL=0 cargo test --offline --locked -p foreplay-gameplay --lib tire_feedback_heats_only_when_tread_slips
```
**Observation:**
```
The clean rolling fixture failed with heat_delta_c 0.021537185 and positive melt in a single tick. The prior code combined travel with absolute slip and reported travel as scrub.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Keep the existing road-response query at the contact center velocity and use signed wheel tread slip for shear feedback.
**Action:**
```
Add a palette-explicit slip path in surface.rs and use it from vehicle/mod.rs. Test clean forward and reverse rolling, a locked wheel and lateral scrub.
```
**Observation:**
```
Initial compiler error E0432 showed the helper was imported from the crate root without a re-export. Imported it directly from crate::surface. The fixed clean roll still compacts snow, while the locked and lateral scrub cases heat the surface.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Carry the MW2-style preference into a bounded Oxide weapon change and keep the movement handoff as an acceptance case.
**Action:**
```
Set separate per-weapon ADS release durations and interpolate recoil scale by ads_alpha in oxide_mst/weapons.rs. Add a regression test and link docs/design/foreplay-2027-driving-and-gameplay.md from the starter guide. Check local links and file whitespace.
```
**Observation:**
```
Rifle aim-in remains 200 ms and aim release is 130 ms. Recoil transitions continuously at partial ADS. The plan records the two-hand grips and Voyager run/jump feel as future integration.
```

### Turn 6
**Reasoning Summary (CoT-Proxy):** Verify the contact fix and the weapon behavior in their normal shared and hosted paths.
**Action:**
```
CARGO_BUILD_JOBS=4 CARGO_INCREMENTAL=0 cargo test --offline --locked -p foreplay-gameplay --lib && CARGO_BUILD_JOBS=4 CARGO_INCREMENTAL=0 cargo test --offline --locked -p foreplay-player --lib oxide_mst::weapons && CARGO_BUILD_JOBS=4 CARGO_INCREMENTAL=0 cargo test --offline --locked -p foreplay-player --bin foreplay-player oxide_mst_lan_two_clients_fight_giant -- --nocapture
```
**Observation:**
```
57 shared and nine weapon unit tests passed. The native Metal LAN fixture passed after 51.49 s. Both clients damaged and saw the same giant defeated, only one received loot, and saved loadout and enemy state survived a host restart.
```

## Verifier Notes
57 shared gameplay plus nine weapon tests and one live host/two-client combat test. The planned Oxide drift and skate routes and two-hand grip have no live result yet.
