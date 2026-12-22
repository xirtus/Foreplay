# 2026-12-20T04-29-13Z_causeway_interchange_native_replay

- **Timestamp:** `2026-12-20T04:29:13Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-foreplay-vehicle`
- **Verifier:** `PASS` via `rustc -Awarnings --test --edition 2024 /tmp/fp_interchange_drive_preflight.rs -L dependency=target/debug/deps --extern causeway=/tmp/libcauseway_interchange_replay.rlib --extern foreplay_physics=target/debug/deps/libforeplay_physics-6d93de5fba57f440.rlib --extern foreplay_ir=target/debug/deps/libforeplay_ir-a8e232f82bb9e64f.rlib --extern bevy_math=target/debug/deps/libbevy_math-8ade66c7a09930c9.rlib -o /tmp/fp-interchange-drive-preflight && /tmp/fp-interchange-drive-preflight --nocapture` (repaired=True)

## Task
Finish the highways and freeways with ramps, merges and interchanges, drive them at speed in a polished map like Rainline or SupraSurfer, and put the captures in the HTML review next to the Oxide dirt road.

## Context
Foreplay player native-drive workstream. The Causeway geometry is pinned to xirtus/causeway 4f59849defa6bb7b5cc3e5d4066dcdb3ddad7b24. Rainline rendering and the review belong to the companion workstreams.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** The raycast vehicle and the renderer can reference the same pavement triangles while Causeway independently checks the height and support of wheel contacts.
**Action:**
```
Add crates/foreplay-player/src/bin/interchange_drive/replay.rs with static Rapier triangle meshes, loaded wheel IDs, a fixed-step vehicle controller and recorded-input reruns.
```
**Observation:**
```
A 6.5 m stacked support test loads all four wheels on the intended deck from matching XZ spawn points.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** The first drive tracks the mainlines and merge ramps. Its low-speed lookahead exceeds the short collector corner radius.
**Action:**
```
Run /tmp/fp-interchange-drive-preflight across both directions and both pavement families.
```
**Observation:**
```
Exit replay departed the designated line at tick 4148 (highway) and 4030 (freeway) close to 4.81 m/s. The displacement reached the 1.75 m guard at the collector turn. The other ten routes already passed.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** A shorter low-speed lookahead preserves the collector turn. Full native steering authority lets the wheel model follow its short radius.
**Action:**
```
Change replay lookahead from 5 + 0.45v to 2 + 0.5v metres and steering clamp from ±0.7 to ±1. Add replay_interchange and capture gates keyed to named support IDs, speed and rotated world geometry.
```
**Observation:**
```
Worst tracking error fell to 1.102 m. Through-lane tracking stayed within 0.041 m across the tested pavement families.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Verify the shared entry point using the published cook, translated and rotated fixtures, and a loaded wheel check on both levels.
**Action:**
```
rustc -Awarnings --test --edition 2024 /tmp/fp_interchange_drive_preflight.rs -L dependency=target/debug/deps --extern causeway=/tmp/libcauseway_interchange_replay.rlib --extern foreplay_physics=target/debug/deps/libforeplay_physics-6d93de5fba57f440.rlib --extern foreplay_ir=target/debug/deps/libforeplay_ir-a8e232f82bb9e64f.rlib --extern bevy_math=target/debug/deps/libbevy_math-8ade66c7a09930c9.rlib -o /tmp/fp-interchange-drive-preflight && /tmp/fp-interchange-drive-preflight --nocapture
```
**Observation:**
```
2 passed, 0 failed. All 14 routes matched their recorded-input rerun. Observed 105.2 and 119.9 km/h peak speeds, 82.6–82.7 km/h exit speeds, 80.5 km/h entry speeds and 91.3–94.1 km/h merge speeds. All four wheels were loaded at the gates, and Causeway/Rapier contact height agreed within 0.004 mm at printed precision. The two overlapping pavement surfaces were 6.693 and 6.802 m apart at common XZ.
```

## Verifier Notes
The standalone wrapper used the same shared replay entry point as the player and the exact published Causeway source with cached Foreplay dependencies. The road-to-deck figure measures pavement separation.
