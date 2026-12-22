# 2026-12-18T16-14-34Z_oxide_shared_avatar_adapter

- **Timestamp:** `2026-12-18T16:14:34Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-gameplay`
- **Verifier:** `PASS` via `CARGO_BUILD_JOBS=3 CARGO_INCREMENTAL=0 cargo test --offline --locked -p foreplay-player --bin foreplay-player oxide_mst_audio_wiring -- --nocapture && target/debug/deps/foreplay_player-72e76e6237636fc1 oxide_mst_view::avatar::tests --nocapture` (repaired=True)

## Task
Use the shared sandbox avatar for Oxide traversal, swimming, and wingsuit and jetpack controls while retaining hosted combat, LAN pose relay, and the replacement traveler.

## Context
Foreplay fp-engine workspace, Foreplay sandbox PR #5 source commit 5a2718d, and the Oxide MST native player.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** A local workspace dependency keeps the source pin offline and preserves its MPL-2.0 runtime boundary. Use authored collision and water queries with the upstream renderer-free fixed-step rig.
**Action:**
```
git archive 5a2718d crates/foreplay-gameplay | tar -xf -
```
**Observation:**
```
Byte comparison matched all 20 upstream files.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** The adapter keeps action and resource ownership in the existing Oxide combat service. Movement projections feed existing presentation, and travel or recovery resets the shared movement state.
**Action:**
```
Add the Oxide Avatar adapter, wire existing movement and fall audio to its outputs, and add authored-support tests for jump, swimming, and explicit wingsuit deployment.
```
**Observation:**
```
The initial player test passed the three adapter tests and mounted locomotion but detected a fixture collision in melee audio.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** The audio fixture calls for a known deer and a wet bed. Remove the incidental local creatures and assert that submerged audio depends on actual synthetic water contact. Preserve externally authored attack facing and lunge when synchronizing the adapter.
**Action:**
```
CARGO_BUILD_JOBS=3 CARGO_INCREMENTAL=0 cargo test --offline --locked -p foreplay-player --bin foreplay-player oxide_mst_audio_wiring -- --nocapture
```
**Observation:**
```
1 test passed. The original audio assertions verified jump, cadence, dodge, melee, ranged fire, crafting, ambient transitions and mute.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Check the imported gameplay independently and verify the final adapter in the compiled native player.
**Action:**
```
CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 cargo test --offline --locked -p foreplay-gameplay --lib && target/debug/deps/foreplay_player-72e76e6237636fc1 oxide_mst_view::avatar::tests --nocapture
```
**Observation:**
```
51 upstream gameplay tests passed. Three native Oxide adapter tests passed after the final movement reconciliation.
```

## Verifier Notes
Targeted compiled-player gates passed. The two-client route is a separate verification.
