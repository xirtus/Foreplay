# 2026-12-19T17-09-57Z_automatic_oxide_sandbox_wiring

- **Timestamp:** `2026-12-19T17:09:57Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-game-engine-and-sandbox-runtime`
- **Verifier:** `PASS` via `cargo test -p foreplay-player --bin foreplay-player oxide_mst_waterfall_film_changes_terrain_material_without_rendering_state_writes --locked -- --nocapture` (repaired=False)

## Task
Make expected behaviors automatically wire into the integrated Foreplay sandbox, using Oxide or a shared engine mechanism so regular local scenes start with sensible simulation defaults.

## Context
Foreplay Track X. Capability selection should reuse scene ownership and existing consumers, preserve the reference path for fixtures and manual tuning, and keep the host as replicated authority.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Use the shared Foreplay player for dependency policy and keep Oxide responsible for discovering its own scene resources.
**Action:**
```
Read the mounted garage, road climate, watershed, Neptune spray, and gameplay/render settings entry points; inspect docs/design/gaussian-causal-field-report.html.
```
**Observation:**
```
The existing systems took individual settings. Watershed and bank wetting already shared a single water source on the fixed Garage schedule, so automatic wiring can reuse that authority.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Capabilities should come from resolved support and available inputs. Missing resources leave dependent behavior disabled.
**Action:**
```
Add crates/foreplay-player/src/sandbox_wiring.rs; bind Oxide local startup, map inspection, simulation, render and Settings paths; expose --oxide-manual-sandbox.
```
**Observation:**
```
Discovery checks the road stencil, fitted cascade, owned bank receivers, canopy/sun, and actual deep water. Manual controls use the same consumers, and replicated sessions use their host path.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Check staged dependencies and ownership independently of loading a scene.
**Action:**
```
cargo test -p foreplay-player --lib sandbox_wiring --locked
```
**Observation:**
```
1 passed. Covered empty and water-only scenes, cascade optics without bank receivers, bank without watershed, a fully provisioned local scene, and replicated fallback.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Compare actual mounted automatic and manual configurations with the same inputs and confirm that toggling an owner schedule preserves existing film.
**Action:**
```
cargo test -p foreplay-player --bin foreplay-player mounted_oxide_sandbox --locked -- --nocapture
```
**Observation:**
```
1 passed after the final implementation edits. Both routes produced the same 0.008200531 m³ bank film and digest 8eaa9f0eb8d4a148 after 48 fixed ticks. Road climate and watershed were active, and reference mode paused the schedule while preserving film.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Verify that the shared policy stays buildable on the browser and that the normal desktop entry can mount the configured scene.
**Action:**
```
cargo check -p foreplay-player --lib --target wasm32-unknown-unknown --target-dir target/causal-platform-checks --locked -j 3; cargo build -p foreplay-player --bin foreplay-player --locked && timeout 145s target/debug/foreplay-player --oxide --island --frames 1 --mute
```
**Observation:**
```
WebAssembly library check and native build passed. The one-frame native launch mounted the scene and returned Surface occluded on this host. Recovery: cargo test -p foreplay-player --bin foreplay-player oxide_mst_waterfall_film_changes_terrain_material_without_rendering_state_writes --locked -- --nocapture passed on Metal. It rendered with the normal automatic mode enabled, reported 5,209 visibly darkened pixels in the bank control, matched the authoritative digest before and after the automatic render, and reported no GPU validation error.
```

### Turn 6
**Reasoning Summary (CoT-Proxy):** Keep the project review a reproducible description of dependencies, baseline access, and the measured comparison.
**Action:**
```
python3 /tmp/fp-gaussian-spray-verify-review.py && git diff --check && python3 -m unittest discover -s scripts/review -p 'test_review.py'; use Chromium Playwright CLI on the standalone report.
```
**Observation:**
```
29 links, 16 images and 16 CSVs validated. All 4 review tests passed. Chromium loaded all figures and five dependency rows at desktop and 390 px widths with no document overflow.
```

## Verifier Notes
The default-selection implementation passed the mounted exact comparison. This slice does not establish universal physical calibration or automatic setup for adapters that supply no scene capabilities.
