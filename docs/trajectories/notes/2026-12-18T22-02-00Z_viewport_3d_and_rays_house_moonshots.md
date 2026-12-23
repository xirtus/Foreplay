# 2026-12-18T22-02-00Z_viewport_3d_and_rays_house_moonshots

- **Timestamp:** `2026-12-18T22:02:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-foreplay-render-editor-verifier`
- **Verifier:** `FAIL` via `cargo check --offline --locked -p foreplay-editor -p foreplay-verifier` (repaired=True)

## Task
Upgrade Foreplay 3D Editor viewport (viewport_3d.rs) to persistent resident UnifiedSceneRenderer + Rays House tier/backend selectors + live telemetry status bar, and extend rays_house_gate.rs to verify all 5 Moonshots + .fprd denoiser weights.

## Context
Repo: fp-engine; owned files: crates/foreplay-editor/src/tabs/viewport_3d.rs, crates/foreplay-verifier/src/rays_house_gate.rs

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect viewport_3d.rs, ForeplayEditorApp, UnifiedSceneRenderer, and rays_house_gate.rs to keep state strictly within the two owned files and avoid adding wgpu as a direct dependency of foreplay-editor.
**Action:**
```
read_file(viewport_3d.rs, lib.rs, unified_pipeline.rs, rays_house_gate.rs) + cargo check --offline -p foreplay-harness
```
**Observation:**
```
foreplay-harness compiled cleanly (0.67s). viewport_3d.rs had 3 pre-existing compile errors (PackedGeoKind::SubDetail and E0502 &mut app.render_device borrow conflict); foreplay-verifier had pre-existing errors in megawave_suites.rs (unowned).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Implement RaysHouseTier, Viewport3dResidentState (per-egui::Context Arc<Mutex<...>> holding persistent UnifiedSceneRenderer, reusable draw_items/lights/rgba_scratch, BlockingCapture prime -> AsyncStagingRing steady state, software fallback), toolbar/view_options selectors, bottom status bar, and unit tests in viewport_3d.rs.
**Action:**
```
edit_file(crates/foreplay-editor/src/tabs/viewport_3d.rs) && cargo test --offline --locked -p foreplay-editor viewport_3d
```
**Observation:**
```
foreplay-editor (lib) compiled with 0 errors and 0 viewport_3d errors; only 1 warning on Viewport3dResidentState missing Debug (fixed via #[derive(Debug)]). lib test build failed in unowned tabs (polyamour_model.rs, mandala_graph.rs, spreadsheet.rs, causal_strip.rs).
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Add MoonshotGateRow, MoonshotSupremacyReport, and 6 adversarial + Metal GPU gates in rays_house_gate.rs wired into causal_matsynth, HoloPrismFace64, ClusterProjectionDelta + RelightableCausalSplatPipeline, Unified-BVH8 GaussianSplat48 shadows/reflections, radiative drying into WorldFieldCell32, and .fprd weights RMSE/FLIP gate.
**Action:**
```
edit_file(crates/foreplay-verifier/src/rays_house_gate.rs) && cargo check --offline --locked -p foreplay-render
```
**Observation:**
```
Concurrent foreplay-render edits landed causal_matsynth.rs and backend.rs updates, leaving 1 unowned error in backend.rs:3460 (Aabb3::grow). rustfmt --edition 2024 --check parsed both owned files cleanly.
```

## Verifier Notes
Owned files have 0 syntax errors and foreplay-editor lib compiled cleanly prior to concurrent foreplay-render backend.rs:3460 (Aabb3::grow) edit. Unowned foreplay-verifier/src/megawave_suites.rs and foreplay-editor test modules also have pre-existing errors.
