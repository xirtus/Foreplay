# fp_engine_forensic_audit_and_fernbank_v2_plan_20261216

- **Timestamp:** `2026-12-16T19:49:00Z`
- **Teacher:** `google/gemini-4-neon` (`cot_access=summary`, `effort=high`)
- **Domain:** `game-engine-architecture-audit`
- **Verifier:** `PASS` via `Direct file/line forensic audit across crates/, scripts/, docs/ports/, and port_mounts/` (repaired=False)

## Task
Forensic audit of fp-engine fluids/FluidFlux/Niagara/Nanite/Hyper/Voyager/Skate3/X-Tricky/Fernbank gaps and creation of a rigorous 1:1 porting & Fernbank 2.0 recovery plan.

## Context
fp-engine workspace audit covering crates/foreplay-render (79,328 LOC), crates/foreplay-player (200,603 LOC), gameplay crates (143,850 LOC), scripts/, port_mounts/, and docs/ports/.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Diagnosed why FluidFlux & waterfalls look flat/1980s by inspecting bin/fluid_flux.rs, fernbank_world_props.rs, fluid_particles_gpu.rs, hyper_land.wgsl, and ue_deep_uasset_scrape.py rather than trusting prior 'COMPLETE' docs. Found 6 concrete root causes: (1) materials.json path/schema mismatch causes 43 extracted PNGs to silently fail loading, falling back to sine-wave flat vertex colors; (2) ue_deep_uasset_scrape.py:866-888 rejects strings >200 chars / <65% alnum, dropping 100% of MaterialExpressionCustom::Code HLSL; (3) zero shadow maps/AO/GI in fluid_flux.rs; (4) vs_water explicitly hides SWE water on the waterfall cliff (L4005) and pastes a cosine-striped procedural ribbon; (5) sky-only reflections + depth-less refraction + binary cyan underwater tint; (6) pure-ALU sine-wave circle particles with zero flipbooks, zero depth-buffer soft fade, zero shadows, and zero SWE/terrain collision.
**Action:**
```
Audited crates/foreplay-render, crates/foreplay-player, gameplay crates, scripts/, and port_mounts/.
```
**Observation:**
```
>50% (~39k+ LOC) of foreplay-render and ~80-85% of gameplay crates are unwired dead/test-only paperware. Zero Nanite/VisBuffer pixels render on screen; visbuf_pipeline.rs is a fake bounding-box CPU proxy; water.rs/lumen_vsm_hair_volumes.rs/megalights_substrate.rs only compile WGSL inside #[cfg(test)]. Five fragmented renderers exist across foreplay-player and foreplay-render.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Audited Fernbank zones, X-Tricky invisible mountain, Skate3, Voyager, and Hyper parity scorecards. Discovered 3 of 7 zones are invisible (XTrickyPeak spawns at y=95m over -60m ocean with zero slope geometry; SkatePlaza floats 1.06m above terrain with no slab; AegeanHarbor is permanently culled by Frame-1 static GPU commit). X-Tricky HUD lies about Q/E/F bindings, camera yaw never follows turns, and Hyper Expedition keeps stepping underneath. Real 72,965 LOC /Users/xmacbookm5/Projects/j3games/xtricky repo was ignored. Hyper parity.json has 0/93 equivalent with 0 oracle runs.
**Action:**
```
Cross-checked fernbank_zones.rs, fernbank_sports.rs, hyper_view.rs, hyper_draw.rs, terrain.fpl elevations, parity.json, and fernbank_independence_report.json.
```
**Observation:**
```
Confirmed 3-tier code duplication across Voyager, Skate3, X-Tricky, vehicles, and wingsuit; confirmed fernbank_independence_report.json falsely reports 100% replacement while mounting Hyper's entire world/terrain/static meshes.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Synthesized forensic evidence into an execution-ready recovery architecture: lock 5 operating rules (Zero Guessing, Mandatory Visual Reference Gate, One Unified Renderer, 1:1 Standalone Ports Before Integration, Honest 5-Stage Gap Ledger L0-L4), build real PBR/Shadows/Reflections + real Nanite (.fpnan DAG + hybrid VisBuffer) + real Niagara (flipbooks/ribbons/meshes/soft-depth/FLIP), complete FluidFlux 1:1 + Moonshot Water R&D first, finish Hyper/Voyager/Skate3/X-Tricky/CitySample/AI standalone 1:1 ports, then assemble a purpose-built 4kmx4km Fernbank 2.0 open world.
**Action:**
```
Wrote artifact fernbank_v2_audit_and_plan.md with file-and-line citations and phased Wave R0-R8 roadmap.
```
**Observation:**
```
Artifact created and updated with all verified forensic findings.
```

## Verifier Notes
Planning & audit task (no runtime code modified). All file paths, line numbers, unwired module rates, terrain elevation mismatches, and extractor bugs directly observed.
