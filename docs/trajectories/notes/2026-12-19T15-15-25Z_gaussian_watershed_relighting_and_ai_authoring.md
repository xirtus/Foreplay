# 2026-12-19T15-15-25Z_gaussian_watershed_relighting_and_ai_authoring

- **Timestamp:** `2026-12-19T15:15:25Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `game-engine-architecture`
- **Verifier:** `PASS` via `python3 - (inline final plan link, section, table, command and wild-bet validation)` (repaired=False)

## Task
Extend Foreplay’s Gaussian Causal Field roadmap to Neptune, Flora, wetness, weather and relightable prebakes, then extrapolate new AI-assisted authoring workflows and long-term gameplay moonshots.

## Context
Planning extension to docs/design/gaussian-causal-field-overhaul.md. Existing runtime code left as the verification baseline.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Reuse the current solvers and render paths. Connect them on a bounded watershed so changes in water, lighting and vegetation have reproducible coupled evidence.
**Action:**
```
Inspected Neptune v0.3.0 water and vapor source, Oxide water/waterfall integration, Flora splat and dynamic state code, and Foreplay atmosphere, lightmapper, probes and Polyamour baker source.
```
**Observation:**
```
Neptune already renders Gaussian spray thickness and Foreplay's mounted Oxide waterfall uses its nappe/streak path. Flora already has relightable splats, causal reactions and canopy aggregates. Foreplay has directional lightmaps, SH9 probe interpolation, and Hillaire-style atmosphere lookup paths.
```

### Turn 2
**Action:**
```
cargo test -p foreplay-render --lib lightmapper_bake --locked && cargo test -p foreplay-render --lib atmosphere::tests --locked && cargo test -p foreplay-flora --lib --locked
```
**Observation:**
```
Exit 0. Two lightmapper tests, ten atmosphere-filtered tests and sixteen Flora library tests passed.
```

### Turn 3
**Action:**
```
cargo test -p foreplay-player --bin foreplay-player oxide_mst_waterfall_chutes_meet_the_mounted_inlet --locked
```
**Observation:**
```
Exit 0. The mounted-inlet waterfall chute and physical water query test passed. Existing renderer and player compiler warnings were reported.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Use AI at authoring time for candidate generation and trial selection, and use versioned recipes, native solvers and held-out validation for shipped behavior.
**Action:**
```
Reviewed Gemini Image's reference, masking and layer capabilities, the pinned MatSynth source and public project, PhysTwin, PRT, Hillaire atmosphere, and water-caustics references.
```
**Observation:**
```
Gemini Image provides candidate layers, masks and visual maps. Physical calibration still needs independent measurements or approved parameters. Existing materials synthesize formation processes and the harness already has typed interventions and bounded FeelSpec optimization.
```

### Turn 5
**Action:**
```
Extended docs/design/gaussian-causal-field-overhaul.md with watershed handoffs, relightable cooking, a zero-live-ray-tracing gate, the wetness example, AI skills, and seven additional experiments. Ran the inline Python structural and local-link verifier after the final edit.
```
**Observation:**
```
Validated 41 local references, 8 extended sections, 7 tables, ten recorded commands and seven new wild bets.
```

## Verifier Notes
Plan verifier ran after final edit. The 29 targeted runtime tests verify baseline behavior. The proposed coupled fixture, UV workflow and bake preset require implementation receipts.
