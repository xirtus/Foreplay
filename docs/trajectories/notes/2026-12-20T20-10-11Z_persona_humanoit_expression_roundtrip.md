# 2026-12-20T20-10-11Z_persona_humanoit_expression_roundtrip

- **Timestamp:** `2026-12-20T20:10:11Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `rust-character-interoperability`
- **Verifier:** `PASS` via `cargo test --manifest-path /tmp/persona-recipe-upstream.7aWlxl/Cargo.toml --offline --test humanoit_project --test humanoit_handoff -j 3` (repaired=True)

## Task
Preserve an actual editable Humanoit archive while round-tripping Persona control edits through a published character revision.

## Trajectory
### Turn 1
**Action:**
```
Inspect local Humanoit archives and paired GLBs for Andreas, Old Fat Lady, Fat Man and Petite.
```
**Observation:**
```
The three user archives contain separate verified DNA body and face files and their paired GLBs contain four gaze morphs. Petite has no local paired project archive.
```

### Turn 2
**Action:**
```
Implement save-project, neutral source receipt checks, revised expression remapping and a source-preserving ZIP writer. Run pinned Humanoit project validator under Node.js.
```
**Observation:**
```
Initial derivatives passed Rust archive roundtrip. The independent Node.js comparison exposed a one-ULP difference in some unchanged JSON fit coefficients.
```

### Turn 3
**Action:**
```
Use serde_json RawValue for untouched recipe values. Add a numeric-token regression and rerun exact-source tests and actual archive fixtures.
```
**Observation:**
```
Five archive tests and four handoff tests passed. Explicit local fixture tests passed for all three archives.
```

### Turn 4
**Action:**
```
Run persona-humanoit publish, super-persona publish-controls, persona-humanoit save-project, the pinned upstream validator, then persona-humanoit publish and verify on each edited archive.
```
**Observation:**
```
Humanoit accepted Andreas, Old Fat Lady and Fat Man. All three restored exact gaze controls. V8 parsed every remaining recipe value identically and verified both embedded DNA files byte-for-byte.
```

### Turn 5
**Action:**
```
Use /tmp/foreplay-persona-player.pHrsTz/player --scene SCENE --headless --ticks 2 on the three restored scenes.
```
**Observation:**
```
Each actual Player run reported revision 1, 2 controls, 1 source skin and advanced 2 ticks.
```

## Verifier Notes
Exact repository modules and test sources in an isolated Cargo manifest while the workspace target was locked. Separately ran three real archive gates against the pinned upstream Humanoit ZIP validator and native Player. Generalized body, skin, cloth and hair evaluation remains open.
