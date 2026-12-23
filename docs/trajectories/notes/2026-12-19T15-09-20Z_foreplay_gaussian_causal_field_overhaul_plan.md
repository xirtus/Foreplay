# 2026-12-19T15-09-20Z_foreplay_gaussian_causal_field_overhaul_plan

- **Timestamp:** `2026-12-19T15:09:20Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `game-engine-architecture`
- **Verifier:** `PASS` via `python3 - (inline final Markdown plan verifier)` (repaired=False)

## Task
Plan an agent-built Gaussian Causal Field overhaul for Foreplay, with deeper MatSynth material appearance, Continuum feedback, Tessera streaming, nonvisual gameplay and moonshot experiments.

## Context
Foreplay Track X roadmap extending existing CausalField. Existing workspace changes preserved. Planning and baseline verification only.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Use one common corner and separate authority from projections. Compare new math with resident paths on the same fixture before enabling it in gameplay.
**Action:**
```
Spawned three read-only audits in parallel: causal_physics, matsynth_tessera, experiments. Read AGENTS.md and inspected the paths each audit identified.
```
**Observation:**
```
The tire solver has adaptive geometric support samples and a center-cell causal query; the integrated ECS and standalone Continuum paths have different state ownership. MatSynth starts at an existing hit, while Tessera schedules GPU residency by visibility. The existing MrsDaisy lab, hydrated player and verification suite provide test entry points.
```

### Turn 2
**Action:**
```
cargo test -p foreplay-core --lib causal_field::tests --locked
cargo test -p foreplay-gameplay --lib causal_split_grip_braking_mirrors_contact_and_yaw --locked
```
**Observation:**
```
Exit 0. All seven causal-field tests and the mirrored split-grip yaw test passed.
```

### Turn 3
**Action:**
```
cargo run -p foreplay-gameplay --example mrsdaisy --locked -- handling-compare
```
**Observation:**
```
Exit 0. Eleven handling comparison rows. Stock dry and wet linked drift initial grip 0.92527 and 0.81349; exit speed 19.72605 and 15.56231 m/s.
```

### Turn 4
**Action:**
```
cargo test -p foreplay-render --lib causal_matsynth --locked
cargo test -p foreplay-render --lib tessera --locked
```
**Observation:**
```
Exit 0. Seven MatSynth tests, including hardware-gated cases, and six Tessera tests passed.
```

### Turn 5
**Action:**
```
cargo test -p foreplay-export --lib spz_and_ext_fp_causal_field_glb_roundtrip_is_bounded_and_lossless --locked
```
**Observation:**
```
Exit 0. One SPZ/causal GLB round-trip test passed. Build emitted an unused import warning in the existing Rays House denoiser.
```

### Turn 6
**Reasoning Summary (CoT-Proxy):** Measure metric relief and gameplay independently, then require agreement where the same field event drives both. Promote only experiments that improve their own baseline.
**Action:**
```
Read 2D Gaussian Splatting and GS-IR sources. Added and reviewed docs/design/gaussian-causal-field-overhaul.md.
```
**Observation:**
```
Document defines the runtime contract, multi-scale MatSynth depth, gameplay-driven page validity, four waves, first three parallel handoffs, six acceptance areas and 14 experiments with controls.
```

### Turn 7
**Action:**
```
python3 - (inline final plan verifier: resolve relative links, count required sections and tables, check line endings, moonshot register, baseline commands and handoff heading)
```
**Observation:**
```
Validated 26 local references, 6 required sections, 4 Markdown tables, 14 moonshot entries, six baseline commands and the first agent handoffs.
```

## Verifier Notes
Structural verification ran after the final plan edit. Six baseline commands passed independently, covering 22 existing tests and 11 handling trials. New behavior, performance and platform gates remain future work.
