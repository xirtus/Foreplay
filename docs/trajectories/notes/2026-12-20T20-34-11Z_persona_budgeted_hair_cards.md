# 2026-12-20T20-34-11Z_persona_budgeted_hair_cards

- **Timestamp:** `2026-12-20T20:34:11Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona`
- **Verifier:** `PASS` via `python3 -B "/tmp/persona-hair-comparison.n8emE6/build_production_gate.py" "/tmp/persona-hair-comparison.n8emE6"` (repaired=False)

## Task
Trace the shared hair paths and verify a common deterministic card LOD primitive on exact authored groom data.

## Context
Foreplay Rust shared hair_groom module, local Apple M5, UE 5.9 FHairDescription guides, no changes to DeepSeek's active examples or to Editor/Player callers. The held-out asset is the actual HighPonytail groom.

## Trajectory
### Turn 1
**Action:**
```
Read persona_mc_tina_clay.rs, persona_studio/source_intake.rs, portable_persona/glb.rs, persona_runtime.rs, and Polymour guide root commands.
```
**Observation:**
```
DeepSeek and editor Source Inspector already share the native Hero Strand renderer. Source Inspector makes guides from cards with GPU followers and voxel shadows; the sandbox and portable Player stage triangle primitives. The separate Persona runtime pack path can use cards at Near and Crowd.
```

### Turn 2
**Action:**
```
Run the exact StrandToCardBaker input benchmark at /tmp/persona-hair-comparison.n8emE6/build_card_bench.py on the 715 real MessyWavy guides and their source widths.
```
**Observation:**
```
Full sampling baked 8564 quads from 9279 source points, exceeding the 4096 Near budget. An equal-arc 3575-quad baseline had 16.220 mm p95 centerline error; a largest-deviation global segment allocation reached 4.914 mm at the same budget.
```

### Turn 3
**Action:**
```
Add StrandToCardBaker::bake_cards_with_budget and a unit test in crates/foreplay-persona/src/hair_groom.rs. Run rustfmt --check --edition 2024 crates/foreplay-persona/src/hair_groom.rs.
```
**Observation:**
```
Opt-in API keeps a hard budget, retains each source lock/root/tip, preserves original arc-length atlas V at retained vertices, and keeps legacy index-based V in the original bake. Formatter passed.
```

### Turn 4
**Action:**
```
python3 -B "/tmp/persona-hair-comparison.n8emE6/build_production_gate.py" "/tmp/persona-hair-comparison.n8emE6"
```
**Observation:**
```
12 exact-source hair_groom tests passed. Equal 4096-quad native atlas proof: MessyWavy p95 13.868→3.816 mm, worst 26.876→4.594 mm; held-out HighPonytail p95 17.866→9.070 mm, worst 68.886→11.637 mm. Held-out median worsened from 2.836 to 3.273 mm. Both kept all IDs, roots, tips, and finite atlas UVs. Median adaptive cook 0.658 ms / 1.250 ms over 31 trials.
```

### Turn 5
**Action:**
```
Independently compare saved Petite procedural groom GLB and Polymour's guide edit using Python canonical JSON and BIN SHA-256.
```
**Observation:**
```
887 roots remained. Only node 17/primitive 0/guide 0 offset changed. Other 886 anchors, triangle and barycentric weights, GLB JSON away from the recipe, and complete BIN matched.
```

## Verifier Notes
The verifier compiles the exact production module against Cargo-built serde, thiserror, and bevy_math. This measures CPU mesh baking and guide centerline error. Visual alpha/atlas fidelity, root binding of authored Tina into published scenes, and GPU frame costs are separate gates.
