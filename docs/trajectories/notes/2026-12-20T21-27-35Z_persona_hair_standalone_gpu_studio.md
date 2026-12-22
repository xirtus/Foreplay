# 2026-12-20T21-27-35Z_persona_hair_standalone_gpu_studio

- **Timestamp:** `2026-12-20T21:27:35Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona`
- **Verifier:** `PASS` via `CARGO_TARGET_DIR=/tmp/persona-hair-crate-build cargo run --offline --example studio -- /tmp/persona-hair-release-demo.0ImqkG/standalone-r3-repeat, then cmp both PNGs` (repaired=True)

## Task
Build and verify a genuinely standalone Persona Hair GPU studio example with deterministic PNGs of two original hair styles.

## Context
Sibling deluxesoftware/hair checkout, wgpu 30.0.2, Apple M5 Metal. The example uses a procedural bust, shade-only studio shader, and the shared GPU hair library.

## Trajectory
### Turn 1
**Action:**
```
Inspect the extracted HeroStrandPass renderer and original procedural display sculpture, Long Waves and Close Curls fixtures.
```
**Observation:**
```
The standalone example needed wgpu 30 render setup and shared depth. The fixture Rust geometry contained no downloaded model asset.
```

### Turn 2
**Action:**
```
Add examples/studio.rs, examples/studio/fixture.rs and examples/studio/studio.wgsl, then compile with Cargo against standalone persona-hair.
```
**Observation:**
```
The first compile exposed the wgpu 30 optional vertex layout and the Foreplay-only type path in the scratch generator. Using Option<VertexBufferLayout> and persona_hair::groom::HairStrand resolved both.
```

### Turn 3
**Action:**
```
Render a 4x multisample draft and compare to the same bald sculpture. Inspect the actual PNGs.
```
**Observation:**
```
The low per-fiber coverage combined with alpha-to-coverage left the dense thin hair washed out. Single-sample alpha blending recovered the changing-pixel footprint and visible strand shade. The sculpture and strands still use one shared depth attachment.
```

### Turn 4
**Action:**
```
Use the final fallible upload_segments API and capture the two seeded looks at 1024x1120 with Cargo-built examples/studio.
```
**Observation:**
```
Apple M5 Metal rendered 24,576 strands per look, yielding 737,280 Long Waves segments and 933,888 Close Curls segments. Under the fixed portrait camera, Long Waves changed 345,218 pixels and Close Curls changed 132,596 from their matching no-hair controls.
```

### Turn 5
**Action:**
```
CARGO_TARGET_DIR=/tmp/persona-hair-crate-build cargo run --offline --example studio -- /tmp/persona-hair-release-demo.0ImqkG/standalone-r3-repeat; cmp repeated PNGs with /tmp/persona-hair-release-demo.0ImqkG/standalone-r3.
```
**Observation:**
```
Both repeated renders were byte-identical. Long Waves SHA-256 9447d27dbd239a3c5997654c6cfe51f8384285e24effa92e0b87cbab9fd29279. Close Curls SHA-256 255b4d6688d838ceb1c3a927222c7316f766062748533bde967584fd78c3f630.
```

### Turn 6
**Action:**
```
rustfmt --check --edition 2024 examples/studio.rs examples/studio/fixture.rs
```
**Observation:**
```
Both example Rust sources passed formatting checks. The example changes were left for the release owner to stage and publish.
```

## Verifier Notes
This is a Metal capture and repeated-byte determinism result, not a realtime frame benchmark or a claim about identical results across drivers.
