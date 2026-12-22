# 2026-12-20T21-30-47Z_persona_hair_source_preview_release

- **Timestamp:** `2026-12-20T21:30:47Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona`
- **Verifier:** `PASS` via `CARGO_TARGET_DIR=/tmp/persona-hair-crate-build cargo test --offline --locked --no-default-features && CARGO_TARGET_DIR=/tmp/persona-hair-crate-build cargo test --offline --locked --lib -- --include-ignored && CARGO_TARGET_DIR=/tmp/persona-hair-crate-build cargo run --offline --locked --example studio -- /tmp/persona-hair-release-demo.0ImqkG/publish-proof && cmp against both committed gallery PNGs` (repaired=True)

## Task
Release the native Persona strand renderer as its own Rust repo with original reusable styles.

## Context
Public xirtus/hair source preview from fp-engine. Runs standalone. Local Tina and Humanoit assets are excluded. Mac runtime measurements are offscreen.

## Trajectory
### Turn 1
**Action:**
```
git clone https://github.com/xirtus/hair.git /Users/xmacbookm5/Projects/deluxeSoftware/hair
```
**Observation:**
```
Public repository created by the user was empty. The default local branch was main.
```

### Turn 2
**Action:**
```
Copy the MPL-2.0 groom core, verified Hero Strand shader and follower shader from fp-engine to the standalone library. Add portable scalp attachment, a size-checked upload API, and CPU-only features.
```
**Observation:**
```
The internal source provenance hashes match all four Foreplay inputs. The raster and follower shader algorithms are preserved. The library has no Foreplay dependency.
```

### Turn 3
**Action:**
```
Add the Rust-native Long Waves and Close Curls generators and the wgpu Studio example, using only the generated bust and grooms.
```
**Observation:**
```
An independent reviewer found no user models, Epic assets or Humanoit assets in the release scope.
```

### Turn 4
**Action:**
```
CARGO_TARGET_DIR=/tmp/persona-hair-crate-build cargo test --offline --locked --no-default-features && CARGO_TARGET_DIR=/tmp/persona-hair-crate-build cargo test --offline --locked --lib -- --include-ignored
```
**Observation:**
```
13 CPU-only tests and all 15 GPU-enabled tests passed, including Metal follower expansion, returned oversize readback errors, and a real native offscreen readback.
```

### Turn 5
**Action:**
```
CARGO_TARGET_DIR=/tmp/persona-hair-crate-build cargo run --offline --locked --example studio -- /tmp/persona-hair-release-demo.0ImqkG/publish-proof
```
**Observation:**
```
Apple M5 Metal rendered 24,576 strands in each style. Long Waves drew 737,280 segments and changed 345,218 pixels against its no-hair control. Close Curls drew 933,888 segments and changed 132,596 pixels.
```

### Turn 6
**Action:**
```
cmp '/tmp/persona-hair-release-demo.0ImqkG/publish-proof/Long Waves.png' gallery/long-waves.png && cmp '/tmp/persona-hair-release-demo.0ImqkG/publish-proof/Close Curls.png' gallery/close-curls.png
```
**Observation:**
```
Both published gallery PNGs matched the fresh capture byte-for-byte.
```

### Turn 7
**Action:**
```
cargo fmt --all --check && cargo package --offline --locked --list --allow-dirty
```
**Observation:**
```
Formatting passed. Package inventory listed source, configuration, license, provenance text, standalone examples and the two generated PNGs.
```

### Turn 8
**Action:**
```
git push --set-upstream origin main && gh release create v0.1.0 --repo xirtus/hair --target 3e89f8465a8c29bd542d0ad8ba38d98037a3d831 --title 'Persona Hair 0.1.0 Preview' --prerelease --notes-file /tmp/persona-release-mb0VAM/persona-hair-v0.1.0.md
```
**Observation:**
```
The public main branch and v0.1.0 tag both point to commit 3e89f8465a8c29bd542d0ad8ba38d98037a3d831. GitHub confirmed v0.1.0 is a prerelease.
```
