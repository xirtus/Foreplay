# Native MHR macro → CharacterDocument → CLI evaluation (round 22)

**Executed:** 2026-12-21 CST · **Owner:** `anatomy-research`
**Follows:** [mhr-static-evaluator.md](mhr-static-evaluator.md) ·
[humanoit-macro-persistence.md](humanoit-macro-persistence.md) ·
[ansur-ii-learned-prior-refit.md](ansur-ii-learned-prior-refit.md) (validation track)

**Status:** `CharacterDocument::evaluate_humanoit_macro` is now exercised through
the `super-persona` CLI on a real persisted document macro state, with the
official local `rig.npz`/`lod1.npz`; geometry agrees with the committed Python
parity fixture to **6.195e-7 m** on 64 sampled vertices. The CLI prints vertex
counts/digests and can write LOD1/UV-split OBJ preview files. The UV-split
(18,439→19,455 GLB-order) map is now derived in native Rust. Actual Studio
wgpu preview wiring is **not** done (reported below).

**Artifacts**

- CLI/report code: [`crates/super-persona/src/mhr_static_report.rs`](../../../crates/super-persona/src/mhr_static_report.rs)
- CLI command: [`crates/super-persona/src/bin/super-persona.rs`](../../../crates/super-persona/src/bin/super-persona.rs)
- Evaluator additions: [`crates/foreplay-persona/src/mhr_static.rs`](../../../crates/foreplay-persona/src/mhr_static.rs)
- Test: [`crates/super-persona/tests/mhr_static_document_cli.rs`](../../../crates/super-persona/tests/mhr_static_document_cli.rs)
- Aggregate receipt: [mhr-static-document-cli-probe.json](mhr-static-document-cli-probe.json)

No asset bytes committed; the official NPZ files remain local (`/tmp`).

---

## 1. CLI

```text
super-persona evaluate-humanoit-macro <document.persona.json> \
  [--rig <rig.npz>] [--lod1 <lod1.npz>] \
  [--obj <out.obj>] [--uv-split-obj <out.obj>] \
  [--expect-vertex-sha256 <hex>] [--expect-quantized-sha256 <hex>]
```

- Loads the validated `CharacterDocument`, loads `MhrStaticModel` from the
  official NPZ files (`--rig`/`--lod1`, falling back to
  `FOREPLAY_MHR_RIG_NPZ`/`FOREPLAY_MHR_LOD1_NPZ`), then calls
  **`CharacterDocument::evaluate_humanoit_macro(&model)`**.
- Fails if the document has no `humanoit_macro` state.
- Prints a JSON report: document revision, macro override count, vertex count,
  joint count, triangle count, raw f32 vertex digest, 10 µm quantised vertex
  digest, bbox, UV-split vertex/source-map stats, and UV-split vertex digest.
- `--obj` writes the 18,439-vertex LOD1-order mesh (36,874 `f` triangles);
  `--uv-split-obj` writes the 19,455-vertex GLB/TEXCOORD-order mesh.
- `--expect-vertex-sha256`/`--expect-quantized-sha256` fail with an error when
  the computed digest does not match the supplied one.
- Evaluation is non-mutating: the document revision is unchanged.

## 2. Real document state and geometry parity

The integration test builds a real `CharacterDocument` (revision 1) carrying
the **`random_0`** Humanoit macro state from the committed
`humanoit-macro-parity-fixtures.json` (29 non-default overrides), then spawns
the CLI against it with the local MHR NPZ assets.

| quantity | value |
| --- | ---: |
| document revision | 1 |
| macro override count | 29 |
| vertex count | **18,439** |
| joint count | 127 |
| triangle count | 36,874 |
| bbox min (m) | −0.6143563, −0.040502362, −0.18046589 |
| bbox max (m) | 0.6143566, 1.713701, 0.2438166 |
| Rust f32 vertex SHA-256 | `bb3451c0…073ab3ff` |
| Rust 10 µm-quantised SHA-256 | `d76979ff…4915e56a7` |

**Python parity:** appended to the existing 69-case parity fixture
(`mhr-static-parity-fixture.json` case `random_0`, derived from official pip
`mhr 1.2.2` + torch 2.16.0), the max absolute error over 64 sampled vertices is
**6.195e-7 m** — well inside the 0.5 mm gate. That is the equality check for
geometry.

The raw bit-level digest is **not** byte-identical to Python
(`8c78de8e…`): Rust f32 arithmetic differs from the numpy float64 path by
≤6.2e-7 m. The 10 µm-quantised digest also differs from Python's 10 µm value
(`9831fbec…`) due to coordinates at rounding boundaries. Those hashes are
implementation fingerprints, not an equality proof; use the sampled-vertex
parity / tolerance.

## 3. UV-split mapping for the Studio-order preview

The MHR static evaluation is in official LOD1 order (18,439). The Studio
preview base/`TEXCOORD_0` is the 19,455-vertex GLB order. In `MhrStaticModel`
we now load the official `faces` (36,874×3, 18,439 space) and `texcoord_faces`
(36,874×3, 19,455 space) arrays and derive the exact map from paired triangle
corners: **19,455 GLB vertices → 18,439 LOD1 source vertices**, with 1,016
extra seam copies, 1,003 source vertices duplicated, max 4 copies. These counts
match the round-13 vertex-map probe. The source-map SHA-256 is
`6ee37b41…12461e2` (also checked against Python).

New `MhrStaticModel` methods:
`uv_split_source_indices()`, `expand_vertices_to_uv_split()`,
`uv_split_triangle_indices()`, `triangle_indices()`.
`--uv-split-obj` uses this map to write 19,455 vertices / 36,874 triangles.

**Studio preview status — now wired in
[mhr-static-macro-preview.md](mhr-static-macro-preview.md) (round 24):** the
existing `SuperPersonaPreview`/`render_preview_rgba` path consumed only a
`BodyControlState` on a 19,455-vertex `BodyControlBaseMesh` at the time of
round 22. Round 24 wires the persisted `humanoit_macro` state through
`MhrStaticModel` into the same `PreviewLook::{Clay, Skin}` renderer. Note: the
round-22 UV-split (official TEXCOORD) order is **not** the local starter GLB
vertex order; round 24 derives and validates a separate GLB-order map from
rest positions. See the round-24 report for actual 768×768 PNG captures.

## 4. Tests run

```sh
FOREPLAY_MHR_RIG_NPZ=/tmp/mhr-common/rig.npz \
FOREPLAY_MHR_LOD1_NPZ=/tmp/mhr-lod1/lod1.npz \
cargo test -p super-persona --test mhr_static_document_cli -- --nocapture
# 1 passed

FOREPLAY_MHR_RIG_NPZ=... FOREPLAY_MHR_LOD1_NPZ=... \
cargo test -q -p foreplay-persona --test mhr_static_parity
# 2 passed

FOREPLAY_MHR_RIG_NPZ=... FOREPLAY_MHR_LOD1_NPZ=... \
cargo test -q -p super-persona --test character_document_humanoit_macro
# 3 passed
```

The new test asserts: document revision/override count, vertex/joint/triangle
counts, both digests, UV-split counts/source-map digest, OBJ vertex/triangle
line counts, and max sampled error vs the Python fixture ≤1e-5 m (actual
6.195e-7 m).

## 5. Files changed this round

| file | role |
| --- | --- |
| `crates/foreplay-persona/src/mhr_static.rs` | load faces + texcoord_faces, UV-split map, expansion/triangle accessors, new constants |
| `crates/foreplay-persona/src/lib.rs` | re-export new constants |
| `crates/super-persona/src/mhr_static_report.rs` | document macro report: counts, digests, bbox, UV-split info, OBJ writers |
| `crates/super-persona/src/lib.rs` | register `mhr_static_report` |
| `crates/super-persona/src/bin/super-persona.rs` | `evaluate-humanoit-macro` subcommand + usage |
| `crates/super-persona/tests/mhr_static_document_cli.rs` | CLI integration + Python parity + OBJ checks |
| `docs/persona/research/mhr-static-document-cli-probe.json` | aggregate receipt |
| `docs/persona/research/mhr-static-document-cli.md` | this report |
| `docs/persona/research/mhr-static-evaluator.md` | round-22 follow-up link |
