# MatSynth trim — per-region mip-tail contract v1

**Date:** 2026-12-21  
**Mode:** ENGINE R&D — R4 remediation of the [review remediation plan](../matsynth-trim-review-remediation-plan.md)  
**State:** additive typed contract, all-12-region generated artifacts, validated manifest. CPU-side
contract only: no renderer upload, sampler change, GPU capture or performance claim.

This directory replaces the 2-region **demo** in [matsynth-trim-mips-v1](../matsynth-trim-mips-v1/README.md)
with a reusable, validated contract that covers **every region** of the
[packed 12-region baseline atlas](../matsynth-trim-baseline-fixture/README.md) through mip 6.

## The red finding this answers

The packed 3072×1536 baseline atlas has **0 px gutter**: all 12 regions report
`min_border_gap_px = 0` in `matsynth-trim-mips-v1/mip_audit_manifest.json`. For an
atlas-resident bilinear sampler the required padding per side is `2^(M+1)` px to sample
through mip `M`, so mip 6 needs **128 px** and no region is safe. That fact is unchanged;
this wave does not repack the atlas.

## Chosen design: per-region mip tail, not a gutter repack

**Decision: formal per-region mip-tail contract (option a).** A gutter repack (option b)
would need new atlas geometry, re-baking/UVs and a new packing proof; the mip-tail path is
already demonstrated for two regions and is purely additive to the existing data model.

A mip tail is a different sampler contract: for each region, every level from 0 to 6 is a
**standalone texture containing only that region's own filtered texels**. Level `l+1` is
box-filtered from level `l` (albedo in linear light re-encoded to sRGB, height in metres,
tangent normals regenerated from the filtered metric height, roughness and AO box-filtered),
using the region's spec wrap bits (all 12 regions are `wrap_u = true`, `wrap_v = false`).
No level holds another region's pixels or any atlas gutter, so a sampler bound to one
region's level texture **cannot** read a neighbour: the cross-region gutter proof obligation
does not arise, and no `2^(M+1)` padding is required.

The contract makes that switch explicit rather than implicit:

```json
"sampling": {
  "scope": "region_isolated",
  "separate_texture_per_region": true,
  "cross_region_gutter_proof_required": false
}
```

Validation *requires* those values. A manifest that claims a cross-region gutter proof is
still required (`cross_region_gutter_proof_required: true`) or that a shared texture is
allowed (`separate_texture_per_region: false`) is rejected, not silently accepted.

## What is new (additive, no `TrimSheetSpec` change)

* [`crates/foreplay-ir/src/trim_mip_tail.rs`](../../../crates/foreplay-ir/src/trim_mip_tail.rs) —
  `TrimMipTailManifest` and friends plus `validate_structure()` /
  `validate_against_spec(&TrimSheetSpec)`; re-exported from `foreplay_ir` (module `trim_mip_tail`).
* [`crates/foreplay-player/src/bin/matsynth_trim_mip_tail.rs`](../../../crates/foreplay-player/src/bin/matsynth_trim_mip_tail.rs) —
  the generator and validator (`generate` / `validate` subcommands).
* This directory — the generated **all-12-region** manifest, its 336 level PNGs (84 levels ×
  4 channels) and the validation report.

`TrimSheetSpec`, its fields, its validation and the existing `matsynth_trim_mips` demo are
untouched.

### Manifest shape

```
TrimMipTailManifest
  schema: "foreplay.matsynth_trim_mip_tail"
  format_version: 1
  source_asset_id: <TrimSheetSpec::asset_id>
  max_mip_level: 6
  sampling: { scope: region_isolated, separate_texture_per_region: true,
              cross_region_gutter_proof_required: false }
  regions: [TrimMipTailRegion]
    region_id, base_pixel_rect, wrap_u, wrap_v
    levels: [TrimMipTailLevel]         // 0..=max_mip_level
      level, width, height
      height_min_m, height_max_m       // filtered metric height range at this level
      albedo, normal_from_height, roughness, ao: { path, bytes, sha256 }
```

`path` is relative to the manifest's directory. `trim_mip_tail_dimension(base, level)` in
the IR module is the single source of the floor-halving formula.

## Validation rules (`validate_structure` + `validate_against_spec`)

1. `schema` equals `foreplay.matsynth_trim_mip_tail`; `format_version` equals 1;
   `max_mip_level <= 16`; 1..=256 regions; `source_asset_id` equals the spec's `asset_id`.
2. Region IDs equal the spec's region set exactly (no duplicates, no unknown, none missing).
3. `base_pixel_rect` equals the spec region's `pixel_rect`; `wrap_u`/`wrap_v` equal the spec.
4. Levels are contiguous `0..=max_mip_level` (`level` = index, count = `max_mip_level + 1`).
5. Dimensions halve with floor: `width(level) == max(1, base_width >> level)` and the same
   for height (checked against the same helper the generator uses).
6. A wrapped axis must still have an **even** dimension at any level that is filtered again
   (the v1 box filter pairs two texels per axis). This is why the contract is capped at the
   levels the builder can honestly produce.
7. Height range is finite, `min <= max`, and nested inside the previous level's range
   (`min` never falls below, `max` never rises above; 1e-6 m rounding tolerance).
8. Every one of the four channel artifacts has: a portable relative path (forward slashes,
   no absolute root, no empty/`.`/`..` segment, no backslash or control character, ≤512
   bytes), `bytes > 0`, and a 64-character lowercase-hex `sha256`. Artifact paths are unique
   across the whole manifest.
9. Sampling declaration is `region_isolated` with `separate_texture_per_region = true` and
   `cross_region_gutter_proof_required = false`.
10. The binary (not the data-only IR module) then re-reads every file and checks its byte
    length, SHA-256 and PNG dimensions against the manifest.

The successful report states `cross_region_gutter_proof_required: false` and
`atlas_gutter_required_px: 0`, and counts regions, levels, artifacts and bytes.

## Generated files

| File | Content |
|---|---|
| `mip_tail_manifest.json` | the typed manifest for all 12 regions, 7 levels each (84 levels, 336 artifacts) |
| `mip_tail_validation.json` | `contract` report (counts, scope, per-region final sizes) + `file_verification` counts |
| `mips/<region_id>/mip_<level>_{albedo,normal_from_height,roughness,ao}.png` | the standalone per-region level textures |
| `README.md` | this document |

**Measured from `mip_tail_validation.json`:** 12 regions · 84 levels · 336 artifacts ·
32,290,254 artifact bytes; `files_checked = 336`, `dimension_checks = 336`,
`sha256_mismatches = 0`, `byte_length_mismatches = 0`, `dimension_mismatches = 0`.
Reported contract flags: `sampling_scope = "region_isolated"`,
`cross_region_gutter_proof_required = false`, `atlas_gutter_required_px = 0`.

| Region | Level 0 | Mip 6 | Levels |
|---|---:|---:|---:|
| `trim_top_red_plaster_weathered` | 1536×384 | 24×6 | 7 |
| `trim_top_white_stucco` | 1536×384 | 24×6 | 7 |
| `trim_mid_medieval_blocks_05` | 768×384 | 12×6 | 7 |
| `trim_mid_large_sandstone_blocks` | 768×384 | 12×6 | 7 |
| `trim_mid_old_stone_wall` | 768×384 | 12×6 | 7 |
| `trim_mid_sandstone_blocks_04` | 768×384 | 12×6 | 7 |
| `trim_bottom_gravel_ground_01` | 512×768 | 8×12 | 7 |
| `trim_bottom_cobblestone_01` | 512×768 | 8×12 | 7 |
| `trim_bottom_rock_face` | 512×768 | 8×12 | 7 |
| `trim_bottom_cliff_side` | 512×768 | 8×12 | 7 |
| `trim_bottom_worn_cracked_plaster` | 512×768 | 8×12 | 7 |
| `trim_bottom_quarry_wall` | 512×768 | 8×12 | 7 |

The chain is the same height-aware filtering as the 2-region demo (and the engine mip proof):
albedo filtered in linear space then re-encoded, height in metres, tangent normals regenerated
from filtered metric height (not naive vector averaging), roughness and AO box-filtered.
`normal_naive` is not part of the safe-path contract and is not emitted here.

## Commands

Generate (writes and validates the manifest, re-hashes the files, writes the validation report):

```sh
CARGO_TARGET_DIR=/tmp/foreplay-gutter-mip-target \
  cargo run -p foreplay-player --bin matsynth_trim_mip_tail --locked -- \
  generate --fixture docs/design/matsynth-trim-baseline-fixture \
  --out docs/design/matsynth-trim-mip-tail-contract-v1 --max-mip 6
```

Validate an existing manifest without regenerating (re-checks the spec binding, re-hashes all
336 files and compares PNG dimensions; exit code 1 on any mismatch):

```sh
CARGO_TARGET_DIR=/tmp/foreplay-gutter-mip-target \
  cargo run -p foreplay-player --bin matsynth_trim_mip_tail --locked -- \
  validate --fixture docs/design/matsynth-trim-baseline-fixture \
  --manifest docs/design/matsynth-trim-mip-tail-contract-v1/mip_tail_manifest.json \
  --report docs/design/matsynth-trim-mip-tail-contract-v1/mip_tail_validation.json
```

Tests:

```sh
CARGO_TARGET_DIR=/tmp/foreplay-gutter-mip-target cargo test -p foreplay-ir --lib trim_mip_tail
CARGO_TARGET_DIR=/tmp/foreplay-gutter-mip-target \
  cargo test -p foreplay-player --bin matsynth_trim_mip_tail
```

The player test `committed_mip_tail_manifest_validates_against_fixture_and_files` re-validates
the committed manifest and re-hashes every committed PNG, so the evidence cannot silently rot.

## Test results

* `foreplay-ir --lib trim_mip_tail` — **11 passed, 0 failed**: valid manifest + report,
  halving helper, wrong dimensions, region/level/wrap mismatches, duplicates, height-range
  nesting, unsafe paths/digests, sampling-declaration rejection, wrapped-odd rejection, schema
  and asset binding, JSON round-trip.
* `foreplay-ir --lib` (full crate) — **49 passed, 0 failed**; existing `trim_sheet` tests
  unchanged and still green.
* `foreplay-player --bin matsynth_trim_mip_tail` — **6 passed, 0 failed**: SHA-256 vectors,
  filtering helpers, `committed_mip_tail_manifest_validates_against_fixture_and_files`
  (re-validates the committed manifest and re-hashes all 336 committed PNGs) and
  `committed_validation_report_matches_manifest_summary`.
* `matsynth_trim_mip_tail validate ...` (re-run against the committed manifest) — exit 0:
  `valid: 12 regions, 84 levels, 336 artifacts, 32290254 bytes; ... cross_region_gutter_proof_required=false; atlas_gutter_required_px=0`.

## Remaining gaps (honest)

* The packed atlas is still 0 px gutter and still unsafe for an atlas-resident mip sampler;
  no gutter repack was produced. This directory is the alternative safe path, not a fix to
  the packed atlas.
* Nothing consumes the contract in the renderer: no sampler/upload path reads
  `mip_tail_manifest.json`, and there is no GPU capture for the 12-region tail. The previous
  [engine mip proof](../matsynth-trim-engine-mip-proof-v1/README.md) remains a 2-region demo.
* Validation cannot recompute the height range from the stored artifacts (height PNGs are
  not part of the contract); the range is trusted from the generator and only checked for
  finite, ordered, nested values.
* No anisotropic filtering, mip bias, compressed textures, seam measurement or timing; no
  claim that height-derived normals look better than naive normal mips.
* `wrap_u` wrap-around at coarse levels is by whole-texture wrap at the region's own texture;
  the contract does not cover a sampler that blends between regions or uses an atlas sub-rect.
