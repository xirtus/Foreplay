# MatSynth trim — real-engine mesh-level + AO proof v1

**Date:** 2026-12-21  
**Wave:** B R5 (continuation of [the remediation plan](../matsynth-trim-review-remediation-plan.md))  
**State:** real Foreplay unified-renderer capture on Apple M5 / Metal (`used_hardware_gpu: true` for every
frame). This is a bounded mesh/AO proof, **not** a full scene, not a POM/shadow/GI proof, and not an
AAA comparison or performance claim.

## What is new relative to the v1 single-quad proof

1. **A real non-flat mesh, not one quad.** A three-step block stack of 18 axis-aligned faces
   (80 vertices, 40 triangles, 1.2 × 1.5 × 1.35 m bounds) is drawn with the unified HDR renderer.
   It has three visible non-coplanar normals per block, real depth and self-occlusion.
2. **Explicit packed-atlas UVs.** Each face maps a named region of the 3072×1536, 12-region trim
   atlas; all 12 regions are referenced. UVs are a half-texel centre inset into the region
   (`[x+0.5, x+w-0.5]` / `[y+0.5, y+h-0.5]`), so linear filtering never taps a neighbour across the
   atlas's **zero gutter**. Two faces tile their region inside the face (`block_a.back` and
   `block_a.bottom` are 2×1 tiles); the three top faces use `rotated_uv: true` (region U/V axes
   swapped to suit the treads). The exact 18 face→region assignments, atlas pixel rects and UV rects
   are in `engine_mesh_proof_manifest.json` under `geometry.face_assignments`.
3. **Additive AO input** (`ImportedPbrTextures.ambient_occlusion: Option<ImportedImage>`, `Default`
   = `None` = unoccluded white) sampled from the fixture's authored `ao.png`, and a paired
   **AO off/on** capture on the same mesh/material/camera/light.

The hardware/capture protocol is the v1 proof's: same unified renderer, 30° vertical FOV perspective
camera, directional light travel `[0.58, -0.48, -0.66]`, colour `[1.0, 0.95, 0.85]`, energy 3.4,
`proof_config()` (dark ambient `[0.05,0.06,0.075]`, black box-room PMREM, clear black, ssgi/ssr/sss/
fog/decals/taa off, shadows off). Render size is 1024×768; two views (`front_right`, `left_high`).
The **AO pair** uses the same config with only `scene.gi.ambient_energy` raised 1.0 → 6.0 so the
ambient-only attenuation is visible in 8-bit output; the flat/full pair keeps the v1 config unchanged.

```sh
CARGO_TARGET_DIR=/tmp/foreplay-mesh-proof-target \
  cargo run -p foreplay-player --bin matsynth_trim_engine_mesh_proof --locked -- \
  --fixture docs/design/matsynth-trim-baseline-fixture \
  --out docs/design/matsynth-trim-engine-mesh-proof-v1
```

Exit 0; `adapter` = `Apple M5 (Metal) - Driver:  [IntegratedGpu]`.

## Measured results (1024×768 per capture, 786,432 px)

| View | Mesh pixels (depth-covered) | flat→full changed px | of mesh px | mean abs RGB Δ | max Δ | AO off→on changed px | of mesh px | mean abs RGB Δ | max Δ | AO brighter px | linear depth span |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `front_right` | 196,339 (24.97%) | 173,303 | 88.27% | 2.44 | 108 | 129,246 | 65.83% | 0.433 | 49 | **0** | 1.090 m (3.93–5.02) |
| `left_high` | 195,304 (24.83%) | 187,096 | 95.80% | 2.96 | 109 | 129,261 | 66.18% | 0.353 | 49 | **0** | 0.947 m (4.09–5.04) |

* **flat vs full** = albedo-only atlas vs albedo + tangent normal + roughness atlas, both
  `ImportedPbrTextures`, v1 proof config. The normal + roughness maps change real rendered pixels on
  the multi-face mesh (88–96% of the mesh pixels), including visibly deeper relief in the
  `mesh_comparison_*` images.
* **AO off vs on** = same full material at `ambient_energy = 6.0`, with and without the AO input.
  On average 66% of mesh pixels change; **no pixel is brighter with AO on** in either view
  (`ao_pixels_brighter_with_ao: 0`) — the channel only attenuates. This is actual AO use: the sample
  goes to the G-buffer surface AO slot (`ClusteredDecalSurface.orm_and_mask.x`), which
  `UNIFIED_PROBE_GI_WGSL` multiplies into indirect diffuse (base ambient + GI) and reflection IBL.
  `UNIFIED_DIRECT_PBR_WGSL` does not read AO, so direct lighting is unchanged. It is **not** an
  albedo tint.
* **Depth** comes from the full frame's `depth_ndc` readback and is saved as a grey visualisation
  (`mesh_depth_*`, nearest = 255, background = 0). Covered pixels span 1.09 m / 0.95 m of linear view
  depth (near 0.1, far 1000) and 0.0055 / 0.0046 in raw NDC — a camera-facing flat quad would be
  constant-depth. This is geometric depth/occlusion only, not a shadow/depth-prepass claim.
* The AO source is the fixture's MatSynth *local height* AO (`ao.png`, u8 mean 0.924, min 3,
  max 255), not mesh/sky/sun visibility.

## Engine changes (all additive; shared renderer shaders touched only where AO requires it)

* [imported_material.rs](../../../crates/foreplay-render/src/unified_pipeline/imported_material.rs):
  `ImportedPbrTextures.ambient_occlusion: Option<ImportedImage>` (linear, sampled R, RGBA8Unorm),
  upload path reusing mips/`uv_sampler`; a new `texture(7)` binding in the imported-material bind
  group layout and neutral white fallback (so `Default` / older callers are unchanged).
* [unified_pipeline.rs](../../../crates/foreplay-render/src/unified_pipeline.rs): the gbuffer shader
  samples `t_material_ao` and stores AO; the unpack shader puts it in
  `ClusteredDecalSurface.orm_and_mask.x` (already the AO slot consumed by the probe-GI / baked-GI
  shaders).
  **No fifth MRT target was possible**: this device's `max_color_attachment_bytes_per_sample` is 32
  (= 4×RGBA16F, confirmed by the binary's limit print). So AO is packed into the existing `g0.a` with
  SSS/receiver mode: when the AO sample is < 0.999, `g0.a = 8 + a4*48 + receiver*16 + s4`
  (4-bit AO, 2-bit receiver, 4-bit SSS strength — all exact integers in f16); when AO is absent
  (default white, 1.0) the legacy `sss + receiver*2` encoding is written **unchanged**. The unpack
  decodes both ranges. Consequence: on draws that actually use an AO map, AO and SSS strength are
  16-level quantized (AO mean Δ 0.433/0.353 u8 and max 49 in this proof); unprecise SSS is a known
  limitation of this packing, not a hidden change for AO-free materials.
* The existing sampler `uv_sampler` is used for AO too: U=Repeat, V=ClampToEdge (all 12 regions have
  `wrap_u=true, wrap_v=false`), linear filtering, level-0 atlas only (no mip chain uploaded).

Tests run (isolated target dir):

```
cargo test -p foreplay-render --lib --locked unified_imported  → 2 passed, 0 failed
cargo test -p foreplay-render --lib --locked unified_baked_receivers → 2 passed, 0 failed
```

## Artifacts and hashes

All 16 PNGs listed in the manifest's `views[].artifacts[].sha256` match files on disk. Manifest:
`engine_mesh_proof_manifest.json` sha256 `9db37b59e0d43f3cf10e6dce32a8026ef6d4610b79383b81cfe602aa21024f60`.
Selected hashes (full per-file SHA-256 is in the manifest):

| file | sha256 |
|---|---|
| `mesh_comparison_front_right.png` | `ec871deac1bd8ac8cc950c4554021e85eb5db363eebf744fdd9f6b4944f71720` |
| `mesh_comparison_left_high.png` | `f0286e2ae80dd309e07e679d644111df94995f5e36dd3156a7cfd7d331c7dafb` |
| `mesh_ao_comparison_front_right.png` | `1ad5310c8822a655717860b8f4c728eea0788c22425e270fb1d84fbf808a51e0` |
| `mesh_ao_comparison_left_high.png` | `70430120778c633908b9a1168c04c531965a575005d62bd246ebf973a68a5ef0` |
| `mesh_depth_front_right.png` | `65150239a65f5ec5fe0c79088cf9b0a1e7b69058a19b646676c093bcf7bcf478` |
| `mesh_depth_left_high.png` | `0459391fcf2a3ce25fe0ec5457d5fdbf99ad9be745119e638df7fe971a2e5f0e` |

Per-view artifacts: `mesh_flat_*`, `mesh_full_*`, `mesh_comparison_*` (flat|full),
`mesh_ao_off_*`, `mesh_ao_on_*`, `mesh_ao_comparison_*` (off|on), `mesh_ao_diff_*` (|off−on|×8),
`mesh_depth_*`. Visual index: `index.html`. The two views' cameras (look-at centre
`[0, 0.75, 0.325]`): `front_right` at `[2.231, 2.718, 3.868]`, `left_high` at
`[-2.382, 3.727, 2.945]`.

## What remains unproven / limitations

* One three-block mesh, two views — not a full scene, terrain, character, or production asset.
* No mip chain is uploaded and the packed atlas still has **zero gutter**; face UVs are centre-inset
  so this proof does not make the packed atlas safe for cross-region mip/bilinear sampling.
* No POM/parallax, anisotropic filtering, compressed textures, shadow maps, non-zero GI probe data,
  texture streaming or performance claim. Frame timings are not reported (cold pipeline setup).
* AO is the authored local-height AO, attenuated only on indirect ambient/GI terms; it is not
  scene-geometry AO. On AO-active draws, AO and SSS use 4-bit fields (see engine changes).
* UV tile counts round face size / region physical size, so faces can stretch vs authored texel
  density — no texel-density or UV-unwrap-quality claim.
* No comparison to any external AAA reference.
