# Anatomy, muscle/tissue, and skin transfer

**Mode:** ENGINE R&D. Entry point: [Genny README](../genny/README.md).
This slice adds one procedural anatomy asset owner and one renderer compute
consumer. Do not add a second anatomy generator, tetra solver, or skin
sliding solver.

## Current ownership

| Quantity | Owner | Entry API |
|---|---|---|
| Authored anatomy, ABI v1 blob | `foreplay-anatomy` | `AnatomyDna` → `generate_anatomy()` → `AnatomyAsset` (`serialize`, `from_bytes`, `as_wgpu_bytes`, typed array accessors) |
| Authored → packed solver records | `foreplay-render::anatomy::asset_bridge` | `AnatomyBridge::from_asset(&asset)` |
| Hero deformation state (tissue cage) | `foreplay-render::anatomy::solver` | `AnatomySolver::new`, `write_bones`, `write_activation_targets`, `encode_frame`, `read_positions` |
| Crowd LOD state | same | `CrowdCapsuleSolver` using `AnatomyBridge::crowd_capsules` |
| High-resolution skin transfer | `foreplay-render::anatomy::skin` | precompute + WGSL modules + CPU oracle; **not yet in a live frame graph** |
| Houdini reference protocol | docs/scripts only | `docs/genny/visual-ground-truth-protocol.md`, `scripts/genny/houdini/` |

`AnatomyBridge::mesh` is the hero `AnatomyMesh`. Solver output is
`solver.output_positions_buffer()` (`V × vec4`, `xyz`, `w=1`); state lives in
`solver.vertices_buffer()`. The one-time bridge conversion is required because
the authored blob and solver records have different layouts; it is not a
per-frame copy. `AnatomyAsset::as_wgpu_bytes()` remains available for a
future single-upload path.

The MHR-based `Person` runtime's existing layer solver is documented in
[Jiggle](../people/jiggle.md). Its `body_fat_walk` example records bone-relative
skin offsets from the walking replay. The example uses the same full Jiggle
implementation available to `Flesh`, while the V5 scene uses the tissue cage.

## Commands

```sh
cargo test -p foreplay-anatomy --offline
cargo test -p foreplay-render --lib anatomy:: --offline
cargo run -p foreplay-render --example genny_anatomy_probe --offline -- \
  --out docs/genny/receipts/genny_anatomy_probe.json
```

Expected current result on Apple M5 / Metal: 28 generator tests, 32 render
anatomy tests (naga + layouts + CPU math + bridge + skin oracles), and a
real GPU receipt with measured gate values. The latest numbers are in
[`docs/genny/README.md`](../genny/README.md#final-measured-receipt-apple-m5-metal).

## Integration traps (learned in this pass)

1. **Asset → solver inverse-rest is transposed, not bit-copied.** Asset
   `tet_inv_rest` is row-major affine `[A | -A·x0]`; solver/WGSL wants true
   column-major `Dm⁻¹`. The bridge does
   `solver_inv[c][r] = asset_row_{r+1}[c]` and its test compares against
   `math::rest_inverse_shape`. Do not "fix" the bridge to copy the rows.
2. **Canonical `Pin` indices are muscle-loft vertices, not tissue-cage
   vertices.** The bridge snaps source pins to the cage, deduplicates, adds
   coverage anchors per tissue cell, then adds soft skeletal tethers. All
   cage vertices have a pin after mapping: hard anchors weight 1.0, soft
   tethers 0.001. Removing the tethers without replacing the anchoring model
   makes the head cell sag by roughly 0.5 m in 2 s; the GPU probe caught this.
3. **The hero VBD domain is the tissue cage.** Muscle lofts/fibers are
   generated and used to seed tet fiber directions; there is not yet one
   closed tet mesh per muscle. Do not describe the 86 muscle groups as
   individually tet-simulated.
4. **Skin is implemented but not wired.** The module exposes
   `skin::SKIN_WGSL_MODULES`, types/precompute/reference helpers and SSS
   parameters. It has naga validation and CPU oracle tests, but no frame-graph
   dispatch, no GPU timing, and no material shader hookup yet.
5. **Houdini is a reference target, not an asset dependency.** No `.hip`,
   Houdini geometry or Apprentice captures are in the repo. Captures must
   remain outside the repo and follow the manual protocol. There is no
   visual-parity claim until a blind comparison is actually run.
6. **Timing labels matter.** `gpu_compute_*` comes from timestamp queries
   (invalid zero ticks are filtered and counted). `benchmark_upper_bound_*`
   and `crowd_upper_bound_*` are synchronous encode+submit+wait bounds; do
   not call them pure GPU time.

## Current verified defaults

Default `AnatomyDna`: 709,888-byte blob; 1,368 skin vertices; 222 bones;
86 muscle groups; 3,612 muscle vertices; 258 fibers; 599 tet vertices,
1,096 tets, 17 tissue groups; 17 fascia cells; 17 crowd capsules. The bridge
emits 17 material groups, 6 vertex colors, 599 pins (103 hard + 496 soft),
and 17 crowd capsules. Default GPU receipt: zero-gravity rest stable; after
2 s gravity max 48 mm with no vertex over 100 mm; upper-arm.L activation
shortens mean fiber stretch to 0.8587 with total volume ratio 0.999365.
Hero compute (60 timestamp samples): mean 0.477 ms, p95 1.299 ms. Crowd
64-instance synchronous bound: 0.0061 ms/character. See the JSON receipt for
exact provenance.

## Next work

1. User runs the Houdini Apprentice protocol and supplies the manifest +
   captures (Phase 1). Do not fabricate or vendor these.
2. Wire `skin` bind groups/dispatches and the fragment detail helper into the
   live render frame graph and unified material; add GPU tests/timings.
3. Build the side-by-side clay/metric candidate renderer, run the blind
   metrics, and only then make visual-parity claims.
4. If more muscle fidelity is needed, adopt the moonshot build-now items
   (M01 isochoric active strain, M13 deterministic reductions/digest,
   M18 harmonic weights/SDF, M09 SDF-layer slide, M10 tension-only fascia).
   The 21-bet ledger and go/no-go probes are in `docs/genny/moonshot/`.
