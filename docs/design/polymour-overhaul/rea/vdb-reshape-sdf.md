# REA study card — VDB Reshape SDF / SDF morphology (T12)

**Status:** implemented, 2026-12-22. Code: `crates/foreplay-polyamour/src/sdf_morph.rs`,
SOP `SopOp::SdfMorph { spec: SdfMorphSpec }`. Clean-room from the public manual only.

## What Houdini's tool does (own words)

[VDB Reshape SDF](https://www.sidefx.com/docs/houdini/nodes/sop/vdbreshapesdf.html) moves an SDF
surface in or out along its normals: dilate, erode, open (erode then dilate) and close (dilate
then erode), by an offset in world units or voxels, with optional alpha masking from a second
VDB, a renormalisation accuracy setting, and optional trimming back to a narrow band.

## What we do

- Ops: `Offset`, `Dilate`, `Erode`, `Open`, `Close`, `Smooth { radius_voxels, iterations }`,
  `Resample { voxel_size_m }` on the quantised i8 `GpuSparseSdfTree`.
- **Band widening by re-distancing:** the zero set is extracted (Surface Nets), its vertices are
  Newton-projected onto the trilinear zero level, and voxels whose stored value is clamped get
  `sign · distance(zero-set) − shift` from a BVH. In-band voxels use `old − shift` directly. So
  offsets larger than the band are exact rather than limited by the band width, and no
  iterative renormalisation is needed.
- **Dirty bricks + halo:** an optional AABB mask with linear falloff; bricks outside
  `mask + falloff + 1 voxel` are copied bit-identically (downstream cache keys keep identity),
  new bricks are allocated only where the moved band reaches, all-background bricks are trimmed.
- **Declared error envelope** per op in `SdfOpReport.error_envelope_m`:
  base = `0.08·voxel + voxel²/(8R) + band/127`; open/close = 2×base; smooth adds the box-filter
  shift `σ²/R` with `σ² = iterations·k(k+1)/3·voxel²`; resample uses the coarser grid. `R` is the
  declared minimum curvature radius (`reference_radius_m`).
- Deterministic (sorted brick sets, fixed hasher). Houdini's alpha-mask VDB input is replaced by
  the AABB mask for now.

Measured on a 0.6 m sphere, 0.05 m voxels, 3-voxel band: max error 0.0023–0.0027 m for offsets
+0.3 / −0.25 / +0.05 (envelope 0.0062), smooth 0.0079 (envelope 0.0127), resample to 0.035 m
0.0025 (envelope 0.0062).

Release timings, 1000 bricks (0.02 m voxels, 34k zero-set triangles), 4-core container under
load (wave 1 was single-thread):

| Op | Wave 1 | Now, 1 thread | Now, 4 threads |
|---|---|---|---|
| Offset 0.05 m | 2.06 s | 303 ms | **92 ms** |
| Dilate 2 voxels | — | 269 ms | **88 ms** |
| Smooth r1 × 1 | 1.22 s | 301 ms | **86 ms** |
| Resample → 0.03 m | 1.08 s | 169 ms | **55 ms** |
| Masked dilate (brush, 48 bricks rebuilt) — time to preview | — | 65 ms | **29 ms** |
| Masked smooth r1 × 2 | — | 107 ms | **38 ms** |

What changed: `SdfReader` (dense/hashed brick index) and a parallel per-brick
`sign_change_cells` + `surface_nets_raw` replace the BTreeMap Surface Nets; redistance and the
smoothing field run per brick in parallel, assembled in sorted brick order (bit-identical to the
wave-1 output and to a 1-thread run). The exact distance search is coherent (neighbour-voxel
hints, lower-bound skips) and stops at the **saturation bound**: past `hw ± shift` the
quantised value cannot change. Masked ops extract the zero set only in a local region, which is
sized so every query stays exact: the local result equals the full evaluation
(`sdf_masked_local_recook_matches_full`).

WGSL band kernels (`sdf_brick_kernels.rs`: decode, offset/dilate/erode, separable box smooth,
source blend, encode) run over a flat `BrickAtlas` with a 6-neighbour table. A CPU mirror is the
authority. In-band voxels equal the exact op bit for bit, and the lavapipe (software Vulkan) run
matches the CPU mirror with max |Δ| = 0. They cover band-local ops only (|offset| ≤ band); the
exact zero-set path stays on the CPU.

## Acceptance tests (`sdf_morph.rs`)

- `sdf_offset_beyond_band_matches_analytic_sphere` — offsets bigger than the band, error ≤
  envelope, enclosed volume within 5 % of `4/3·π·(R+d)³`.
- `sdf_dilate_erode_open_close_envelopes`, `sdf_smooth_shift_within_envelope`,
  `sdf_resample_matches_analytic_sphere`.
- `sdf_masked_op_keeps_untouched_bricks_and_is_deterministic` — bricks outside the halo are
  byte-identical; warm == cold.
- `sdf_masked_local_recook_matches_full`, `sdf_ops_are_thread_count_independent`.
- `sdf_brick_kernels_*` — naga validation, CPU band kernels == exact op in band, GPU == CPU
  (skips without an adapter).
- `sdf_morph_sop_node_cooks_in_dag`; `sdf_morph_bench` (ignored).

## Not done yet

Wiring the WGSL kernels into the editor/cook graph (today they are tested, not dispatched);
GPU zero-set extraction; VDB alpha-mask input; mean-curvature / Laplacian flow smoothing;
anisotropic reshape. The 1000-brick ops sit at ~55–92 ms with 4 threads, against a < 100 ms
target, with little headroom on a loaded machine. On small assets the masked local region can
still cover most of the asset.
