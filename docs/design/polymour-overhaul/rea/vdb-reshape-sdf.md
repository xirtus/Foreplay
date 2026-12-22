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

Release timings, single thread, 1000 bricks (0.02 m voxels, 34k zero-set triangles): offset
2.06 s, smooth 1.22 s, resample 1.08 s. Not yet real-time: the zero-set extraction reuses the
BTreeMap-based Surface Nets of `convert_vdb`; a hashed/per-brick extractor and a parallel brick
loop are the next step (masked edits already touch only the dirty bricks).

## Acceptance tests (`sdf_morph.rs`)

- `sdf_offset_beyond_band_matches_analytic_sphere` — offsets bigger than the band, error ≤
  envelope, enclosed volume within 5 % of `4/3·π·(R+d)³`.
- `sdf_dilate_erode_open_close_envelopes`, `sdf_smooth_shift_within_envelope`,
  `sdf_resample_matches_analytic_sphere`.
- `sdf_masked_op_keeps_untouched_bricks_and_is_deterministic` — bricks outside the halo are
  byte-identical; warm == cold.
- `sdf_morph_sop_node_cooks_in_dag`; `sdf_morph_bench` (ignored).

## Not done yet

WGSL kernels (CPU only), VDB alpha-mask input, mean-curvature / Laplacian flow smoothing,
anisotropic reshape, parallel brick loop.
