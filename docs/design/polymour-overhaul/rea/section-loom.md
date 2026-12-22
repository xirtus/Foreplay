# REA study card: SectionLoom (Resample + Sweep + Loft, register T10)

**References (public manuals, read 2026-12-22):**
<https://www.sidefx.com/docs/houdini/nodes/sop/sweep.html>,
<https://www.sidefx.com/docs/houdini/nodes/sop/resample.html>
**Implementation:** `crates/foreplay-polyamour/src/section_loom.rs`
(`SopOp::Resample`, `SopOp::Sweep`, `SopOp::Loft`)
**Provenance:** clean-room. Only the public manual pages were read and are summarised below in
our own words. No SideFX text, code, scene files or Apprentice output are in the repo.

## What the Houdini tools do (our summary)

- **Resample** re-spaces curve points: even lengths with a ceiling on segment length, a fixed
  segment count, or spacing measured along one axis. Distance can be measured along the arc
  or along chords. It can write distance, tangent, a unit curve parameter and the source curve
  number onto the points.
- **Sweep** places cross-sections along spine curves. Sections come from a second input or
  from built-in tube, square or ribbon shapes. Several sections can be assigned per vertex,
  per primitive or by attribute. Orientation comes from the curve normal, an axis, an
  attribute or a custom up vector, with roll/yaw/pitch and twist per edge, per distance or by
  attribute. Scale can be uniform, ramped along the spine or per point. Open tubes can be
  capped (single polygon or grid caps) and the caps grouped. UVs can be computed with length
  weighting and seam options. Spine and section attributes are copied by rule.

## What Polymour does differently (real-time angle)

- **Rotation-minimising frames by double reflection** (published method of Wang et al.,
  2008), not Frenet frames. No flips at inflections or straight runs. **Closed spines spread
  the holonomy angle along the length**, so a torus closes with no seam twist. This
  generalises the Flora organ sampler's parallel-transport frames
  (`arbor_geometry::parallel_transport_frames`) to every modelling curve.
- **Curvature-adaptive resampling by equidistribution.** Turning angle becomes a station
  density, clamped between a minimum and maximum segment length. The density is integrated and
  stations are placed at equal steps of the integral. That is one pass, no iteration, and
  corners get stations while straight runs stay cheap.
- **Stations remember their source segment and parameter.** Spine point attributes are
  interpolated exactly by arc length (floats lerp, labels copy the nearer parent).
- **Profiles are matched by arc length**, so profiles with different point counts blend
  along the spine (square to circle). Clockwise profiles are re-wound so sides always face
  outward, and capped results are oriented outward by signed volume.
- **Ramps are plain sampled curves** (`Ramp`, sorted `[u, value]` keys) for scale and twist
  over `curveu`. They serialise into the cache key and are bit-stable.
- **Loft** resamples curves of different counts to one count, and aligns each closed curve's
  start point and direction to its predecessor (minimum squared distance over cyclic shifts and
  reversal), so a loft never twists because of authoring order. Optional Catmull-Rom rows are
  added between curves. UVs are continuous: U is normalised arc length with a single seam
  column, and V is cumulative mean row distance.

## Acceptance tests (`section_loom::tests`)

| Gate | Test |
|---|---|
| Helix frames orthonormal; the normal never turns more than the tangent (no flips) | `rmf_on_helix_is_continuous_and_orthonormal` |
| No twist over a planar 3/4 turn; a closed non-planar loop closes without a seam jump | `planar_three_quarter_turn_has_no_twist_and_closed_curves_close` |
| Uniform arc spacing exact; adaptive mode denser at a corner; closed polygons stay closed | `resample_uniform_and_adaptive` |
| Capped straight sweep watertight with analytic polygon-prism volume; spine attribute follows stations; ramped, twisted helix sweep watertight; bit-identical repeat | `capped_sweep_is_watertight_with_analytic_volume` |
| Square-to-circle multi-profile sweep watertight; closed spine gives a watertight torus | `multi_profile_sweep_and_closed_spine_torus` |
| Loft of 6/8/12-point rings: watertight with caps, one UV per point except an exact u+1 seam, V monotone, bit-identical | `loft_different_counts_has_continuous_uvs` |
| SopDag spine -> Sweep -> LoopCut: warm == cold, warm recook is a cache hit | `sop_dag_sweep_and_loopcut_cook_warm_equals_cold` |

## Not yet done

- Section attributes (from input 1) are not carried; only spine attributes and prims are.
- Stretch-around-turns compensation and grid (bulged) end caps.
- Per-vertex section selection by attribute; profiles are spread evenly along the spine.
- Polygon spines: only polylines are spines (closed when they end on their first point).
