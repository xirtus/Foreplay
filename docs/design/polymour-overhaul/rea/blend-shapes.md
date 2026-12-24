# REA study card: Blend Shapes / Sequence Blend (register T23)

**Reference (public manual, read 2026-12-22):** <https://www.sidefx.com/docs/houdini/nodes/sop/blendshapes.html>
**Implementation:** `crates/foreplay-polyamour/src/sop_blend.rs`, `SopOp::BlendShapes`, `SopOp::SequenceBlend`
**Provenance:** clean-room. Only the public manual page was read; it is summarised below in our own words.

## What the Houdini tool does (our summary)

The first input is the source shape, and further inputs are targets that share its topology. Points are matched by an id attribute when one is given, and otherwise by point number. Each target has its own weight. A point attribute can mask the weights. Weights above 1 or below 0 exaggerate the shape. A list chooses which attributes interpolate, and unmatched attributes switch over without blending. Rotations and normals can be interpolated spherically. Separate Sequence Blend and Time Blend nodes handle blending through a sequence of shapes.

## What Polymour does differently (real-time angle)

- **Validation before blending.** Matching by point number requires identical primitive and vertex topology. Matching by id requires unique ids, and every base id must exist in each target. A mismatch is an explicit `SopError::Modeling` that names the target and the cause, never a silent partial blend.
- **Exact endpoints.** The affine form `base·(1−Σw) + Σw·target` makes weight 0 return the base and weight 1 return the target bit-exactly. Integer sequence positions also return their input exactly.
- **Normals by rule.** `Recompute` rebuilds vertex `N` from the blended points: smooth prims get area-weighted point normals, and faceted prims get face normals. `Keep` leaves the normals as they are.
- **Shared evaluator for runtime.** `compact: true` uses Persona's quantised sparse evaluator (`PersonaMorphSpace`), the same one that drives characters at runtime. Each moved point costs about 10 bytes instead of 12 bytes per point per target. Results match the dense path within quantisation (< 1e-4 in the test).
- **Memory is reported.** The detail attribute `blend_delta_bytes` records the size of the blend arrays. The manifest declares reads and writes (P, id, mask, extra attributes, vertex N) and a halo of one ring when normals are recomputed.

## Acceptance tests (`sop_blend::tests`, `sop_manifest::tests`)

| Gate | Test |
|---|---|
| Weights 0 / 0.5 / 1 exact; normals follow (equal to recomputing on the target) | `weights_zero_half_one_are_exact_and_normals_follow` |
| Topology mismatch and missing id attribute error explicitly | `topology_and_id_mismatches_are_explicit_errors` |
| Id matching follows reordered points; compact (Persona) path matches dense | `id_matching_follows_reordered_points_and_compact_uses_persona` |
| Sequence endpoints equal their inputs; DAG warm cook equals cold | `sequence_endpoints_equal_inputs_and_dag_cooks_warm` |
| Manifest arm, kind name, sample op | `manifest_covers_every_sop_op_and_matches_cook_contract` |

## Not yet done

- No spherical interpolation for quaternion or normal attributes. Only float, vec2, vec3 and vec4 point attributes blend.
- No primitive-id matching for volumes or packed primitives, and no Time Blend.
