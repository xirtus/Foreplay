# REA study card: SurfaceWalker (Walk on Surface, register T28)

**Reference (public release notes, read 2026-12-22):**
<https://www.sidefx.com/products/whats-new-in-h22/>
**Implementation:** `crates/foreplay-polyamour/src/surface_walk.rs` (`SopOp::SurfaceWalk`)
**Provenance:** clean-room. Only the public release-notes page was read. It describes the
feature in one sentence, so the design below is ours. No SideFX text, code or assets are in
the repo.

## What the Houdini feature does (our summary)

It moves points and curves across a mesh, steered by directions, attributes or vector
fields, for modelling and effects work.

## What Polymour does (real-time angle)

- **The walker lives on a triangle.** It moves in straight lines in the triangle plane; at an
  edge it crosses to the neighbour and the direction is unfolded about the shared edge (a
  straightest-geodesic step). Points are on the mesh by construction, with no project-back,
  and a step is exact surface distance.
- **Second-order field steps.** For field walks it probes half a step ahead and walks the full
  step along the field found there, so rotational fields do not spiral outward the way an Euler
  walker does. `Geodesic` mode keeps the transported direction with no probe.
- **Fields:** a constant vector, a `Vec3` point attribute (barycentric), or a geodesic launch
  vector. All are projected into the tangent plane every step.
- **Termination:** open boundary (`walk_status` 1), vanishing field (2) or the step / length
  limit (0). The step count is bounded, so there are no endless loops.
- **Deterministic seeds:** input points snapped to the closest surface point, explicit
  positions, or an area-weighted scatter from a `u64` seed (splitmix64).
- **Frame attributes:** `walk_tangent`, `walk_normal`, `walk_side`, `walk_dist`, `curveu`,
  `walk_id`, `walk_prim` (the surface primitive under each point), ready for SectionLoom
  sweeps.

## Acceptance tests (`surface_walk::tests`)

| Gate | Test |
|---|---|
| Over a hill: every point within 1e-4 of the surface, chords between 0.9 and 1.0 of the step, ends at the boundary, gains height | `walker_stays_on_hill_with_exact_steps_and_ends_at_boundary` |
| Saddle path stays on the symmetry line; two fields give different curves; geodesic on a flat region is straight | `saddle_path_is_stable_and_fields_differ` |
| Rotational attribute field: bounded steps, radius kept, seeded scatter bit-identical, different seed gives a different result | `vector_field_attr_seeded_scatter_is_deterministic_and_bounded` |

## Not yet done

- Closest-point queries are brute force (fine for authoring sizes; BVH later).
- No heightfield (`foreplay-terrain`) adapter yet; convert to a mesh first.
- Walkers do not avoid each other or their own path (no "no self-crossing" option).
