# REA study card: cage bake of geometry textures (register T09)

**Reference (public manual, read 2026-12-22):** <https://www.sidefx.com/docs/houdini/nodes/cop/bakegeometrytextures.html>
**Implementation:** `crates/foreplay-polyamour/src/cage_bake.rs` (`bake`, `rebake_charts`, `BakeSpec`), BVH queries in `pathtracer.rs` (`SahBvh::ray_closest`, `SahBvh::closest_point`).
**Provenance:** clean-room. Only the public manual page was read and is summarised below in our own words. No SideFX text, code, scene files or Apprentice output are in the repo.

## What the Houdini tool does (our summary)

The node bakes high-resolution detail into textures laid out by a low-resolution mesh's UVs. Each map has its own switch: tangent-space and world-space normals, a rounded-edge normal, position, occlusion, curvature, edge and cavity masks, thickness, height, alpha, and custom attributes. Rays start in one of three ways. They can go out both ways along the low mesh's normals. They can start on a cage mesh that has the low mesh's topology. Or they can start on an automatic cage pushed out by an offset, with a softening control. A ray bias can be used instead of a cage. A UV boundary fill extends colours past chart edges by a padding distance. The page says this fill is slow and best left for final bakes. Occlusion, curvature and the other sampled maps each have a sample count, plus a global multiplier. A UDIM override bakes a single tile. Each map has its own output port.

## What Polymour does differently (real-time angle)

- **Chart-owned gutters, not a colour smear.** Padding is planned from the UV layout alone. Each empty texel within `padding_px` rings belongs to the nearest chart (Chebyshev rings, lowest chart id on ties). It copies one texel of that chart, so two charts never blend in a gutter. The plan depends only on the layout, so it costs almost nothing and is the same on every re-bake.
- **Persistent chart ids drive the bake.** Chart ids come from the wave-1 seam graph (`UvFlattenResult::face_chart`) or from `uv_island_charts`. `rebake_charts` re-shades only the texels, gutters included, owned by dirty charts. Every other texel is copied bit for bit. If the UV layout changed under it, the call fails with `LayoutChanged` instead of mixing two layouts.
- **Diagnostics are data.** Every texel has a status (empty, hit, miss or gutter), a first-hit distance from the cage, the source primitive hit and its owning chart. Cage misses are listed by texel. A bad cage shows up as a list of texels to fix, not as black pixels found later.
- **Exact ids.** Material id is a `u32` image read from the source primitive. It is never filtered.
- **Deterministic and parallel.** Rasterisation is serial (the lowest triangle wins overlaps). Shading is a pure function of the texel: AO and thickness directions are hashed from the texel coordinates on a stratified grid. Work is split into contiguous runs over `std::thread::scope`. Results are bit-identical for any thread count, and the test checks this. BVH ray ties now go to the lower triangle index, so the result does not depend on BVH layout either.
- **Linear, typed outputs.** Every map is linear `f32` with 1 or 3 channels and no 8-bit encoding inside the baker. Tangent normals use a per-(point, chart) accumulated UV tangent frame with an explicit handedness sign.

## Maps implemented

Tangent-space normal, object normal, ambient occlusion (cosine-weighted, open fraction), curvature (mean curvature from vertex normals, positive when convex), thickness (inward hemisphere, normalised), position, height (signed distance along the low normal) and material id. Cage: `Offset(d)` or `Mesh(cage)` (same point count as the target). A ray goes from the cage through the low surface and continues for `ray_margin`.

## Acceptance tests (`cage_bake::tests`)

| Gate | Test |
|---|---|
| Two-chart slab vs analytic normals (max error < 0.02), unit length, handedness (+x slope gives −x tangent component), height within 2e-3, material ids exact per chart, coverage > 99.9 %, no misses | `two_chart_slab_matches_analytic_normals_ids_and_height` |
| Every gutter texel copies a hit texel of its own chart; the owner is the nearest chart (lowest id on ties); 2×2 mip blocks of one chart stay unit-length | `gutter_dilation_stays_inside_each_chart` |
| Partial re-bake: texels outside the dirty chart are byte-identical to the previous bake, dirty-chart texels equal a full bake, the whole result equals a full bake, and a moved UV layout is refused | `partial_rebake_leaves_untouched_chart_byte_identical` |
| Tight explicit cage names its misses; 1 thread == 4 threads; typed errors | `cage_mesh_misses_are_named_and_results_are_thread_independent` |
| 1024² timing (normal, position, height, id, curvature; 16k source triangles): see below | `bake_1024_timing` |

**Timing (4 cores, 1024², 370k covered texels):** release build 165 ms full and 149 ms to re-bake one of the two charts. Re-bake time is mostly fixed setup (BVH build, raster, curvature), so caching the source BVH across re-bakes is the next win. A debug test build takes about 1.0 s and 0.75 s.

## Not yet done

- AO, thickness and curvature reach across chart borders (rays, one-ring). A partial re-bake with these maps is only exact if the caller also marks neighbouring charts dirty. An automatic halo is not done yet.
- No UDIM tiles (single 0–1 tile), no denoise, no anti-aliasing (one sample per texel centre), and no edge, cavity or rounded-edge maps.
- No editor or COP node yet. The bake is a library call, because its outputs are images and not `SopOp` geometry.
- The GPU path (`foreplay-render` lightmapper) is not wired to `BakeSpec`.
