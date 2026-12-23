# Oxide cave and crafting camp environment pass

This brief covers Starter Cavern and Timber Camp on the multiplayer island. The visual references are the two supplied Hyper MST montages, especially the torch-lit cavern, the wooded cabin approach, and the near-water shot. The Oxide baseline is the same set of views from the previous camp-polish capture. The separate Fernbank tutorial island is a source of reusable systems and art. The scope here stays with the multiplayer island.

| View | Reference cues | Oxide treatment in this pass |
| --- | --- | --- |
| Starter Cavern | Thin, irregular rock courses with shadows beneath their lips, angular interruptions in the ceiling and readable torch-lit routes | Removed the wall material from the walking surface. The floor has matte graded scree, and the slate courses use a shared world-height function across the wall projections. Roof joints vary in span and depth, and staggered ledge pieces break up the largest unbroken silhouettes. |
| Cabin and workshop approach | Bare ground in the active clearing, tall light-catching trunks and overlapping crowns at different distances | The three mature pine families now have distinct trunk clearance and crown density. Original bark gets more irregular splits and less repeated looping grain. Grass and ferns follow the forest edge, with room around the cabin, trail, stations, chest and farm. Use the deck-derived timber kit as the reference for future cabin pieces. |
| Timber Camp bank | Subdued mineral sand, fractured dark rock and intermittent tufts at the wet edge | Restrained microrelief and scattered mineral grains replace the stronger streaks in the sand texture. The rock bank uses matte aggregate with modeled shelf lips inside the existing rasterized bank footprint. Sedge tufts concentrate just above the waterline. |

## Site scale and layout

Both scenes are on `mst_pro_island`. The Starter Cavern warp is **(26.74, 18.71, 308.95) m**. The Timber Camp warp is **(27.50, 12.60, 102.00) m** and the cabin approach capture starts by **(11.20, 12.30, 120.00) m**. The archive's main cavern mesh measured approximately **50.71 × 23.19 × 67.99 m** in the previous capture. The new procedural shell measures **41.00 × 11.52 × 44.91 m** and contains **75,652 triangles**, of which **16,922** use the floor material. These mesh bounds include portions outside the camera and playable gallery. Use the six tested gallery landmarks, original transforms and traversable collision to judge the playable scale. This pass uses the same extraction volume, gallery anchors, map collision and activity positions. The shell applies render-only relief.

The lush pool in the reference collage is a separate lighting and dressing reference. The mounted playable Starter Cavern has a dry interior on the Oxide route. A new pool would need a specific local pocket and a traversal/collision review. The existing Neptune shoreline stays at the island's authored water level.

## Next visual targets

1. **Cavern and tunnel mouth.** Use the supplied Starter Cavern concept as the primary visual target. It has detailed charcoal stone, a close gravel floor, distinct cyan crystal clusters, and a skylight with hanging foliage and a visible sun shaft. The current pass replaced the imported ruin slots with matte stone where packed masks appeared as emissive color. Author actual mineral geometry with controlled cyan spill at the tunnel, then light the warm workshop and cooler daylight opening independently. Review the floor at player height and keep large fragments clear of the central route.
2. **Cabin and forest.** Use the low porch view to read the door, usable stairs and worn end grain before the foliage. Accumulate leaf litter at the clearing edge, with sparse cover on the desire line. Check the inlet from halfway to the cabin for distinct foreground, near-shore trees and background crowns. Compare light transmission on the pine tips before increasing foliage density.
3. **Rock bank and sand.** Compare the camera at ankle height and then on the bank. Maintain a clear dry-to-damp-to-water transition with small stones and interrupted foam. Inspect shoreline openings and bank overlaps at two angles with the same water level. Any actual collision contour change should be checked by running, jumping, and approaching from the water.
4. **Performance.** Capture the same poses at the same resolution, quality setting and lighting before making a performance claim. Record steady-state GPU frame time, resident memory and visible geometry for the cave, cabin and waterline. A denser understory should preserve the route's existing camera clearance and frame time. This pass keeps one camp groundcover batch and uses two material sections for the cavern shell.

## Fernbank wildlife bindings

| Wildlife | Local evidence | Oxide integration |
| --- | --- | --- |
| Seagull | Fernbank has `SkyFlockSystem` and articulated body, tail and wings in its prop renderer. | Oxide stages four view-only gulls over the inlet with original feathered geometry and the Fernbank two-joint flap cadence. Their orbit centers near `(0, 19, 78)`. The staging test verified 912 finite vertices, stable geometry at the same time, translation and wing-span changes across samples, and zero vertices at Giant's Clearing. A separate terrain probe sampled the orbits at 101 angles per bird and found at least 14.18 m of ground clearance. |
| Small fish | Fernbank has `OceanAnimalSchool` and water-depth configuration. Oxide already stages its native fish and a gameplay catch independently. | Reuse the school solver only in terrain samples deep enough to clear the water surface and bottom. Render small fish with the existing Oxide presentation geometry. Maintain a separate deterministic seed and keep the ambient school independent of the authoritative catch. |
| Deer | Oxide already spawns authoritative deer with idle, grazing and locomotion roles. The current rig discovery checks `SKM_red_deer*` in the mounted Hyper archive. The audited Fernbank and SupraSurfer packs yielded no independent terrestrial deer donor. | When an owned deer is available, bind it through the existing `RedDeer` rendering slot. Keep the host actor id, hit volumes and behavior established by the rewrite, and verify grazing-to-flight foot movement from both clients. A procedural ambient bird can land sooner while the deer import waits on a suitable body. |
| Marine animals | The Fernbank register records cooked SupraSurfer sea turtle and shark assets with texture and rig evidence. | They fit the open coastal map. The crafting inlet concept uses small schooling fish and shorebirds. |

The asset provenance for this pass is the repository's procedural SDF slate and authored surface functions, the shared allometric tree generator, the existing terrain-aware biome scatter and the shared Fernbank wing articulation. [Cave rock and scree](../../../crates/foreplay-player/src/oxide_mst_view/rock.rs) · [Shore bank and sand](../../../crates/foreplay-player/src/oxide_mst_view/shoreline.rs) · [Tree variants](../../../crates/foreplay-player/src/oxide_mst_view/woodland.rs) · [Groundcover](../../../crates/foreplay-player/src/oxide_mst_view/groundcover.rs) · [Oxide gulls](../../../crates/foreplay-player/src/oxide_mst_view/ambient_wildlife.rs) · [Fernbank asset register](assets.md) · [Wildlife simulation](../../../crates/foreplay-core/src/rea_living_ecosystems.rs)

## Second realism pass

- A 0.3125 m cave extraction grid preserves the tested gallery clearance and yields 97,156 visual triangles, including 23,545 floor triangles, with no collision triangles. The standalone mesh probe measured an approximate envelope of 40.66 × 11.61 × 44.95 m.
- The shore uses a scalloped, tapered shoulder and a lower-contrast sandstone material. Mature pine sprays are bent through an additional mesh segment and shade interior and exterior foliage separately.
- The Neptune basin shades its existing surface with filtered cross ripples, depth extinction, refined bank reflections, and foam concentrated at the shore. It uses the authored water level and interaction surfaces. Poseidon’s IFFT and the FluidFlux waterfall are separate paths.

## Matched captures

The `oxide_mst_headless_metal_renders_cave_menu_and_island` gate passed on Apple Metal with the revised environment and gulls. It captured the cave entry, the standard Timber Camp view, the cabin approach and the waterline at 960 × 540 and checked placement transforms against the mounted baseline. The low-waterline view is authored at **(10.8, ground, 94.5) m**, yaw **1.05**, camera arm **2.8 m**. Giant's Clearing is a separate gameplay and performance view from the two environment locations.

The matched images show a clear reduction in floor sheen and directional texture streaks. The cave's exposed ledge facets still read sharply against the smoother walls. Bright cyan props at the tunnel end stand out against the mineral palette. At the cabin, close pine branch cards remain visible and the approach still has exposed patches with little cover. In the tight shot from the shore, the tall lip of the near bank and hard reflection silhouettes remain visually conspicuous. Those features are the priorities for the next art pass, along with the damp cave dressing shown in the reference montage.
## Surface detail at walking distance and across the valley

Oxide's first shared treatment breaks up repeated ground and procedural stone
surface patterns. It mixes two differently scaled UV samples through a smooth,
world-space mask. The color, normal, and roughness channels use the same
coordinates and weights. Sample derivatives select mips independently of
the mask. Fades based on metres per screen pixel suppress tiny normal detail
as it falls below pixel scale. The calm water uses separate rotated ripple
gradients to reduce the visible periodic grid from crossing waves and caustic
ridges.

For a shared terrain material, use three separate scales.

| Scale | Data | Reuse and verification |
| --- | --- | --- |
| 2–100 m | Bedrock height, erosion channels, deposits, slope and drainage | Bake bedrock, sediment and flow together. Keep one continuous beach contour in the render and collision meshes. Give the same masks to terrain shading, shoreline wetting and the scatter system. [Houdini heightfield workflow](https://www.sidefx.com/docs/houdini/model/heightfields) · [Houdini flow fields](https://www.sidefx.com/docs/houdini/heightfields/flowfields.html) |
| 5–200 cm | Fracture planes, ledges, boulders, joints and scree | Use jointed geometry for visible silhouettes and surface contact. Maintain rock bedding across adjacent pieces. Measure screen-space cluster error and geometry residency. [UE Nanite technical details](https://dev.epicgames.com/documentation/unreal-engine/nanite-technical-details) |
| 1 mm–10 cm | Mineral grain, flaking, contact darkening and roughness | Bake correlated albedo, relief normals, cavity and roughness. Project steep faces in metre-scaled world coordinates. Start with the existing 512² maps, then profile 1K hero materials only where close shots benefit. Cache the coarse terrain masks and evaluate fine variation near the viewer. [UE runtime virtual textures](https://dev.epicgames.com/documentation/unreal-engine/runtime-virtual-texturing-in-unreal-engine) |

Use a common weight for each material sample,
`w = smoothstep(0.28, 0.72, 0.4 × coarse_noise + 0.6 × warped_noise)`.
At grazing angles, keep projection derivatives tied to each texture sample.
For a future world-space triplanar pass, normalize `abs(N)^4` to blend
the three axes and transform each mapped normal to a common frame before
combining. Keep roughness or normal variance in the coarser mips so a distant
rock keeps plausible highlights as its pores become smaller than a pixel.
Profile the second texture read and test a single cached material page for
the distant terrain where the difference is subpixel.

Review the same rock, trail, bank and forest from about **3, 15 and 60 m** at
the same camera height and exposure, then move the camera across the view.
Check for repeated bands, UV elongation, shimmer and broadening in highlights.
Use material debug views or single-pass captures to isolate color, normals,
roughness and shadows before tuning them. Compare GPU pass time, resident
texture bytes, and cluster memory alongside the screenshots.

## Waterfall reference study

Fernbank's FluidFlux rock references include two Ground Reveal rocks
and a River Rock, with 13,536, 10,589 and 2,038 triangles in the mounted
meshes. Fernbank places the larger stones at the crest, cliff edges and
pool margins, with separate spray sources at ledge hits and the pool.
The carved-pool experiment and gray shelf material were rolled back after
the side-by-side review. Oxide uses the approved darker rock silhouettes,
original pool contours and Neptune cascade. Houdini's hydraulic erosion
remains a reference for future drainage masks. [Fernbank waterfall placement](../../../crates/foreplay-player/src/hyper_draw.rs) ·
[Houdini HeightField Erode](https://www.sidefx.com/docs/houdini/nodes/sop/heightfield_erode-.html)

Foreplay has cluster hierarchies, virtual streaming and a GPU frame graph
in the renderer. The Oxide pool currently draws its regular indexed meshes.
Moving these assets into the streamed geometry path requires verifying the
same silhouettes and water depth occlusion at different camera distances.
Neptune's ballistic sheets, spray volume and impact foam cover the
waterfall VFX in the current path. [Foreplay cluster renderer](../../../crates/foreplay-render/src/nanite_cluster_gpu.rs) ·
[Epic Nanite geometry](https://dev.epicgames.com/documentation/unreal-engine/nanite-technical-details) ·
[Epic Niagara Fluids](https://dev.epicgames.com/documentation/unreal-engine/niagara-fluids-in-unreal-engine)

## Proposed object-space material and lighting bake

Use the Timber Camp outcrop and the cabin doorway as the first fixtures.
The outcrop should read as a single block of weathered stone at walking
distance. Use one object-space field for bedding and major fractures, with
sparse joints that taper or end where the rock changes. Keep triplanar
sampling for fine grain. Fit Matsynth against the scan for broad mineral
patches, joint length, termination and closed-loop frequency as well as the
existing width and spectral metrics. Compare held-out scans and seeds under
overcast and grazing light before promoting a fit. Keep the heavy fractures
as a selectable look. Let AI propose bounded parameter sets and rank the
resulting deterministic renders. Record the winning preset, seed and material
revision so the art team can reproduce and edit a fit.
[Matsynth PR 1](https://github.com/xirtus/Matsynth/pull/1)

Derive convex-edge distance, concavity and material exposure from the actual
mesh at a few physical radii. Use those fields to drive chipped edges, moss
and dirt masks, and changes in material roughness. Matsynth supplies intrinsic
color, normal, roughness and height. The same object fields should stay in
place across its LODs. [Existing rock vertex attributes](../../../crates/foreplay-player/src/oxide_mst_view/threadline_art.rs)

Bake local sky visibility and a bent normal into object-space mesh or texture
data. Reuse the offline lightmapper's geometry traversal and hemisphere
sampling. Start with scalar visibility and a direction. If that loses too
much under a changing sky, store four low-order coefficients of cosine-weighted
visibility, `T_k(x) = ∫ V(x, ω) max(0, n·ω) Y_k(ω) dω`. The shader can then
evaluate `Σ L_k T_k` with the current sky, rotating the coefficients with rigid
instances and applying the result once to diffuse environment light. Cache by
mesh, bake settings and baked scale. Runtime shadow maps still handle direct
light and moving occluders. [Foreplay lightmapper](../../../crates/foreplay-render/src/lightmapper_bake.rs) ·
[Bent normals](https://dev.epicgames.com/documentation/unreal-engine/bent-normal-maps-in-unreal-engine) ·
[Precomputed radiance transfer](https://www.microsoft.com/en-us/research/publication/precomputed-radiance-transfer-real-time-rendering-dynamic-low-frequency-lighting-environments/)

Capture the current PBR and the bake with identical cameras and exposure
under overcast, raking sun and a moving torch. Use an offline lit reference
to check darkness in the doorway corner and openness around the boulder
silhouette. Inspect the rock from walking distance and across LOD transitions.
Record bake time, asset bytes and p95 GPU frame time on the same machine before
extending the approach to the cave and other static assets.

