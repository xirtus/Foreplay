# A geometric architecture for Flora

The most useful change is to give each leaf one botanical coordinate system. It should explain the leaf's shape, connect every large vein to the margin, identify where the blade is thickest, and put the wind hinge at the petiole. Use the same surface for the close mesh, material bake, shadow coverage and canopy bake. A scanned sample can fit the parameters of this surface. A procedural sample can draw the same parameters from species-specific distributions.

## Baselines

| System | Current implementation | Next capability |
| --- | --- | --- |
| Structure | `grow` uses space colonization, tropisms and an area-based radius rule for broadleaf trees. `hornbeam` adds smooth tapered sections, staggered lateral shoots and deterministic blade placement. | Preserve growth and attachment IDs. Add a continuous parent chart, branch-order budgets and blended surfaces at exposed forks. |
| Placement | `world` owns forests, terrain placement, colliders and regrowth. | Pass crown light, local terrain and directional wind to growth as explicit inputs. Use the same skeleton for standing and fallen trees. |
| Leaf surface | Rainline shares the dimensional Flora recipe with WorldForge. Longitudinal arch, crosswise cup, twist and serration are already geometric. The generic forest still draws leaf cards. | Fit a persistent midrib and two independent margins, and share a reusable set of indexed 3D leaf variants. |
| Light and motion | `env` and `dynamics` track environment and response. Rainline moves wood, petioles and blades with a shared displacement field. Its hornbeam material evaluates veins, bark and transmission in WGSL. | Derive deformation from grafted branch frames. Use measured optical thickness and continuous anatomical features for appearance. |
| Raster and ray coverage | `render` uses GPU visibility and baked impostors. `omm` already bakes software microtriangle states for quads and grids; `splat` has relightable foliage and far aggregates. | Keep the same coverage policy across views, shadow maps and bakes. Assign OMMs to residual opacity near actual boundaries and holes. Bake real curled clusters for distance. |

The standalone `xirtus/flora` checkout is the MPL-2.0 forest library extracted from Foreplay snapshot `c18325e7634e2b2e29b80c6b9d9a092176c04574`. Standalone revision `47ee78b66a26d0560259c1c56ca7c1c4f4d26a88` passed 17 library tests and one shader test. On Apple M5 its seed-1 gallery rendered six views of 72,000 trees and 42,000 understory instances. It uploaded 30 archetypes, 1,290,459 leaf records and 2,095,034 bark triangles. The impostor startup bake took 265.8 ms in this run. The newer hornbeam lives in the Foreplay workspace and uses a versioned `foreplay-ir` recipe. Establish two independent baselines until the leaf kit has a library-native configuration and a consuming adapter for the IR recipe.

Rainline's current hornbeam has 7,712 shoots and 62,889 blades. Metal counted 374,313 projected foliage pixels for the hornbeam and 347,103 for the beech at the fixed 1440 × 900 crown camera, using the same cutout function as rendering. The hero uses 2,605,004 triangles including local roots, up from 560,514 before this pass. Selective tessellation removed 846,840 triangles from the first denser prototype and retained 99.8% of its projected foliage at that camera. This provides the geometry baseline for the shared leaf kit.

## Fit the leaf in intrinsic coordinates

Define `s ∈ [0,1]` as normalized arc length along the blade midrib, beginning at the blade insertion. Define `η ∈ [-1,1]` as signed distance across the blade, relative to the local half-width on that side. Keep these separate from source atlas UVs. A tightly cropped raster or a remesh can change the atlas coordinates without changing the location of a vein, stalk or hinge.

For a blade of length `L`, evaluate a 3D midrib `C(s)` of that arc length with an untwisted transported frame `(T, B, N)`. Let `x(s,η) = η · w_side(s)`, using independent left and right half-width profiles in metres. One practical surface is

```text
X(s,η) = C(s) + Bτ(s) · x(s,η) + Nτ(s) · h(s,η)
h(s,η) = a(s) · x(s,η)² / w_ref + h_vein(s,η) + h_residual(s,η)
```

`Bτ` and `Nτ` are the cross-blade frame rolled by measured twist `τ(s)`. The profile `a(s)` sets the smooth cup or saddle, and `w_ref` gives the quadratic term units of metres. Evaluate broad surface normals with the normalized cross product of the two partial derivatives. Use interior limits at the collapsed tip and insertion. Keep high-frequency teeth out of the broad normal field. Reserve residual displacement for fine, band-limited relief in a field whose amplitude vanishes at the hinge. Reject foldovers with the signed Jacobian and keep local triangle areas positive under the largest supported deformation.

Fit `C`, the half-widths and the apex from calibrated, registered measurements of several ordinary leaves. An overhead image gives length, width, tooth spacing and major-vein endpoints. A side image or multi-view capture is required to fit the out-of-plane arch and cross-section. Store a median profile plus a few correlated modes of variation, with a held-out set for verification. The compact Bézier approach in Chaurasia and Beardsley's capture paper is a good starting point. [Editable Parametric Dense Foliage From 3D Capture](https://openaccess.thecvf.com/content_ICCV_2017/html/Chaurasia_Editable_Parametric_Dense_ICCV_2017_paper.html)

### Put the veins and teeth on the same graph

For European hornbeam, start with an alternate branching pattern, a strong midrib and paired, pronounced lateral veins. Give each lateral an ordered station on the midrib and a major-tooth endpoint. Space secondary teeth between those endpoints. Keep the observed left/right asymmetry in the knot data. The Rainline recipe already constrains length to 5.2–12.5 cm. Oregon State lists 5–13 cm and typically 12–14 lateral vein pairs, with broader observed variation. Fit the exact counts and tooth spacing from the same specimen set rather than independently picking a texture frequency. [Oregon State hornbeam morphology](https://landscapeplants.oregonstate.edu/plants/carpinus-betulus) · [International Dendrology Society species account](https://www.treesandshrubsonline.org/articles/carpinus/carpinus-betulus/)

Use the primary graph as a constraint for Runions-style tertiary venation. Seed attractors in blade area in square metres, connect nearby sources to the growing graph, and occlude sources close to veins. The open or closed variant controls whether fine branches anastomose. Propagate vein widths over the graph and rasterize distance to the resulting curves. This same distance drives subdued raised midrib relief, minor depressions between strong veins, and lower transmission over thicker tissue. A cellular channel can add texture below the tertiary scale. [Runions et al., leaf venation](https://www.algorithmicbotany.org/papers/venation.sig2005.html)

### Produce two routes to one rest mesh

1. **Parametric leaf.** Sample the two margin curves with curvature- and error-based subdivision. Preserve major teeth, the tip, insertion and midrib stations as constraints. Use cross-blade sections for simple leaves and a constrained Delaunay triangulation for arbitrary outlines. Retain the intrinsic chart on every new vertex.
2. **Opacity-derived leaf.** Threshold the correct source channel and trace interpolated edge crossings with marching squares. Use the bilinear interpolant to resolve ambiguous saddle cells. Keep separate components and holes, simplify with a physical error bound, and build a planar straight-line graph. Constrained triangulation preserves the margin and optional interior midrib constraints. Validate orientation, hole containment and near-degenerate inputs with robust predicates. Attach original atlas UVs before lifting through `X`. Transfer any source vein markings to intrinsic coordinates once.
3. **Variant kit.** Start with 8–16 deterministic shape variants per species. Each stores rest-space vertices and an indexed surface. Instances choose a variant and provide physical length and width, orientation and a stable phase. Cheaper representations use the same leaf chart and preserve measured area. Allocate hero tessellation where the silhouette or curvature exceeds a screen-space error budget.

SideFX Trace exposes image channel and threshold. Remesh controls target tessellation and can preserve boundaries. Use UV Project to study authoring and atlas placement. For the runtime kit, keep vertex coordinates derived from the source image plus the intrinsic chart. Use For-Each and Match Size to study variant workflows and Bend and Attribute Noise to study deformation. Pin the pivot and constrain displacement by the Jacobian check. [SideFX Trace](https://www.sidefx.com/docs/houdini/nodes/sop/trace.html) · [SideFX Remesh](https://www.sidefx.com/docs/houdini/nodes/sop/remesh.html) · [SideFX UV Project](https://www.sidefx.com/docs/houdini/nodes/sop/uvproject.html) · [SideFX For-Each](https://www.sidefx.com/docs/houdini/model/looping.html) · [SideFX Match Size](https://www.sidefx.com/docs/houdini/nodes/sop/matchsize.html) · [SideFX Bend](https://www.sidefx.com/docs/houdini/nodes/sop/bend.html) · [SideFX Attribute Noise](https://www.sidefx.com/docs/houdini/nodes/sop/attribnoise.html) · [Shewchuk, Triangle](https://people.eecs.berkeley.edu/~jrs/papers/triangle.pdf)

## Model wood as a hierarchy of continuous curves

Give each limb a stable parent socket with normalized arc length, radial angle and a rest frame. Keep the named scaffold and larger nearly vertical axes under apical control. Use existing space colonization for local crown occupancy and a light-weighted budget to decide which lateral buds develop. Evaluate direction from the incoming tangent, branch-order insertion ranges, local light and gravity. Curvature should build gradually along a branch. Small variations belong in the growth angles, internode lengths and bending stiffness of individual shoots. A single noise frequency on a cylinder cannot supply that anatomy. [Runions et al., space colonization](https://diglib.eg.org/items/b5d756ee-0ab3-436e-a5cb-617d50df78fb) · [Pałubicki et al., self-organizing trees](https://algorithmicbotany.org/papers/selforg.sig2009.small.pdf) · [SideFX Branch Generator](https://www.sidefx.com/docs/houdini/nodes/sop/labs--tree_branch_generator-1.2.html)

Sweep an age-dependent, subtly noncircular cross-section along the curve. Use rotation-minimizing transport on the parent and child. Resolve the initial child frame at the actual socket before transporting along the child. Derive fork radius from a branch-order-dependent pipe rule `r_parent^q = Σ r_child^q + r_reserve^q`, with bounded taper and a configurable exponent fitted to photographs or measured diameters. Give supported branch ends a tip or bud and give young shoots, mature bark and scars distinct material profiles. Use curvature and local radius to set ring spacing. [Hanson and Ma, curve framing](https://scholarworks.iu.edu/dspace/items/39fbe931-c2c8-43a1-9c9d-a207b92d551e) · [Eloy, taper and wind-induced stresses](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.107.258101) · [SideFX Curve](https://www.sidefx.com/docs/houdini/nodes/sop/curve.html)

At camera-visible forks, start with Bloomenthal's trimmed-ring saddle for an ordinary three-way branch. For crowded forks, blend an approximate swept-distance field within a bounded collar volume, extract a patch, and stitch to explicit ring boundaries on the incident limbs. Preserve ring correspondence, shared normals and a continuous bark chart across the transition. Keep the remainder of each limb as a swept surface. [Bloomenthal, Modeling the Mighty Maple](https://courses.cs.duke.edu/cps124/fall01/resources/p305-bloomenthal.pdf) · [Ji et al., B-Mesh](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1467-8659.2010.01805.x) · [SideFX VDB Combine](https://www.sidefx.com/docs/houdini/nodes/sop/vdbcombine.html)

For motion, solve branch transforms once in parent order and publish a small set of transforms or amplitudes. Use stiffness informed by the beam relation `EI`, with `I = πr⁴/4` for a circle. Approximate higher-order branches by damped modes with shared phase at the attachment. Reserve full bending and twist energies for offline shape fitting or a close-range comparison. Bark, petioles and leaf bases sample the same deformed socket. Add lamina flutter beyond the hinge. [SideFX KineFX skeletons](https://www.sidefx.com/docs/houdini/character/kinefx/skeletons.html) · [Bergou et al., Discrete Elastic Rods](https://www.cs.columbia.edu/cg/rods/index.html) · [Habel et al., Physically Guided Animation of Trees](https://diglib.eg.org/items/e54ecbf5-83fe-4f87-8168-a2a23eb855b0)

## Synthesize the material and coverage from geometry

Bake reusable pigment, thickness and relief maps in the intrinsic chart. Use the same vein graph for normal derivatives and thickness, with a pigment profile driven by `env` for seasonal variation. Fit low-frequency pigment to representative specimens. Evaluate roughness, opacity and directional transmission separately. A first model for absorption is `T(λ) = exp(-σ_a(λ) · d)`, with thickness `d` driven by the blade and connected vein widths. Keep the procedural channels compact by sharing a texture layer or algorithm across related variants. Evaluate front and back albedo under direct light, backlight and diffuse sky. [SideFX Simple Leaf](https://www.sidefx.com/docs/houdini/nodes/sop/labs--tree_simple_leaf.html) · [Habel et al., Physically Based Real-Time Translucency for Leaves](https://diglib.eg.org/items/e7e2b825-64f0-4059-adf9-1ad4a2f089aa)

Use a metric circumferential/longitudinal chart for bark relief. Blend growth bands, bark furrows, small lenticels and lichen at their own scales. Transport the chart along the branch and across the junction. Bake or analytically differentiate height to produce normal detail. SideFX Project Elderwood demonstrates Copernicus as a production tool and Natsura for live foliage. Its creator describes processing scanned terrain textures in COPs. For projection bakes, SideFX Labs Maps Baker provides cage and normal-projection controls. [SideFX Project Elderwood](https://www.sidefx.com/learn-main-menu/tech-demos/project-elderwood/) · [Elderwood creator breakdown](https://b00merang.artstation.com/projects/V2mdYN?album_id=1175044) · [SideFX Maps Baker](https://www.sidefx.com/docs/houdini/nodes/sop/labs--maps_baker-5.0.html)

Generate tight geometry for hero blades. Where residual opacity survives near a hole or boundary, use per-primitive UVs and a micromap table keyed by triangle ID. The existing `LeafQuadOmmGpu` representation assumes two triangles per card. Fully opaque triangles take an opaque path. Expand support conservatively using the reconstruction filter and relevant mips so an OMM never hides valid coverage. For Far, bake several directions of each curled cluster with coverage, depth, normals, pigment and transmission. Use `splat` to carry integrated coverage and a stable transition. Track projected area, gaps and shadow energy under rotation. Reuse the geometry nesting idea from the real-time GPU tree paper through existing wgpu compute and indirect submission. [Kuth et al., Real-Time GPU Tree Generation](https://diglib.eg.org/server/api/core/bitstreams/805e2ac3-279f-42e4-a070-a934c35739c5/content)

## Reference provenance

Houdini repositories informed the design. The new Rainline meshes and shaders are generated in Rust and WGSL using existing Flora interfaces. Record any future imported asset, source file or dependency separately with its exact revision and license.

| Reference | Audited revision and content |
| --- | --- |
| SideFX Labs | `ef4a78dc21ed01591f53cf968a693725f54e8d49`. Expanded Tree Controller, Trunk, Branch and Leaf tool directories. BSD-style source-notice and endorsement terms. [License file](https://github.com/sideeffects/SideFXLabs/blob/ef4a78dc21ed01591f53cf968a693725f54e8d49/LICENSE.md) |
| JZTREES | `8c1b013bf701e946cb49558a5888919bc0f9cd7e`. Trunk, branch, leaf, skeleton and wind tools distributed as Houdini digital assets and scenes. LGPLv3 license. [Source tree](https://github.com/joshuazt/JZTREES/tree/8c1b013bf701e946cb49558a5888919bc0f9cd7e) · [License file](https://github.com/joshuazt/JZTREES/blob/8c1b013bf701e946cb49558a5888919bc0f9cd7e/LICENSE.txt) |
| treegen | `e276446f18602c4ba26c4a2dd396e5ec6b16cd6e`. Dissertation materials and separate VEX files. BSD-2-Clause license. [Report and source](https://github.com/demiaster/treegen/tree/e276446f18602c4ba26c4a2dd396e5ec6b16cd6e/report) |

## Rainline hornbeam implementation

### Reference shapes

The four profile tables are new numeric measurements from pressed hornbeam specimen **MW0312069**, collected near Babtai, Lithuania, by Petrov on 17 July 1957. Source image courtesy of the Moscow Digital Herbarium, Moscow State University, edited by A. P. Seregin, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Use the specimen's ruler and the original 3663 × 5261 scan. No image data is required at runtime. [Specimen record and full-resolution scan](https://plant.depo.msu.ru/open/public/en/item/MW0312069)

| Blade on sheet | Measured length | Measured width-to-length ratio |
| --- | ---: | ---: |
| Upper upright | 99.8 mm | 0.490 |
| Upper-right lateral | 90.6 mm | 0.451 |
| Left-spreading | 77.2 mm | 0.539 |
| Lower intact blade | 61.0 mm | 0.523 |

The blade bases and tips were marked in a 1700 px-high registration view. Perpendicular profiles were sampled around seven interior stations, with a median over nearby rows to reduce individual tooth and scan noise. Missing or occluded widths were interpolated. Vein origin, apex ranges and lateral rise were estimated from the visible veins in the registered scans. The shared chart drives the mesh profile, periodic tooth placement, vane corrugation and the Rainline shading and shadow cutouts. The scans document flattened specimens. Cup, twist and droop are 3D reconstructions within the recipe, with seeded variation. Testing true depth reconstruction calls for a calibrated fresh or multi-view specimen.

Each blade carries a petiole pivot and cross-blade bending axis. The stem and branch share a continuous wind field. The blade flex adds a rotation about the petiole, with flex easing toward the tip and increasing farther from the midrib. Secondary veins limit local extra flutter. The shadow and camera passes evaluate the same position deformation. This is a directional elastic approximation of the blade. It requires no individual collision body per leaf.

### Procedural branch review

The Rainline skin uses shared ring indices through the stems and welded forks. The hull is computed on the actual sleeve openings using Parry 0.31.1, an Apache-2.0 dependency already in Foreplay's lockfile. Flora removes the supporting cap faces and shapes a shallow saddle at larger forks using shared midpoint vertices and radial displacement into the hull. Color and bark relief use continuous coordinates at the ring boundaries. The large limb skin and ordinary shoots share this topology. Existing area-based scaffold radii, seeded diameters and transported shoot frames drive the sections.

Gemini's repository list provided cross-checks. The C++ implementation by dsforza96 combines space colonization and rotation-minimizing frames. The Python implementation by Ignacio Blancas documents smooth individual spline spans. ProcTree demonstrates explicit bark UV seam handling. The zenv example supports obstacle-aware root routing, and the Natsura tutorial shows staged branches, light and proximity fields and rigged cluster instances. These references guide design. The Rainline rig uses its own geometry and motion code. [tree-gen](https://github.com/dsforza96/tree-gen) · [SpaceColonizationTreeGeneration](https://github.com/iblancas/SpaceColonizationTreeGeneration) · [ProcTree](https://github.com/jarikomppa/proctree) · [zenv pathfinding](https://corvaeoboro.github.io/zenv/hip/z_PLANTS_TREE_PATHFIND.html) · [SideFX Natsura tutorial](https://www.sidefx.com/tutorials/procedural-trees-with-natsura-tsukuda/)

Verification distinguishes indexed closure from extra intersections between incident tubes. An ordinary three-way fork passed the strict nonadjacent crossing test after the physical hull replaced the proxy mapping. At that stage the near-parallel and closely spaced fixtures each had 32 crossings along their sleeves. Reserving growth space upstream eliminated those crossings in both fixtures. The new regression checks all three configurations.

The same Rainline hero has 7,074 indexed fork junctions and 62,889 blades. Its close mesh with both saved macro viewpoints enabled went from 2,605,004 to 1,450,266 triangles, a 44.3% reduction. Every edge of the indexed wood skin had two opposite uses. The Metal foliage mask grew from 374,313 to 382,359 pixels in the saved crown view, 2.1% above the previous hornbeam and 10.2% above the scanned beech in that camera. The lower triangle count comes mostly from using three cross sections on the ordinary blades and concentrating extra surface detail around close-up viewpoints.

### Growth clearance, bark grain and motion

SideFX Labs treats branch proximity, angle tolerance and detangling as growth controls. Flora now reserves a radius-dependent departure range for sibling limbs in descending order of girth. The thinner limb rotates with its downstream growth, and an extremely short span between two forks is lengthened toward the continuation before the twigs are planted. New buds reserve angular space against existing wood and against other buds. Lateral sprouts leave room around neighboring sockets and the parent shoot's bend. The indexed mesher still handles each collar on physical rings. [SideFX Tree Branch Generator](https://www.sidefx.com/docs/houdini/nodes/sop/labs--tree_branch_generator-1.2.html)

Real branch collars build where growth from the parent and side branch overlaps. The hornbeam's mature bark is smooth to fluted and slate-gray, and its fine shoots are reddish-brown with lighter lenticels. The Rainline material follows transported grain directions and applies separate fiber, lenticel and collar relief at metric scales. Grain evaluates in rest coordinates so that gusts carry the markings with the branch. [Colorado State University Extension](https://extension.colostate.edu/resource/pruning-cuts/) · [Morton Arboretum hornbeam account](https://mortonarb.org/plant-and-protect/trees-and-plants/european-hornbeam/) · [Virginia Tech dendrology](https://dendro.cnre.vt.edu/dendrology/carddetail.cfm?ID=942)

The wind study uses the original pinned Rainline macro camera with a continuous gust through the branch, petiole and blade insertion. Relative flex rises along the blade and is greater near the margins. The Apple M5 Metal capture rendered 120 frames at 24 fps. It used 1,484,590 hero triangles, 7,712 shoots, 62,812 blades and 7,076 welded forks. The triangle count is 2.4% above the previous 1,450,266-triangle pass. The capture receipt records the locked pose, timing and frame-change measurements.

The hierarchical wind pass uses the same growth knots as the welded wood. Flora evaluates the poses once per frame, in parent order. Each limb inherits its parent's moving attachment, then adds curvature over the span. Its local response uses the fourth-power relationship between radius and bending stiffness, with a bounded compliance for fine twigs. Long scaffold limbs build up less curvature than short terminal shoots, even when the scaffold thins toward the crown. Gusts reach distant sockets with a path-length delay. The shared knot transform keeps collars closed. A leaf and its petiole use the same blend along their supporting wood and the blade adds its own flex about the moving petiole. Rainline applies one transform palette to color, depth and shadows. This changes skinning data and preserves the existing mesh tessellation.

The pinned native close-up used 22,771 wind joints and the same 1,484,590 hero triangles. Over five seconds, root pivot displacement was 0 mm. Limbs with a radius of at least 60 mm reached 6.214 mm of displacement, and twigs with a radius of at most 4 mm reached 124.680 mm. The Metal capture ran at 1152 × 720 and 24 fps.

## Proposed buffer contracts

Keep versioned CPU recipes as the authoring source. Pack these derived GPU records separately. Each field below occupies 16 bytes and uses the same member order as WGSL `vec4`; test sizes, offsets and storage-buffer array stride before shader use.

```rust
#[repr(C, align(16))]
struct LeafVariantMesh {
    vertex_index_ranges: [u32; 4], // vertex start/count, index start/count
    material_coverage: [u32; 4],   // material, OMM start/count, flags
    rest_bounds_m: [f32; 4],       // blade length, width, radial bound, stalk length
}

#[repr(C, align(16))]
struct BranchNodeAttributes {
    hierarchy: [u32; 4],           // parent or u32::MAX, span start/count, branch order
    socket: [f32; 4],              // parent arc fraction, azimuth, radius m, rest length m
    start_frame_xyzw: [f32; 4],    // rotation from parent transport frame
    mechanics: [f32; 4],           // bending stiffness, twist stiffness, damping, response phase
}

#[repr(C, align(16))]
struct ProceduralLeafPbr {
    pigment_front: [f32; 4],      // linear RGB + roughness
    pigment_back: [f32; 4],       // linear RGB + roughness
    absorption_thickness: [f32; 4], // RGB absorption coefficients per m + blade thickness m
    channels: [u32; 4],           // pigment, differential height, thickness, coverage layers
}
```

Store positions, packed normals, atlas UVs and packed intrinsic coordinates in the vertex pool. Store branch-local transforms, variant selection and physical scale in the instance pool. Invalid optional texture layers use `u32::MAX`. Persist reference photos, fit residuals and source/license identifiers as authoring data rather than baking scene-scale textures into the game.

## Implementation and verification order

1. **Leaf fitting and coverage.** Add a small, permitted hornbeam specimen set with metric references. Fit one leaf chart and vein graph. Prove that geometry, atlas UVs, procedural veins and petiole agree on the same points. Test a raster-derived leaf with a hole and a parametric compound serration. Compare silhouettes from both sides and at a grazing angle. Record millimetre-level margin error, held-out surface error, albedo bytes and transparent fragment ratio.
2. **Forks and growth.** Promote the shoot attachment to a persistent arc station and local frame. Prototype one stitched three-way fork at the Rainline macro angle. Measure radius continuity, visible seams, socket gaps over time and curvature distribution. Check across several seeds before mixing new growth weights into the hero recipe.
3. **Bakes and transport.** Wire the sealed leaf kit to shadow batches, software OMM and branch-driven animation. Compare front/back transmission clamps, normal roughness response and instance memory. Produce multidirectional canopy bakes from the same deformed geometry and compare coverage and shadow attenuation across the LOD transition.
4. **Benchmark.** For the standalone baseline run `cargo test --locked` and `cargo run --release --locked --example gallery -- OUTPUT 1`. In Foreplay run Flora, WorldForge and Rainline tests and capture the same Rainline trunk, crown and reference macro cameras. Log generated triangles, vertex/index bytes, runtime texture/cache bytes, OMM alpha-fetch savings, maximum area drift with LOD, and native frame-time median/p95 with device and resolution. The Rainline crown comparison already has an isolated opacity-aware leaf-pixel metric at a fixed camera. This checks screen coverage from that view. A multi-angle held-out set is required to claim silhouette equivalence.

Use silhouette intersection-over-union, millimetre errors in the margin and vein-to-tooth endpoints, and out-of-plane residuals on held-out leaves. For hero forks, require watertight welded topology, consistent winding and a preserved leaf-to-petiole joint throughout the wind range. For canopy LOD, start with an acceptance target of at most five percentage points of projected foliage coverage change across transitions. Measure the canopy and its shadows at 2, 10, 30 and 80 m, with fixed seeds and exposure. Calibrate the targets once the reference measurements exist. [Štava et al., Inverse Procedural Modelling of Trees](https://graphics.uni-konstanz.de/publikationen/Stava2014InverseProceduralModelling/Stava2014InverseProceduralModelling.pdf)
