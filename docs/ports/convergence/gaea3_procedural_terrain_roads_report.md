# Gaea 3.0-Class Procedural Terrain, Roads & Roadside Ecosystems in `fp-engine`

**Track:** Track X (Convergence) & Track F (Fernbank) — Pure-Rust GPU-First World Synthesis  
**Target Crates:** `foreplay-terrain` (new, `MPL-2.0` runtime/compute core) + `foreplay-editor` (`GPL-3.0-only` node graph & live viewport) + integration with `foreplay-core`, `foreplay-render`, `foreplay-physics`  
**Date:** 2026-12-17

---

## 1. Executive Summary: Beating the Gaea 3.0 + Unreal Engine Pipeline

Gaea 3.0 represents the state of the art in offline procedural terrain authoring (non-destructive road grading, meandering S-Rivers with oxbow paleochannels, 2.7D triplanar/fracture cliffs, dunes/glaciation, per-node resolution DAGs, and PCG scatter export). However, the **Gaea → Unreal Engine 5** workflow still carries structural bloat:

| Bottleneck | Gaea 3.0 + UE5 Workflow | Foreplay (`fp-engine`) Advantage |
| :--- | :--- | :--- |
| **Content Weight** | Exports multi-GB 8K 16-bit heightmaps, 8–16 mask textures, static Nanite cliff meshes, and baked PCG point clouds. | **Parametric Seed-Tree + Live GPU DAG**: store the node graph + road/river splines (~10–50 KB), synthesize tiles on-the-fly in `wgpu` compute shaders. |
| **Round-Tripping** | Editing a road or mountain in Gaea requires re-baking, re-exporting, re-importing into UE5, and re-running PCG/NavMesh. | **Single Source of Truth (`foreplay-ir`)**: edit a spline or mountain node in-engine; dirty tiles re-evaluate in <16 ms on GPU and immediately update `rapier3d`, `gpu_foliage_cull`, `clustered_decals`, and `surface_water`. |
| **Overhangs & Cliffs** | Requires exporting separate static cliff meshes and hand-blending seams into the Landscape actor. | **Hybrid 2.5D + Local 2.7D Surface-Nets Meshlets**: heightfield everywhere + automatic sparse SDF cliff/overhang skirts (`sdf_caves.rs` → `nanite_cluster_gpu.rs`) stitched into CDLOD terrain. |
| **Roadside Ecology** | Requires separate Landscape splines, hand-tuned PCG subgraphs, and manual decal passes to hide hard seams. | **Unified Roadside Field (`RGBA16F` per chunk)**: one spline-SDF pass drives cut/fill grading, RainGame-class drainage ditches, 6-zone roadside flora, retaining walls, and procedural wear decals simultaneously. |
| **Licensing Boundary** | Proprietary Gaea ($99+) + UE5 royalties. | **`foreplay-terrain` (`MPL-2.0`)** runtime/compute crate (zero GPL deps) + **`foreplay-editor` (`GPL-3.0-only`)** graph UI & 8K walkthrough viewport. |

### Reuse-First Integration Map (Existing `fp-engine` Modules)
Per `docs/ports/convergence/README.md`, **do not duplicate** systems Foreplay already has—plug `foreplay-terrain` directly into them:
- **PCG & Biomes:** `foreplay-core::pcg_graph` (spline corridors, Poisson pruning), `foreplay-core::pcg_biome_assemblies` (`ProceduralRiverGenerator`, `PcgWaterRiverSampler`, `BiomeTaxonomyResolver`, `NaniteAssemblyCatalog`), `foreplay-core::biome_patch`, `foreplay-core::seed_tree_pcg`, `foreplay-core::rea_living_ecosystems`.
- **2.7D / 3D Meshing:** `foreplay-core::sdf_caves` (Surface Nets / dual-contouring chunk mesher + budgeted scheduler).
- **Water & Surface Wetness:** `foreplay-core::surface_water` (RainGame `fillBasins` drainage + wetness), `foreplay-render::fluid_flux_gpu`, `foreplay-render::ifft_ocean`, `foreplay-render::weather_surface`.
- **Rendering & Culling:** `foreplay-render::visbuf_pipeline`, `foreplay-render::hybrid_visbuf_sdf`, `foreplay-render::nanite_cluster_gpu`, `foreplay-render::gpu_foliage_cull`, `foreplay-render::clustered_decals`, `foreplay-render::zero_copy_viewport`.
- **Walkthrough & Physics:** `foreplay-fps::PerspectiveRig`, `foreplay-core::camera_rig`, `foreplay-physics::destruction_cloth_crush::StormDrainageGrid`, `rapier3d`.

---

## 2. Deep Dive: Procedural Roads & Natural Roadside Environments

A procedural road looks fake in a game engine for two reasons: **(1) geometric violence** (flat ribbons slicing through hills with uniform slopes) and **(2) ecological sterility** (trees stopping at a ruler-straight line with no shoulder, ditch, scree, or edge-effect vegetation). Solving both requires treating a road as a **civil-engineering + ecological corridor** with distinct behaviors on both sides.

### 2.1 Stage 1: Civil-Engineering Auto-Routing (Anisotropic Shortest Path)
Following **Galin et al. (Eurographics 2010)**, roads should not be dumb straight lines draped over noise. Given start/end waypoints (or city/POI nodes from `seed_tree_pcg`), route over a coarse terrain grid using weighted anisotropic A* / Fast Marching where edge traversal cost from cell $a \to b$ is:

$$C(a \to b) = L_{ab} \cdot \left(1 + w_s \cdot \max\left(0, \frac{|s_{ab}| - s_{\text{ideal}}}{s_{\max} - s_{\text{ideal}}}\right)^2 + w_w \cdot \text{Water}(b) + w_f \cdot \text{Forest}(b) + w_r \cdot \text{RockHardness}(b)\right)$$

- **Hard Grade Limit ($s_{\max}$):** Typically $8\%\text{--}12\%$ for paved highways, $15\%\text{--}18\%$ for dirt mountain tracks. When direct ascent exceeds $s_{\max}$, the anisotropic cost naturally generates **hairpin switchbacks** hugging contour lines.
- **Structure Triggers:** If the minimum-cost path crosses water or a chasm where fill height $\Delta h_{\text{fill}} > H_{\text{bridge}}$ (e.g., $6\text{ m}$), emit a **Bridge Span** tag instead of an earthen dam. If cut depth $\Delta h_{\text{cut}} > H_{\text{tunnel}}$ (e.g., $14\text{ m}$) through hard bedrock, emit a **Tunnel Portal** tag that feeds directly into `foreplay-core::sdf_caves`!
- **Clothoid / Cubic-Hermite Smoothing:** Fit a $C^2$ spline with curvature $\kappa(s)$ so vehicles experience smooth steering transitions and automatic **superelevation (banking)** $\theta(s) = \text{clamp}(k_{\text{bank}} \cdot \kappa(s), -\theta_{\max}, \theta_{\max})$.

### 2.2 Stage 2: Exact Cut-and-Fill Grading Math (With Upstream Refitting)
To match Gaea 3.0's non-destructive refitting when upstream mountains are warped:
1. **Store the road as a 2D planform spline $(x(s), z(s))$** plus optional elevation pins.
2. **Vertical Profile Pass (Lazy Re-Projection):** Sample the upstream terrain height $H_0(x(s), z(s))$ along arc-length $s$, then apply a **curvature-constrained vertical low-pass filter** (clamping vertical grade $|y'(s)| \le s_{\max}$ and vertical curvature $|y''(s)| \le \kappa_{v,\max}$ via iterative projection or 1D Savitzky-Golay + slope clamp). This produces the smooth roadbed elevation $y_{\text{road}}(s)$ automatically every time upstream terrain changes.
3. **Asymmetric Cross-Section Profile:** For any terrain point $p = (x, z)$, find its closest point $s^*$ on the road spline, signed lateral distance $d$ (negative = left, positive = right), and roadbed height $y_{\text{road}}(s^*)$ + banking offset $d \cdot \tan\theta(s^*)$. Define the **cross-section elevation offset** $\Delta y_{\text{xs}}(|d|)$:
   - **Roadway ($|d| \le w_r$):** Parabolic crown (camber) $\Delta y_{\text{xs}} = c_{\text{crown}} \cdot (1 - (d/w_r)^2)$ (2–3% slope from centerline to curb so rainwater drains into gutters, matching `raingame/pavement.js`).
   - **Shoulder / Verge ($w_r < |d| \le w_s$):** Gentle outward slope ($4\%\text{--}6\%$) with subtle wheel-edge drop-off.
   - **Drainage Ditch / Swale ($w_s < |d| \le w_d$):** Smooth U/V-shaped trough lowered by $0.25\text{--}0.60\text{ m}$ (only carved on the **cut side** or flat ground; omitted on steep fill embankments where water runs straight down-slope!).
4. **Cut vs. Fill Angle-of-Repose Blending:** Let $\Delta h = H_0(p) - (y_{\text{road}}(s^*) + \Delta y_{\text{xs}})$ at the outer edge of the ditch/shoulder $d_{\text{edge}} = |d| - w_d$:
   - **Cut Side ($\Delta h > 0$, terrain is *above* the road):** Earth is excavated upward at steep rock/soil cut angle $\alpha_{\text{cut}}$ ($45^\circ\text{--}68^\circ$, modulated by geology rock-hardness!). Required horizontal blend width: $W_{\text{cut}} = \frac{\Delta h}{\tan \alpha_{\text{cut}}}$.
   - **Fill Side ($\Delta h < 0$, terrain is *below* the road):** Earth is banked downward at shallower angle of repose $\alpha_{\text{fill}}$ ($28^\circ\text{--}35^\circ$). Required horizontal blend width: $W_{\text{fill}} = \frac{|\Delta h|}{\tan \alpha_{\text{fill}}}$.
   - **Noise-Modulated $C^2$ Blending:** Perturb $d_{\text{edge}}$ with multi-octave domain-warped fBm (`noise_fray * fbm(p)`) scaled by $(d_{\text{edge}} / W)$ so the road surface stays razor-crisp while the outer cut/fill toe blends organically into hillsides. Blend using quintic smoothstep $t = 6u^5 - 15u^4 + 10u^3$ where $u = \text{clamp}(d_{\text{edge}} / W, 0, 1)$.

### 2.3 Stage 3: The 6-Zone Roadside Ecology ("Both Sides of the Road")
Synthesizing lessons from *Ghost Recon Wildlands* (GDC 2017), *Horizon Zero Dawn* (GDC 2017), *Far Cry 5* (GDC 2018), and local `j3games/{raingame, slowroads}`:

| Zone | Lateral Band ($|d|$) | Terrain & Material Behavior | Vegetation / Props / Decals |
| :--- | :--- | :--- | :--- |
| **0. Travelled Way** | $0 \dots w_r$ | Asphalt / cobble / packed dirt; subtle 2–4 cm wheel-rut depressions; parabolic crown. | **RainGame `pavement.js`/`waterfield.js` puddles** in ruts & low spots; `clustered_decals` for tire marks, cracks, tar seams, painted lane lines, fallen leaves. |
| **1. Verge / Shoulder** | $w_r \dots w_s$ | Noise-frayed transition from road material to compacted gravel/dirt; height-lerp blend (gravel fills cracks first). | Zero trees/shrubs; **pioneer crack weeds**, dry grass tufts, loose gravel decals, curb stones (urban) or ragged dirt lip (rural). |
| **2. Drainage Ditch** | $w_s \dots w_d$ | Recessed swale (cut/flat sides); boosts `moisture_mask` and feeds directly into `foreplay-core::surface_water` drainage graph. | **Wetland micro-biome**: reeds, ferns, lush tall grass, muddy silt, stone/concrete **culvert pipes** where terrain flow lines cross the road. |
| **3. Cut Face vs. Fill Bank** | $w_d \dots w_d + W$ | **Cut (uphill):** Steep exposed strata/bedrock (triplanar rock shader) + overhanging sod lip.<br>**Fill (downhill):** Shallower embankment + erosion rills. | **Cut side:** Talus/scree rock aprons at toe, clinging moss/vines, rock-bolts or stone retaining wall if steep.<br>**Fill side:** Guardrails, wooden posts, riprap boulders, stabilizing shrubs. |
| **4. Forest Edge / Ecotone** | $W \dots W + 15\text{ m}$ | Undisturbed terrain, elevated sunlight exposure ("forest edge effect"). | **Dense understory fringe**: bushes, saplings, wildflowers, brambles, low-hanging branches—hiding the abrupt start of tall mature tree trunks. |
| **5. Infrastructure Grammar** | Curvature & arc-length driven | Driven by spline curvature $\kappa(s)$, cut/fill delta $\Delta h$, and biome tag. | Guardrails & chevron warning signs on high-$\kappa$ outer fill bends; utility poles/mileposts at fixed $\Delta s$ on one consistent side; scenic pullouts where $|\Delta h|$ is small. |

### 2.4 Ultra-Lean GPU Data Contract: The Roadside Field Texture
Instead of running slow CPU spline queries for every grass blade, rock, and decal, rasterize the road network into a single **per-chunk `RGBA16F` Roadside Field Texture** on the GPU (via compute shader or analytic spline-BVH evaluation):
- `R`: Signed distance $d$ to nearest road centerline (meters; sign = left/right side).
- `G`: Cut/Fill delta $\Delta h = H_{\text{orig}} - H_{\text{graded}}$ (positive = cut face, negative = fill bank, 0 = undisturbed).
- `B`: Roadside moisture & runoff accumulation (ditch water + RainGame basin depth).
- `A`: Packed material/zone mask + noise-frayed blend weight (0 = road, 0.25 = shoulder, 0.5 = ditch, 0.75 = cut/fill slope, 1.0 = wilderness).

This single 4-channel texture simultaneously drives:
1. **Terrain shading** (splatless triplanar road/shoulder/strata/scree blending in `visbuf_pipeline`),
2. **GPU foliage culling & biome shifting** (`gpu_foliage_cull.rs` reads `R, G, B, A` to suppress trees, spawn ditch reeds, and trigger Zone-4 ecotone shrubs with zero CPU cost),
3. **Procedural decals** (`clustered_decals.rs` stamps gravel fray, skid marks, and drainage grates), and
4. **Vehicle surface physics** (`foreplay-core::world_groundwork::SurfaceMaterialProperties` + `StormDrainageGrid` hydroplaning).

---

## 3. Gaea 3.0 Feature-by-Feature Blueprint for `foreplay-terrain`

### 3.1 Core DAG & Per-Node Resolution Engine (`foreplay-terrain::graph`)
- **Architecture:** Typed directed acyclic graph (arena-backed, `serde`-serializable into `foreplay-ir`) with **content-addressed Merkle hashing** (`blake3` of node params + upstream hashes + resolution tier).
- **Per-Node Resolution & Lazy Evaluation:** Each node carries a `ResolutionTier` (`256`, `512`, `1K`, `2K`, `4K`, `8K`, or `Inherit`). Interactive dragging of a downstream Road or Colorize node re-evaluates only dirty downstream nodes at preview resolution (`512`–`1K`) in <5 ms, while background tiles or final bakes evaluate at full resolution.
- **Dual Compute Backend:** Every node implements a `wgpu` WGSL compute pass (primary, zero-copy `wgpu::Texture` ping-pong pool) and an optional deterministic `rayon` CPU fallback for headless `foreplay-sim` / `foreplay-verifier` CI tests.

### 3.2 S-Rivers: Meandering, Paleochannels & Oxbow Loops
Upgrade `foreplay-core::pcg_biome_assemblies::ProceduralRiverGenerator` with a two-stage fluvial engine:
1. **Macro Drainage Skeleton (Génevaux et al. / Cordonnier et al.):** Extract a watershed tree from terrain or user-drawn guide splines, computing discharge $Q \propto A^{0.5}$ (drainage area) and hydraulic geometry width $w \propto Q^{0.5}$, depth $D \propto Q^{0.4}$.
2. **Planform Meander & Oxbow Evolution (Howard & Knutson 1984 / `meanderpy`):**
   - Evolve the river centerline over $N$ geological steps where lateral migration rate at station $s$ is driven by a **downstream-weighted integral of upstream curvatures** (capturing flow momentum and phase lag):
     $$R_1(s) = \Omega \cdot R_0(s) + \Gamma \frac{\int_0^\infty R_0(s - \xi) \, e^{-\alpha \xi} \, d\xi}{\int_0^\infty e^{-\alpha \xi} \, d\xi}$$
   - **Neck Cutoffs:** Whenever two non-adjacent spline stations come within $1.5 \times w_{\text{channel}}$, sever the loop! The active river straightens while the severed loop is recorded as an **Oxbow Lake** (stagnant water mask + marsh vegetation) and every historical migration step is accumulated into a **Channel Migration Band (Alluvial Floodplain) Mask**.
   - **Asymmetric River Cross-Section:** Steep **cut-bank** on the outside of bends ($\kappa > 0$), shallow **point-bar** sand/gravel beach on the inside ($\kappa < 0$).
   - **Outputs:** Carved heightfield, `flow_velocity` RG16F map (feeding `fluid_flux_gpu.rs` & UV-scrolled water shaders), `river_mask`, `oxbow_mask`, `alluvial_band_mask`, and `wet_bank_mask`.

### 3.3 2.7D Cliffs, Fracture & Overhangs (Beyond Pin-Art Heightmaps)
A pure 2.5D heightfield stretches vertically on slopes $> 60^\circ$ and cannot represent overhangs, sea arches, or fractured ledges. Foreplay solves this with a **3-tier hybrid**:
1. **Stratified Rock Hardness Stack:** Store a lightweight 1D/3D geological strata function $S(x, y, z) = \text{strata\_lut}(y + \text{fold\_noise}(x, z))$ encoding alternating hard caprock (limestone/basalt) and soft shale. During erosion and cliff fracture, soft layers erode faster, naturally creating **stepped ledges and horizontal cracks**.
2. **GPU Triplanar Vector Displacement:** In `visbuf_pipeline` / `nanite_cluster_gpu`, steep terrain patches (`slope > 50°`) apply 3D **triplanar vector displacement** (offsetting vertices *laterally* along world-space rock cleavage planes, not just along $+Y$), creating craggy ledges and micro-overhangs with zero UV stretching.
3. **Sparse 2.7D Surface-Nets Cliff Skirts:** Where overhang depth exceeds displacement limits (true rock arches, sea cliffs, road tunnels, undercut waterfalls), automatically tag those tiles and extract local 3D SDF meshes using Foreplay's existing **`foreplay-core::sdf_caves`** Surface Nets mesher, feeding them directly into `nanite_cluster_gpu.rs` as seamless meshlet clusters stitched to the surrounding CDLOD heightfield.

### 3.4 Mountains (Imposing vs. Expansive) & Non-Destructive Vector Node
- **Imposing Mode (Hero Peak):** Anisotropic domain-warped ridged multifractal + Voronoi radial spine + tectonic thrust fault uplift centered on a single summit anchor with asymmetric windward/leeward cirques.
- **Expansive Mode (Mountain Range):** Cordonnier et al. (2016) **stream-power uplift-erosion equilibrium**: start from a low-res uplift field (drawn via spline/polygon) and iteratively solve $\frac{\partial h}{\partial t} = U(x,y) - K \cdot A^m \cdot |\nabla h|^n$ on GPU—producing razor-sharp dendritic ridges and interlocking valleys across 100 km² in milliseconds.
- **Non-Destructive Vector Node (Post-Erosion Reshaping):** Represent artist-drawn polygons/splines as a **Differential / Poisson Blending** field rather than overwriting height. Moving a vector outline after erosion solves a fast multi-grid GPU Jacobi/SOR Poisson step that smoothly warps the eroded detail along with the new silhouette—preserving all gullies and strata without re-running erosion.

### 3.5 Dunes & Glaciation Simulations
- **Aeolian Dunes (Paris et al. 2019 *Desertscape Simulation*):**
  - Compute a terrain-conforming 2D wind field $\mathbf{W}(x, y)$ with **lee-side wind-shadowing** (raymarch upwind in 8–16 steps in a compute shader to attenuate wind behind ridges).
  - Run GPU **saltation** (advecting sand packets downwind proportional to $|\mathbf{W}|$) + **thermal avalanche relaxation** enforcing sand's $32^\circ\text{--}34^\circ$ angle of repose.
  - Naturally produces **barchan, transverse, longitudinal, and star dunes** that wrap around roads, rocks, and cliffs!
- **Glaciation (Argudo et al. 2020 & Cordonnier et al. SIGGRAPH 2023):**
  - Coupled ice-thickness $h_{\text{ice}}$ + bedrock $h_{\text{bed}}$ grid solved via the **Shallow Ice Approximation (SIA)** in WGSL compute: ice flux $\mathbf{q} \propto -h_{\text{ice}}^5 |\nabla(h_{\text{bed}} + h_{\text{ice}})|^2 \nabla(h_{\text{bed}} + h_{\text{ice}})$.
  - Bedrock abrasion $\propto |\mathbf{q}|$ carves classic **U-shaped glacial valleys, hanging valleys, cirques, and sharp arêtes**, while outputting `snow_depth`, `glacier_ice`, and `moraine_scree` masks directly into `foreplay-render::weather_surface`.

### 3.6 One-Click Colorize, Biome Masks & Live 8K Walkthrough Viewport
- **Analytical Mask Suite (1 GPU Pass):** Compute slope, plan/profile curvature, horizon-based terrain AO, flow accumulation, sediment/scree deposition, moisture, and solar insolation in a single compute dispatch.
- **Colorize Node:** Map `(altitude, slope, moisture, curvature)` into a compact 2D/3D procedural color/material LUT with instant style presets (Realistic Alpine, Mediterranean/Athenaion, Fernbank Temperate, Arid Desert, Volcanic).
- **Live 8K / 1P Walkthrough:** No separate Unity/external viewer needed—embed the terrain directly in `foreplay-editor`'s `egui_dock` viewport (`zero_copy_viewport.rs`) with a one-click **Drop Player (`PerspectiveRig` + `AerialFlightController`)** button so artists can walk, drive, or fly at eye level across the live GPU-synthesized world at 120+ FPS.

---

## 4. Hardcore Research Library: Repos, Projects, Manuals & Papers to Study

### 4.1 Open-Source Terrain & Node-Graph Repos (Rust, C++, Godot, Three.js)
| Project | Language / Stack | License | What to Study & Harvest (Clean-Room Math) |
| :--- | :--- | :--- | :--- |
| **[LibreTerrain](https://libreterrain.org)** | Rust backend + Godot 4 UI | Open-Source | ~60-node Gaea-style cached DAG architecture in Rust (erosion, landforms, biome/vegetation scatter, non-destructive flow). |
| **[Nerthus](https://github.com)** (Rust) | Pure Rust | Open-Source | Clean-room Rust node-graph engine parsing/evaluating Gaea-style `.terrain` workflows (`ErosionPro`, glaciers, colorize). |
| **[ottolink-dev/Hesiod](https://github.com/ottolink-dev/Hesiod)** & **[HighMap](https://github.com/ottolink-dev/HighMap)** | C++ | GPL-3.0 (study math only!) | Massive library of procedural terrain operators: hydraulic/thermal erosion, ridged/strata/cliff filters, spline blending, river carving, and multi-resolution node graphs. *(Never copy GPL code into `MPL-2.0` crates—reimplement the math clean-room.)* |
| **[Auburn/FastNoise2](https://github.com/Auburn/FastNoise2)** | C++17 SIMD | MIT | SIMD-vectorized node-graph noise evaluation and visual DAG serialization. |
| **[TokisanGames/Terrain3D](https://github.com/TokisanGames/Terrain3D)** | C++ (Godot 4 GDExtension) | MIT | High-performance GPU geometric clipmap / CDLOD terrain rendering, macro-variation anti-tiling, autoshader slope/height blending. |
| **[TheDuckCow/godot-road-generator](https://github.com/TheDuckCow/godot-road-generator)** | GDScript / Godot 4 | MIT | Procedural multi-lane road splines, clean intersection/junction topology, lane graphs, and automatic terrain grading/flattening. |
| **[zsylvester/meanderpy](https://github.com/zsylvester/meanderpy)** | Python (NumPy) | Apache-2.0 | Clean, readable reference implementation of Howard & Knutson's river meandering, lateral migration, neck cutoffs, and oxbow lakes. |
| **[weigert/SimpleHydrology](https://github.com/weigert/SimpleHydrology)** & **[dandrino/terrain-erosion-3-ways](https://github.com/dandrino/terrain-erosion-3-ways)** | C++ / JS / GLSL | MIT | Stream-power river carving before detail; side-by-side comparison of particle vs. shallow-water pipe vs. stream-power erosion. |
| **[CK42BB/procedural-landscapes-threejs](https://github.com/CK42BB/procedural-landscapes-threejs)** | Three.js / WebGPU WGSL | MIT | Real-time WebGPU compute shaders for heightmap generation and hydraulic erosion—directly portable to `wgpu` WGSL! |
| **Local `j3games/raingame`** (`pavement.js`, `wet.js`, `waterfield.js`, `streetrail.js`) | JS / Three.js | Local archive | Priority-flood `fillBasins` road puddle drainage, tire-spray wetness, urban curb/gutter/alley transitions, street-rail integration. |
| **Local `j3games/slowroads` & `j3games/zendrive`** | JS / Three.js | Local archive | Ultra-lightweight infinite procedural scenic road splines, smooth banking/grade clamping, and streaming roadside biomes/foliage. |

### 4.2 Free Unreal Engine / Blueprint Reference Projects
- **UE5 *Electric Dreams* Environment (PCG Sample):** Study its `PCGGraph` spline-exclusion corridors, hierarchical biome assembly (large trees → shrubs → groundcover → pebbles), and roadside forest-edge blending.
- **UE5 Built-in `Landmass` & `Water` Plugins:** Study non-destructive spline/brush heightfield compositing (`Material`-driven falloffs, curl-noise edge fraying, river cross-section velocity maps).
- **UE5 *CitySample* & *Valley of the Ancient*:** Study road-to-terrain skirt stitching, procedural roadside decals, and virtual-geometry cliff/rock kitbashing.

### 4.3 Essential Academic Papers (arXiv, SIGGRAPH, Eurographics, ACM TOG, GDC)
1. **Roads & Cut-and-Fill Grading:**
   - **Galin, Peytavie, Maréchal, Guérin (Eurographics / CGF 2010):** *Procedural Generation of Roads* — Anisotropic shortest-path routing + civil-engineering cut-and-fill terrain deformation + bridge/tunnel generation.
   - **Galin et al. (CGF 2011):** *Authoring Hierarchical Road Networks* — Connecting highways, arterial roads, and dirt tracks cleanly.
   - **GDC 2017 (*Ghost Recon Wildlands* — Ubisoft):** *Procedural World Generation* — Houdini spline SDF masks, procedural roadside wear/gravel decals.
   - **GDC 2017 (*Horizon Zero Dawn* — Guerrilla Games):** *GPU-Based Procedural Placement* — Real-time GPU world-data layers, road clearance buffers, and roadside weed/gravel sub-biomes.
   - **GDC 2018 (*Far Cry 5* — Ubisoft):** *Procedural World Building* — Non-destructive spline-to-biome baking and roadside foliage thinning.
2. **Rivers, Meanders & Erosion:**
   - **Howard & Knutson (Water Resources Research 1984):** *Sufficient Conditions for River Meandering: A Simulation Approach* — Foundational upstream-curvature-weighted meander + oxbow cutoff model.
   - **Génevaux, Galin, Guérin, Peytavie, Beneš (SIGGRAPH 2013 & CGF 2015):** *Terrain Generation Using Procedural Models Based on Hydrology* & *Terrain Modelling from Feature Primitives*.
   - **Cordonnier et al. (CGF 2016):** *Large Scale Terrain Generation from Tectonic Uplift and Fluvial Erosion* — Stream-power law mountain/valley equilibrium.
   - **Schott, Galin, Guérin, Peytavie, Paris (SIGGRAPH 2024):** *Terrain Amplification using Multi-Scale Erosion*.
   - **McDonald & Cordonnier (SIGGRAPH 2026 — Honorable Mention):** *Stochastic Geomorphological Transport for Terrain Erosion Simulation* — GPU point-based momentum-conserving transport producing coherent basins, braided rivers, meanders, and deltas.
3. **2.7D Cliffs, Overhangs & Vector Editing:**
   - **Peytavie, Galin, Grosjean, Merillou (Eurographics 2009):** *Arches: a Framework for Modeling Complex Terrains* — Hybrid volumetric/piling terrain for arches, overhangs, and strata.
   - **Galin, Guérin, Peytavie et al. (2025):** *Vector-based Terrain Modelling* — Non-destructive vector/iso-contour terrain authoring.
4. **Dunes, Glaciation & Neural Infinite Terrain:**
   - **Paris, Peytavie, Guérin, Argudo, Galin (Pacific Graphics 2019):** *Desertscape Simulation* — Wind-shadowed aeolian dune synthesis.
   - **Argudo et al. (ACM TOG 2020)** & **Cordonnier, Jouvet, Peytavie et al. (SIGGRAPH 2023):** *Forming Terrains by Glacial Erosion* — SIA ice flow, U-shaped valleys, fjords, hanging valleys.
   - **Terrain Diffusion / InfiniteDiffusion (arXiv 2025–2026):** Constant-time random-access learned planetary terrain synthesis replacing Perlin noise on consumer GPUs.

---

## 5. Moonshots & Wild Bets for Agents to Experiment With

These are high-leverage experimental bets designed for Foreplay's multi-agent waves to prototype, benchmark against Convergence gates, and promote if they win on realism + efficiency:

### Wild Bet 1 — The "10 KB AAA Open World" (Zero-Bake Runtime GPU Tile Synthesis)
- **Hypothesis:** Shipping 8K heightmaps and 16-channel splat maps is an obsolete relic of offline baking.
- **Experiment:** Serialize only the `foreplay-terrain` DAG + road/river splines (~10–50 KB total). When the camera approaches a chunk, a `wgpu` compute pipeline synthesizes its heightfield, roadside `RGBA16F` field, erosion masks, and Poisson scatter buffer in <4 ms into a streaming virtual-tile cache.
- **Win Gate:** 6 km × 6 km AAA terrain + roads + rivers + biome masks occupying **<100 KB on disk** and **<128 MB VRAM** at 120 FPS on Steam Deck-class GPUs.

### Wild Bet 2 — Post-Road "Living Weathering" Pass (Coupled Erosion After Grading)
- **Hypothesis:** Even with perfect cut-and-fill math, roads look "pasted on" because they haven't weathered into the landscape.
- **Experiment:** Run a 5 ms GPU hydraulic/sediment pass *after* road grading where asphalt has near-zero erodibility ($K = 0.001$), gravel shoulders have medium erodibility ($K = 0.15$), and fresh cut slopes have high erodibility ($K = 0.5$).
- **Payoff:** Rainwater automatically washes mud/gravel fans onto the outer shoulder, carves realistic ruts into dirt tracks, deposits scree talus at the base of road-cut cliffs, and pools inside the roadside drainage ditch!

### Wild Bet 3 — Auto-Civil-Engineer: One-Click Switchbacks, Bridges, Tunnels & Retaining Walls
- **Hypothesis:** Artists shouldn't hand-place bridges, tunnels, or retaining walls when moving a mountain road.
- **Experiment:** Couple the Galin anisotropic router with automatic structural classification:
  - `fill_depth > 5m` or `water_crossing` → spawn modular stone/steel bridge deck + piers snapped to riverbed.
  - `cut_depth > 12m` in hard bedrock → carve a true 3D tunnel via `foreplay-core::sdf_caves` + place tunnel portals.
  - `cut_slope > rock_stability_angle` → auto-place retaining walls / rock-mesh along the uphill verge; `fill_slope > 32°` → auto-place guardrails on the downhill verge.

### Wild Bet 4 — Hybrid CDLOD + Auto-Spawned 2.7D Surface-Nets "Cliff Skirts"
- **Hypothesis:** Full-world voxel terrain wastes 95% of VRAM on gentle rolling hills, while pure heightmaps fail on cliffs.
- **Experiment:** Keep a blazing-fast GPU CDLOD heightfield everywhere, but run a compute classifier that detects cells with `slope > 65°` or `overhang_tag == true` (cut-bank cliffs, road cuts, sea stacks, waterfalls). Only those ~3–5% of cells spawn local 3D SDF chunks meshed via `foreplay-core::sdf_caves` and rendered through `nanite_cluster_gpu.rs`, with border vertices snapped analytically to the CDLOD heightfield to guarantee zero cracks.

### Wild Bet 5 — SIGGRAPH 2026 Stochastic Geomorphological Transport in WGSL
- **Hypothesis:** Classic grid-based shallow-water erosion blurs braided channels and struggles with multi-scale sediment momentum.
- **Experiment:** Implement McDonald & Cordonnier's (2026) parallel stochastic point-transport erosion in `wgpu` compute shaders (atomic `f32`/fixed-point sediment deposition + momentum-preserving particle packets) to generate hyper-realistic alluvial fans, braided rivers, and deltas in <50 ms at 2K.

### Wild Bet 6 — Tiny-MLP / Wavelet Neural Micro-Relief Upscaler (<64 KB Weights)
- **Hypothesis:** Running full erosion at 8K is expensive, yet 1 m/texel terrain looks soft up close in first-person walkthroughs.
- **Experiment:** Evaluate physical terrain + roads at 1 m/texel, then run a tiny quantized neural/wavelet shader upscaler (inspired by *Terrain Diffusion* & Foreplay's `neural_wavelet_gi.rs`) directly inside the visibility-buffer fragment pass to synthesize 2 cm micro-relief (strata cracks, gravel pebbles, tire-rut micro-puddles) deterministically with zero extra texture memory.

### Wild Bet 7 — Live "Drive & Sculpt" Co-Authoring Loop
- **Hypothesis:** The fastest way to judge road scale, camber, sightlines, and roadside vistas is driving at 80 km/h while editing.
- **Experiment:** Wire `foreplay-editor`'s spline gizmo directly to a live `foreplay-player` vehicle session: dragging a road control point re-runs the dirty chunk's GPU grading + Roadside Field + `rapier3d` heightfield collider patch + `gpu_foliage_cull` in <16 ms, so the road and forest reshape smoothly right in front of the car's headlights.

---

## 6. Phased Implementation Plan & Agent Ownership

Aligned with `AGENTS.md` (Carbon = runtime/GPU/math, Hydrogen = editor UI & mechanical bridges, Verifier = adversarial determinism/perf gates):

| Wave | Scope | Owner | Key Deliverables & Convergence Gates |
| :--- | :--- | :--- | :--- |
| **Wave 1** | **Crate Skeleton & Content-Addressed DAG** | Carbon | Create `crates/foreplay-terrain` (`MPL-2.0`), Merkle-hashed DAG, per-node resolution tiers (`256`–`8K`), `wgpu` texture ping-pong pool + deterministic CPU fallback. Gate: 100% deterministic hash parity CPU vs. GPU. |
| **Wave 2** | **Road Grading & 6-Zone Roadside Field** | Carbon | Anisotropic A* router, $C^2$ clothoid splines, asymmetric cut/fill + ditch grading, `RGBA16F` Roadside Field compute pass wired into `pcg_graph.rs`, `gpu_foliage_cull.rs`, `clustered_decals.rs`, and `surface_water.rs`. Gate: <2 ms GPU re-grade per 1 km² chunk; zero floating/clipping wheels in `rapier3d`. |
| **Wave 3** | **S-Rivers, Erosion, Dunes & Glaciation** | Carbon | Howard & Knutson / `meanderpy` oxbow migration + alluvial band masks wired to `ProceduralRiverGenerator` & `fluid_flux_gpu.rs`; Cordonnier stream-power mountains; Paris aeolian dunes; Argudo/Cordonnier SIA glaciation; Poisson non-destructive Vector node. |
| **Wave 4** | **2.7D Cliffs, Colorize & Editor Viewport** | Carbon + Hydrogen | Stratified rock-hardness stack, triplanar vector displacement, sparse `sdf_caves` cliff skirts → `nanite_cluster_gpu.rs`; one-click `Colorize` LUT node; `foreplay-editor` `egui_dock` node graph + live 8K 1P walkthrough / Drive & Sculpt mode. |
| **Wave 5** | **Moonshot Bake-Off & Verifier Gates** | Verifier + Swarm | Benchmark Wild Bets 1–7 in `foreplay-verifier`: Steam Deck-tier frame time, VRAM/disk footprint (<100 KB seed world), cross-platform determinism `proptest`, and visual SSIM/FLIP comparisons against UE5 + Gaea reference scenes. |
