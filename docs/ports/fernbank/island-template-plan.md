# Fernbank Island v2 — All-In-One Math-First Foreplay Showcase Template Plan

**Status (2026-12-17):** v2 Concept Art & Architecture Blueprint (pre-implementation).
**Track:** Track F (Fernbank GPL project) & Track X (Convergence showcase). Track H (`--hyper`) remains untouched and source-faithful.

---

## 1. Goal & Diegetic Demo Philosophy

Replace Fernbank's fragmented multi-island port layout with **one iconic, dense, diegetic playable demo template** (`templates/fernbank-island/`) modeled on the sunlit coastal RPG feel of **SupraSurfer**. Rather than a sterile tech-demo menu of separate rooms, every Foreplay capability is **organically woven into a playable island adventure** with talkable SupraSurfer-style beach guys & gals, physical world interactables (surfboard racks, parked cars, moored boats, cliff blast doors, glowing power conduits), and in-world reasons to drive the switchbacks, surf the cove, dive into the full-ring underwater glass tunnel, and clear the subterranean dark-ops facility & SDF spider caverns — built **procedural-math-first** (~4–6K LOC glue vs. ~70K+ LOC of siloed port monoliths).

### Non-Negotiable Asset-Reuse Gate
**Never create, generate, or cook a new 3D mesh, character, vehicle, monster, or texture without checking with the user first.** Audit and reuse assets from the user's other projects (SupraSurfer beach characters/boats/surfboards, Tartarus spider monsters, wingsuits, vehicles, etc.) first, and use pure procedural WGSL/Rust math for terrain, roads, cliffs, caves, tunnels, water, foliage, and PBR surfaces.

### Diegetic NPC Cast & Activity Hooks
- **Koa (Surf Cove Shack):** hands you a surfboard to ride the SW `PerfectWave` barrel break (`suprasurfer-3jsurf`).
- **Mina (Harbor Garage):** tosses you keys to the sports coupe to run the coastal highway & East cliff switchbacks (`vehicle.rs` + `xtricky_snow.rs` Gaussian causal ground field).
- **Captain Sal (Timber Pier):** lends a speedboat/yacht to run reef buoys & inspect the underwater dome beacons (`fluid_buoyancy.rs` + `water.rs`).
- **Rhea (NE Plateau Lookout & Weather Spire):** controls the weather array and challenges you to wingsuit-glide past the triple waterfalls (`wingsuit_aerial.rs`).
- **Bram & Talia (Timber Village):** Hyper/Fernbank survival crafting, snap-socket building, wardrobe, and village quests (`foreplay-sim`).
- **Dr. Vance (Cliff Blast Door / South Tunnel Spur):** sends you into the darkened subterranean **Voyager Dark-Ops Facility**, out around the **Full-Ring Underwater Glass Tunnel**, and into the **Tartarus 3D SDF Caves** to restore dome power and clear spider monsters (`voyager_port.rs` + `tartarus_combat_sdf` + `trimesh_convex.rs`).

---

## 2. Spatial Blueprint (7 Interconnected Rings & Layers)

Target footprint: **~600 m × 600 m** (or scalable via seed/radius) dense, landmark-driven island with zero loading screens:

1. **Full-Perimeter Underwater Glass Tunnel Ring (`y = -6 m` to `-10 m`):** Continuous spline-extruded reinforced acrylic/metal tunnel circling **all around the island** beneath the turquoise ocean & lagoon, with two submerged glass observation domes, wet dive airlocks, and a spur connecting directly into the subterranean cliff facility. Dry interior enforced by a procedural water-exclusion SDF mask while FluidFlux refraction, Jerlov caustics, kelp, fish, and hammerhead sharks render outside.
2. **Full-Perimeter Coastal Highway & Cliffside Switchbacks:** Two-lane scenic asphalt road encircling the island and climbing switchbacks from `0 m` to the `+42 m` highland plateau, wired to `foreplay-physics::vehicle` (4-wheel raycast suspension, Pacejka tires, aerodynamic drag, handbrake drift) + `foreplay-physics::xtricky_snow` **Gaussian causal ground fields** (persistent ruts, sand/dirt/asphalt/wetness grip & spray).
3. **SupraSurfer Beach, Barrel Surf Break & Boating Ring:** Sculpted `PerfectWave` turquoise barrel break along the South-West beach (porting `templates/suprasurfer-3jsurf` `WaveField`/`mech.js`/`TubeRider`/`BalanceMeter` into native `MPL-2.0` Rust + WGSL), buoyant drivable boats/yachts/wave-racers, and a lively Fernbank-owned **beach character roster** replacing generic mannequins.
4. **Fernbank Timber Harbor & Village (South-East):** Hyper survival vitals, inventory, crafting benches, snap-socket construction pads, quests, wardrobe, and NPC routines (`foreplay-sim`).
5. **Mid-Island Great Basalt Cliff & Triple Waterfalls (Center Spine):** Steep mossy volcanic cliff bisecting the island halfway across; FluidFlux live multi-stream waterfalls plunging from the highland alpine lake into a misty plunge pool and winding river. Recessed dark brushed-steel blast door embedded beside the falls.
6. **Highland Plateau — NW Walled Old Town & NE Lookout/Weather Spire (North):**
   - **NW Cliffside Walled Old Town (Croatian/Greek-inspired):** Dense procedural terracotta-roofed stone town (`foreplay-core::{wfc_world, facade_grammar}`) with fortified cliff walls, cobblestone alleys, central plaza, domed stone church & bell tower, rooftop parkour (`foreplay-fps::fp_parkour`), townfolk NPCs, and a cobbled access road descending to the coastal highway.
   - **NE Lookout & Weather Spire + Alpine Lake:** Alpine source lake feeding the waterfalls, wooden lookout tower, interactive Weather/Time-of-Day spire, and **Wingsuit / Heroic Flight** launch deck (`foreplay-fps::wingsuit_aerial` + `foreplay-physics::aerial_armor`).
7. **Subterranean Dark-Ops Core & Tartarus SDF Caverns (Inside the Island):**
   - **Voyager Dark-Ops Facility:** Modular 4 m grid dark gunmetal corridors framed by raw wet basalt, crimson bulkheads, security glass control room, weapons range, and 1P/3P tactical combat/gadgets (`foreplay-fps::voyager_port`).
   - **Tartarus 3D SDF Caves & Spider Monsters:** Real-time Surface Nets 3D SDF caverns (`templates/tartarus-and-xtricky` + `foreplay-physics::trimesh_convex`), FF7R/Sekiro stance chains, deflect/posture/riposte combat (`foreplay-abilities`), and procedural 8-leg IK spider monsters.

---

## 3. Math-First Procedural Photorealism Architecture

### Tier 1 — Pure Procedural Math & GPU Compute (Zero Heavy Assets)
- **Terrain & Road Carving:** Analytic SDF + hydraulic/thermal erosion + cliff-bisector ridge + spline road-bed & tunnel-portal carving (`foreplay-core::pcg`).
- **Procedural PBR Shaders (WGSL):** Triplanar/layered rock strata, wetness darkening & specular streaks, beach sand micro-grain, asphalt with lane markings, brushed gunmetal bulkheads, moss/lichen driven by slope/height/curvature/wetness.
- **Spline Geometry:** Perimeter coastal road, cliff switchbacks, boardwalk, and full-ring underwater glass tunnel extruded from parametric cross-sections along closed Catmull-Rom splines.
- **SDF Caves & Procedural Foliage:** Surface Nets 3D SDF caves (`16 m` chunks, `0.5 m` voxels); L-system/space-colonization palms, pines, ferns, and kelp with GPU wind/current displacement and `multi_draw_indirect` instancing.
- **Fluid, Sky & Weather:** Unified `SampleFluidSurface(vec3)` across IFFT ocean + FluidFlux shallow-water/waterfalls + Jerlov caustics; Hillaire sky LUTs + Perlin-Worley clouds + stateless vertex-shader rain/mist.
- **Procedural Spider Monsters:** Parametric carapace/segment mesh generation + analytic 8-leg IK wall/ceiling locomotion.

### Tier 2 — Lightweight Fernbank-Owned Hero Assets (Hydrogen + Nano Banana)
- **Beach Character Roster:** 6–8 original island/beach outfits sharing one clean rigged skeleton + procedural shader colorways.
- **Vehicles, Watercraft & Gear:** Clean Fernbank-original sports coupe, coastal buggy, speedboat, yacht, surfboards, wingsuit rig, weapons, and 6 modular dark-room kit pieces.
- **Brand Isolation:** 100% Foreplay/Fernbank identity per [brand-identity.md](brand-identity.md); zero source-project names, logos, or inherited UI.

---

## 4. Parallel Multi-Agent Execution Waves

- **Wave 0 (Done):** Visual reference audit, 6-piece v2 concept art pack, and this blueprint.
- **Wave 1 — Island Math Terrain, Great Cliff, Perimeter Road & Hydrology Spine:** Parametric 600 m island, bisecting cliff, switchback + perimeter road splines, and unified FluidFlux waterfall/river/ocean.
- **Wave 2 — Causal-Field Driving + SupraSurfer Port:** Wire `vehicle.rs` + `xtricky_snow.rs` Gaussian causal ground field; port `suprasurfer-3jsurf` surfing physics & buoyant boats.
- **Wave 3 — Subterranean Dark-Ops Facility + Full-Ring Underwater Glass Tunnel:** Cliffside blast door + modular 4 m Voyager dark rooms + full-perimeter submerged glass tunnel (`y = -8 m`) + 2 observation domes + dry-interior SDF mask + marine boids.
- **Wave 4 — Tartarus SDF Caves, Spider Monsters, Wingsuit & Unified Combat:** Surface Nets SDF caves, procedural 8-leg IK spiders, FF7R/Sekiro deflect/posture combat, and hot-swappable `UnifiedPlayerController` (3P ↔ 1P ↔ Wingsuit ↔ Surf ↔ Drive ↔ Boat).
- **Wave 5 — Beach Characters, Harbor Village, Math PBR Polish & Verification Gate:** Fernbank beach NPC roster, Hyper crafting/building/quests, procedural triplanar PBR pass, zero-source-brand audit, and deterministic + visual capture tour across all zones.
