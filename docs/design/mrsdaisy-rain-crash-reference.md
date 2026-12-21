# MrsDaisy vehicle damage and the RainGame 601

Reuse the 601's existing door and wheel groups. Berlin already demonstrates buckling, glass breakage, wheel setback and breakaway using the exact local donor models. Its hood and bumper cuts are runtime triangle selections, and the 601 trunk and Touring tailgate still need authored separation. That distinction matters when a piece opens, flies away or exposes the inside of the vehicle.

## Donor inspection

RainGame lives at `~/Projects/j3games/raingame`. The local Kotor worktree mounts the models under `assets-local/kotor/vehicles` and uses `FP_KOTOR_ASSETS` to override the asset root. The paths below are relative to RainGame. SHA-256 identifies the inspected files because the local RainGame directory was untracked from the enclosing j3games checkout at the time of inspection. [Kotor integration notes](kotor-driving.md)

| Model | Local GLB | Triangles | Nodes / mesh nodes / materials | SHA-256 |
| --- | --- | ---: | --- | --- |
| 601 Saloon | `berlin/public/car.glb` | 41,252 | 41 / 35 / 11 | `ad5bf852accbc4b4287934f3bb75481d9577cbfa161106b130730da8a14ed797` |
| 601 Touring | `berlin/public/car2.glb` | 42,688 | 41 / 35 / 11 | `df27905a627003da739147e54f8c9d4ea0c89be010ecca973d9b3a28c4df3e70` |
| Transporter T2b | `berlin/public/bus.glb` | 50,194 | 48 / 42 / 12 | `d00780283d94a56de5424de0835d4cab050a1edcaf8e175921abf2dd228a74ab` |

Each 601 has two authored hinge nodes, `DoorL` and `DoorR`, at `(±0.744, 0.750, −2.388)` m in donor coordinates. Each owns six material meshes including the glazing. A complete Saloon door has 1,818 source triangles and a Touring door has 1,834. Each named `WheelFL`, `WheelFR`, `WheelRL` and `WheelRR` owns 4,052 source triangles across three material children. Neither 601 has skinned or morph-target damage. Both have root-level paint, chrome, rubber and trim that span unrelated body components, plus a factor-only BLEND material named `Windows`. The Transporter similarly has exact doors and wheels, with its rear hatch supplied by Berlin's runtime cut.

Both 601s have a 2.020 m wheelbase measured between wheel nodes and a fitted 1.842 m mirror envelope. Donor forward is −Z and donor right is +X. Kotor shifts the longitudinal origin by the midpoint of the axle nodes and rotates 180° about Y to reach Foreplay's +Z forward and +X left. Apply that same transform to vertices, named pivots, debris origins and physical hardpoints. Fit in metres and preserve the existing BLEND glass routing and authored UVs.

## What the donor actually does

Berlin's `deformation.js` selects a localized load zone. `crush-panels.js` subdivides sheet-metal geometry before localized bending, retains the original geometry for repair and includes material-dependent glazing and lamp treatment and local wheel-socket setback. `soft-body.js` advances a spring cage to provide transient compression and rebound over the permanent damage. The occupied road car, disabled car and reconstructed saved wreck use related state, with detached panels absent after load and their throws played once at the impact.

Berlin's `breakaway.js` preserves the authored door hierarchy and takes its descendants for detachment. Its other pieces are whole triangles picked from existing material batches by donor-space centroid and material, then removed from the attached draw range. For both 601s, scripted full front, rear and door impacts created a front bumper with 1,700 chrome and 178 rubber rendered triangles, a rear bumper with 356 chrome and 66 rubber triangles, and a 4,725-triangle paint hood. These are counts for the selected surfaces after adaptive subdivision. The engine-well liner is created by recessing a copy of selected hood skin. The struck door's glazing had already shattered in this fixture. The other door remained attached. Repair restored the original paint geometry object and the left door. Berlin's runtime cut covers the 601 hood and bumpers and the Transporter hatch.

The existing Kotor fitter in its worktree, `crates/foreplay-showcase/src/play/drive/fit.rs`, has a generic fallback based on normalized triangle centroid, face normal and body family. It can produce separate visible pieces, and it treats glass as a pane apart from door region classification. Use authored source hierarchy and seam data for the complete donor doors and hatches. Keep the classifier for legacy imports.

## Verified 601 Saloon cook

An isolated Blender recook gives the Saloon two independently named bumper
roots and four hubcap children under their matching wheel pivots. It uses the
generator's existing chrome bumper sweeps, rubber overriders and Sculta cap
geometry. The plates stay on the shell. Existing nodes retain their names,
parents and rest transforms. The clean control recook matched the original
GLB byte for byte. The new cook keeps all 41,252 triangles and 11 material
definitions, with matching rest-world triangle positions within 3.8 nm.
The local review bundle contains `rain-601-parts.glb`, the generator patch,
its verification metadata, and assembled and exploded Blender views. The
source checkout remains the original reference.

The prototype shows the existing doors and wheels, independent bumpers and
hubcaps. It served as the geometry control for the full assembly cook.

## Live Oxide and the full assembly cook

The new local Saloon cook includes real hood and trunk cutouts, modeled
undersides and compartment liners, front halfshafts and separate front axle,
rear axle and corner suspension groups. The front and rear cradles leave the
running gear visible from underneath. The asset retains the original glass,
doors, wheels, hubcap and bumper groups. A fresh Blender cook reproduced it
byte for byte. It has 61,548 triangles and 13 materials. Suspension hardware
and engine details are visual estimates. The file and its recipe and
verification metadata are in `port_mounts/mrsdaisy/` for local use.

The native importer maps each assembly by its authored identity. Glass
uses separate triangle ranges for the four affected panes, and cockpit
cracks are drawn over a readable view of the road. The 120 Hz shared
vehicle governs impact, permanent denting and driven wheel support. Severe
center or corner loads release the corresponding cradle and wheel mounts.
Loose modeled parts keep the crush state at release. They tumble on the
host, then both clients consume the same body, glass, wheel and debris
snapshot. Panel collision uses a coarse box pair with the parent chassis.
Exact sustained contact between moving mesh surfaces is future work.

The driven Timber Camp test compares two native clients at the same host
tick. It exercises an exclusive seat, the actual road approach, an impact
with the shoulder barrier and bumper breakaway. The final capture run
reached 13.16 m/s under keyboard input. Both client views used tick 444.
A second replay started the car at 36 m/s to exercise the higher failure
thresholds using the same barrier and solver. Both clients agreed at tick
468, with the hood, bumper and front wheels released alongside the front
axle, corner suspension and halfshafts, for nine loose bodies. Separate
rear impacts verify trunk, rear axle and rear suspension loss. The saved-car
test reopens the host and checks that the damaged car and loose part are
restored with the driver's seat vacant.

## Shared simulation and rendering

[CoachworkCrushRig](../../crates/foreplay-physics/src/crush_collapse.rs) is the reusable eight-zone dynamics reference. It supports sub-yield deflection and rebound, capped plastic crush, neighbor load sharing, radiator and axle wear, and latched, flapping and detached states for the six coachwork panels. Defaults include 2,500 J elastic yield, 38,000 J/m plastic stiffness, 0.68 m crush cap and 30% total neighbor spill. It accepts caller-provided impact energy. Its absorbed-energy counter tracks energy allocation even when the dent cap is reached. Treat it as a response metric until an authoritative chassis energy budget uses it.

The existing shared [Vehicle damage path](../../crates/foreplay-gameplay/src/vehicle/damage.rs) receives resolved impacts and owns gameplay damage and penalties. [Vehicle rendering and debris](../../crates/foreplay-gameplay/src/vehicle/mod.rs) consume the damage and detach events. Keep one owner for hit routing, permanent damage, latch transitions and debris creation when adding elasticity. Map each crush zone by semantic identity. The gameplay perimeter array and the standalone coachwork array have different orderings, and the coachwork helper and gameplay also use opposite local forward/right conventions. Persist only state needed to reproduce a settled shape, damaged handling and missing parts. Advance spring recovery and hinge motion at the existing fixed tick, and emit each release through the existing bounded debris path.

The standalone rig tests cover state, response and limits. Rendered panel cuts, skin deformation, closed edges, material continuity and released-piece collision still depend on the consumer and its asset binding. Use the current vehicle definition for older cars and procedural proxies while the exact 601 bindings are added.

## Complete the 601 asset bindings

1. Import each named door and wheel as a part hierarchy. Store its source pivot and rest transform through cooking. Keep its paint, trim, handles and glazing attached to that part, with the glass state controlling intact, cracked and shattered children. A door release should preserve its current deformed geometry and world transform.
2. Produce named front and rear bumper groups at source generation. `berlin/scripts/cars.py` already constructs those chrome runs and rubber overriders in isolated calls in `details()`. Tag those faces by semantic group before material batching. Keep grilles, plates, lamp bezels and fenders bound to their actual mounts. Bake primary mount coordinates and author collision proxies.
3. Split the bonnet and Saloon boot along explicit loop boundaries and retain their local hardware and hinge pivots. The generator's visible seam strips provide reference points. Give Touring its own tailgate definition, with glazing and trim assigned to the hatch as appropriate. Add a liner and back faces and visually compare to the original from around the opened part and from the cockpit. Keep the stock GLBs and browser behavior available during evaluation. The local package metadata lists ISC for the code. Record provenance and asset distribution rights separately before bundling vehicles beyond the existing local mount.
4. For a temporary stock-GLB binding, pin the donor hash and use explicit source triangle membership for verified bumper and hood selections. Record which source triangles go to each binding, preserve UVs and normals, and assert that every source triangle appears exactly once across attached and released pieces. Use the procedural fallback where there is no verified source-ID mapping. Gate the final cook on intact dual-camera renders, clearly exposed seams and exact repair, in addition to triangulation and hierarchy tests.

## Verification receipts

| Working directory | Command or check | Observed |
| --- | --- | --- |
| RainGame | `node --test contact.test.js crush.test.js bumpers.test.js drainage.test.js` | 22 passed. Havana contact, crushed panels, bumper triangle accounting and drainage. |
| RainGame `berlin` | `node --test deformation.test.js soft-body.test.js physics.test.js street-impacts.test.js wreck.test.js` | 31 passed. The deformation and soft-body suites load `car.glb`, `car2.glb` and `bus.glb`. They check mesh folding, localized wheel setback, glazing, spring-wave recovery, panel selection, world-space debris, exact repair and saved-state reconstruction. |
| RainGame | `shasum -a 256 berlin/public/car.glb berlin/public/car2.glb berlin/public/bus.glb` | All three exact hashes recorded above. A GLB JSON-chunk check confirmed the named nodes, primitive triangle counts and absence of skins or morph targets. |
| RainGame `berlin` | Headless GLTFLoader fixture with `dent` and `crushPanels` from the local source | Verified generated front and rear bumper debris, 601 hood or Transporter rear hatch, left door only, and original geometry restored after repair. |
| Foreplay | `cargo test -p foreplay-physics --lib coachwork_` | 4 passed. Sub-yield recovery, high-energy crush spill and latch failure, capped deformation and repair. |
| Isolated Blender recook | Compare the original and control GLBs; verify node ancestry, pivot transforms, rest geometry and materials; render assembled and exploded views. | Matched control exactly. All 12 articulated groups have geometry, including the two bumper roots and four new hubcap children. |

For the first Foreplay 601 acceptance run, capture intact, glancing scrape, center nose, offset nose, one side, rear, settle, save/reload and repair. Compare cockpit and chase views under the same exposure, and record contact impulse, crush depth, released part IDs, steering pull, one-shot debris counts and intact mirror envelope. Run the same path with the gameplay proxy before evaluating exact donor rendering. Visual evidence in this audit is limited to inspecting geometry and exercising the donor headlessly.
