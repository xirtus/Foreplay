# The free set of procedural buildings

All landmark recipes live in `crates/foreplay-polyamour` (MPL-2.0) and are listed in `landmark_set.rs`. If a building is in that list it is part of the released set.

## Read first

1. `src/building_model.rs`: `BuildingModel`, the one thing every recipe returns.
2. `src/building_trim.rs`: `sweep`, `lathe`, `soft_box`, `plate`, `tube`, windows and doors, `stone_paths` (cuts a moulding into stones), `cut_to_cells`.
3. The kit nearest to your building:

| Kit | Files | For |
|---|---|---|
| Classical | `classical*.rs` | the five orders, entablatures, pediments, colonnades, balustrades, ashlar walls, windows with hoods, stairs |
| Roman | `roman_arch.rs` | arch rings of wedge stones, arcades (straight, round, oval), barrel and groin vaults, coffered domes with an oculus |
| Iron and glass | `iron_glass.rs` | rolled bars, rivets, lattice and plate girders, arched ribs, glazing, whole halls |
| Depth for walls | `wall_relief.rs`, `knotwork.rs`, `carved_wall.rs` | sunk inlaid panels, bracket galleries, carved interlace, Spanish Gothic arcades and nets |
| Stained glass | `stained_glass.rs` | painted pictures for windows: `medallions` (low lights), `prophets` (high lights), `roundels`, rose `petals`; panes from `gothic::pane` carry the uv that places them, see `examples/gothic/glazing.rs` |
| Mosques | `mosque_kit.rs` | muqarnas half vaults and corbels, Ottoman and Persian arches, lattices, tiled bands, ropes, lead domes and swelling tiled domes, columns, rings of lamps; `examples/mosques/` draws the tile, paint and carpet patterns; `examples/mosque_film/` builds the Süleymaniye from 184,000 pieces (`take_apart::cut`) |
| Brick and roofs | `building_pieces.rs`, `building_roof.rs`, `building_openings.rs` | brick bonds, slates and tiles on any roof, openings |

4. An example to copy: `crates/foreplay-tessera-scatter/examples/classical/` for a building in a landscape, `examples/roman/` for people, trees and light inside, `examples/iron_glass/` for see-through glass and water. All of them draw with `examples/townhouse/render.rs`.

## Adding a landmark

1. Your own file(s): `src/<set>_<name>.rs` with a spec struct (the measures as fields, `Default` = the real building) and `pub fn name(&Spec) -> Result<BuildingModel, Error>`. Add the `pub mod` line in `lib.rs`.
2. `pub const SET: &[Landmark]` in your file, and one line for it in `SETS` in `landmark_set.rs`.
3. Your own example folder for pictures. Do not edit the townhouse renderer, `building_model.rs` or a kit another set uses without asking its owner; additions are welcome, changed behaviour is not.
4. Tests in your own file: the main measures within 2 % of published ones with the source in a comment, sizes changed by 40 % still build, the same input gives the same output.

## Rules for the model

- Y up, metres, real size. When a size changes, the number of parts changes; parts are not stretched.
- One piece per part that a mason, carpenter or smith would set. At most 40,000 pieces for a building (a great cathedral may take 70,000); use panels for small bricks and for what nobody sees up close.
- One `Stuff` per piece. `bears` is true for what carries load. One closed floor outline per `Storey`.
- Pieces that touch really touch (joints under 3 mm). List a `Contact` where boxes cannot show it, as between the wedge stones of an arch.
- For breaking, call `Landmark::build_solid()` (or `BuildingModel::make_solid(0.5)` on a model of your own). It closes open backs, lets pieces that hang up to half a metre from their support down onto it, pins what is left with iron, and lists every real joint with its area in `contacts`. It returns the pieces that still hang in the air: fix those in the recipe. It takes from a second to a minute, so keep the result. To see what your recipe lacks: `AUDIT=your_id cargo test --release -p foreplay-polyamour --lib -- --ignored --nocapture audit_landmarks`.
- Reuse shapes by placing them many times, and give heavy ones detail levels.
- The ground is never flat or empty.
- Look at the pictures next to photographs: outline and proportions first, then the rhythm of openings, then the depth of mouldings, then stone colour and weather.

## Never flat

Nothing real is ruler-straight, so nothing we draw is. Draw your recipe straight; the bending comes last and mostly by itself:

- `Landmark::build()`, `build_solid()` and `build_far()` bend the finished model, more for older buildings. The field `build` is the bare drawing.
- The shared picture maker bends any model that has not been bent. `FLAT=1` shows the bare drawing.
- A model outside the landmark list: call `model.never_flat("name", year)` as the very last step, after cutting and `make_solid`. For many copies, bend each distinct building once.
- `model.flat_faults()` says in plain words what is still flat; `cargo run --release -p foreplay-polyamour --example flat_check -- white_house` shows before and after. Under 2 % ruler-flat passes.
- One smooth field moves all pieces, so joints stay shut and the model can still be demolished. Never add your own random wobble per vertex: it opens the joints.
- Many buildings in a game: `model.rumple_within(seed, longest_side, strength, room)` holds the extra triangles of one building under `room`. The subway's street houses use 24,000.
- Houses of `foreplay-homestead` do it in `dress` and `breakable`; the parts that break stay straight boxes, only what is drawn bends.
- For things that are not a `BuildingModel`, use the crate `foreplay-rumple` directly.

## Studying

Study as deeply as you like: published measured drawings (HABS and HAER are in the public domain), manuals, installed programs, papers, existing models. Then write down in your own words what you learned (measures, rules, order of steps), and build from those notes with our own design. Nothing taken from a proprietary program or from someone's model goes into the repository: no meshes, textures, files, code or copied text. Measures of a building are facts and may be used; name the source.

## Ivy

`ivy.rs` grows ivy over any finished model. `TouchIndex::new(&model, lo, hi, 0.15)` holds the faces inside a box; `Ivy::grow(&touch, &roots, &spec)` starts a plant at each root (a point within 60 cm of a wall) and lets it feel its way up, round edges and over ledges. It keeps off the materials in `IvySpec::avoid` (glass, doors, water). `ivy.put(&mut model, &spec, age)` adds wood (`Stuff::Bark`) and leaves (`Stuff::Leaf`, `uv` in the leaf, `edge` its shade) at any age up to `ivy.age()`, so the same plant can be shown growing. Do it after `make_solid`: leaves are not solids. Example: `--example gothic -- --view ivy`.

## Aging the stone

`weather::weather(&mut model, lo, hi, &Weather::default())` ages every stone whose middle lies in a box, whatever
recipe made the building. Edges in the open get rounded and chipped, faces lose a few millimetres along their beds,
soft blocks lie back a little. Joints stay closed, so `make_solid` still finds them. `amount` 0.4 is a cared-for
cathedral, 1 a ruin. Set `eye` to the camera: detail gets coarser away from it. About 1000 stones take 13 s on four
cores, so age only what is seen from nearby.

It also writes where dirt belongs into the vertices: `edge` is 2 + fresh break, `uv` is `[dirt, damp]`. Crust sits in
the shelter of ledges, streaks run below the places where water drips off, damp rises at the foot. In a material:
`if (s.aux > 1.5) { ... }`, see `travertine` in the gothic example. Call it before `Ivy::grow`.

## Old stone bridges

`stone_bridge::stone_bridge(&BridgeSpec::default())` lays a humped bridge over any number of round arches from rough
stones: wedge stones and hood, piers with cutwaters, rubble walls, fill, string course, parapet, copings, cobbles.
The road runs along X, the water along Z at height 0; `spec.road(x)` is the height of the road. `rough_stone` makes a
single rough stone from any convex outline.

## Large walls and floors

`Landmark::build_solid()` now cuts masonry longer than 7 m into blocks (`BuildingModel::cut_large`) before it joins the
pieces. `make_solid` leaves out `Stuff::Dark`, and water carries nothing. `demolish_check -- --solid --where` says
where the pieces at fault are.
