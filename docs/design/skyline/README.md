# Skyline set: skyscrapers, Art Deco and museums

Part of the free landmark set (`crates/foreplay-polyamour/src/landmark_set.rs`, set "Skyline").
Recipes: `skyline_kit.rs` (shared tower kit), `skyline_chrysler.rs`, `skyline_guggenheim.rs`.
Pictures: `cargo run --release -p foreplay-tessera-scatter --example skyline -- --view all --size 1920x1200 --samples 2`.

## How a tower is made

The method follows how procedural city tools break a building down (footprint, floors, facade
modules, corner and roof rules), written fresh for our model:

1. **Tiers.** A tall building is a stack of `Tier`s: one outline in plan held for a run of floors,
   as the 1916 New York zoning setbacks produced. Outlines can be any polygon; `notched` gives the
   stepped corners of Art Deco shafts, `grow` moves an outline in or out.
2. **Bays.** Each floor of each edge is cut into bays (`Bays`): pier, spandrel under the window,
   lintel over it, frame, pane. The bay count follows the edge length, so a wider building gets
   more windows, never stretched ones. A style function picks the bay kind per floor and edge
   (granite shop floor, marble floors, striped shaft, blank frieze).
3. **Shared shapes.** One unit box per material and one window per size are placed thousands of
   times, so a 77-storey tower is about 150 shapes and 20,000 pieces, each of which can fall away
   on its own.
4. **Crowns.** `cross_vault` is two barrel vaults crossing: four arched gables with valleys on the
   diagonals, the Art Deco crown tier. Stacked smaller and higher, they nest like a sunburst.
   `square_lathe` turns a profile with square rings for ziggurats and needles.
5. **Modelled walls.** `facade.rs` cuts one bay of wall as real relief (`Cut`: fluted or reeded
   piers, sunk or carved panels, arches, hoods and keystones, sashes, storefronts). Far buildings
   place a bay as one tile with coarser levels; near ones get the same bay as closed pieces that
   can fall. Cornices with brackets, string courses, fire escapes, water tanks and roof machines
   come from the same module. No wall is a picture of a wall.

The Guggenheim is lofted instead: `loft` sweeps a changing section (slab, leaning band, slot,
parapet) round the vertical. The total turning angle is solved so that the ramp's sloped middle
line has the published length.

## Measures

Every recipe states which measures are published (with source) and which are estimated from
photographs. Tests hold the published ones within 2 % (windows within 5 %).

## The city between the landmarks

`skyline_street.rs` lays the ordinary buildings: fourteen kinds (`TowerKind`), each with its own
plan, structure, windows, stone and roof, in two grades of detail (`Detail`): `Skin` (modelled
walls and roofs, rooms drawn behind the glass by the shader) and `Whole`
(frame and core inside, passes the demolition check). `examples/skyline/city.rs` plans the blocks:
tall on the avenues, brownstone rows, tenements and lofts in the side streets, now and then a tower
on a plaza. Views: `rockefeller_side`; `rockefeller_rubble` draws the end of a recorded fall from
close by. `rockefeller_rubble_close` stands on the heap, and
`rockefeller_steel` lifts the loose concrete off a bowl of it to show the frame.

## After the fire

`burnt.rs` turns a clean piece into what a fire leaves: `melted` steel sags, tears and drips by its
heat; `broken` concrete and stone lose corners and faces, and reinforcing bars stick out. The
shapes are shared: pieces of about one size use one of four (`examples/skyline/ruin.rs`). This is
the look of the end state, worked out from each piece's size and seed, not a heat simulation.
