# foreplay-caves (CaveForge)

Caves, caverns and tunnels cooked as a volume. You give the routes, rooms and shafts. The rock
does the rest: beds dissolve at their own speed, blocks over the hollow fall out along the joints,
water runs down the ceiling and grows dripstone where it lets go, pools step down over rimstone.
No scans, no textures.

```rust
let mut spec = CaveSpec::new(CaveKind::Karst, 7);
spec.routes.push(vec![
    Stop::new(Vec3::new(0.0, 0.0, -8.0), 1.6, 3.0),
    Stop::new(Vec3::new(1.0, 0.0, 0.0), 2.5, 4.5),
    Stop::new(Vec3::new(0.0, -0.5, 9.0), 1.6, 3.0),
]);
let cave = carve(&spec, None)?;
assert!(cave.walk.ok(&spec.walker));
```

From a saved recipe: `foreplay_core::rock_forge::cook_cave_volume(&recipe, ground)`.

| Kind | What you get |
|---|---|
| `Karst` | domed rooms, ledges and notches, broken ceilings, dripstone, flowstone, pools |
| `LavaTube` | an arch with a cracked lining, lines where the lava stood, blocky falls |
| `Slot` | a sandstone slot, thin beds standing out, usually open to the sky |
| `Hewn` | a tunnel cut by hand: an arch with pick marks and rust along the seams, timber sets, boards and rails, a wet drain if you ask for one |

| `Cave` field | What it is |
|---|---|
| `tiles` | walls and floor in pieces with levels of detail. Edges are held, so any two levels meet without a crack |
| `dripstone` | stalactites, stalagmites, columns, straws, curtains and lava drips, each with levels of detail |
| `formations` | where each one is, how thick, and its tip: use the tips for drips and sound |
| `water` | the pools' surface |
| `works` | what the miners left, each with levels of detail. From the second level on, wood keeps only the points its look needs and nothing that is buried: `Part::Timber` and `Part::Iron`. Not in `grid`: a body meets `sets` |
| `sets` | the posts and cap of each timber set as lines with a radius: for collision, and to hang lanterns from |
| `kit`, `stones` | a few cooked stones and where they lie. Draw them as instances |
| `hole` | cut the terrain where `hole.at(x, z)` is true. The mouth already meets the ground |
| `walk` | narrowest, lowest and steepest place on the routes, measured in the finished cave |
| `grid` | signed distance, positive in the air: collision, sound, light probes |

A vertex is 48 bytes: position, normal, bed hardness, freshness of the break, openness, calcite,
wetness, dirt.

**Growths.** A stalactite is many drips grown together: a main shaft with ledges and necks, runs
clinging to it and drips that let go of its shoulders, smoothly joined and folded. The first level
is meant for arm's length; pick a level by distance.

**Floors are never flat.** `spec.swell` is how high they rise and dip, in metres: mounds, rills,
heaps against the walls, tilted crust plates in a lava tube. Pools stay level, and the walker
check runs on the finished floor.

**Mines.** `CaveSpec::new(CaveKind::Hewn, seed)` is cut with picks. `CaveSpec::blasted(seed)` is
drilled and blasted: big broken faces, half drill holes, muck and a wet drain. `spec.blasted`
between 0 and 1 changes from one to the other in stretches. `spec.works` sets the space between timber sets, the gauge of the rails and the depth of
the drain; zero leaves a thing out. Sets stand only where the rock is close and the walker still
fits between the posts. Draw works with `CaveAt.growth` 2 for timber and 3 for iron.

**Light.** `light::Light::bake(&cave.grid, &lamps, albedo)` finds how much sky and how much lamp
light, with shadows and bounces, reaches a place: `light.at(position, normal)`. Store it per
vertex. `foreplay-showcase`'s `cave.rs` does this for the cave on Fernbank Island and for the mine that
goes through a hill on Trail Island (`cave/mine.rs`, spawn `mine`): copy those for a game.

**Openings.** Pass the height of the land and any route or shaft that comes out of it is cut open.

**The land's own beds.** Set `spec.layers` and the cave shows the same hard and soft beds as the
cliffs outside. From `foreplay_terrain::landform::Bedrock`, with `bed_up` straight up, one layer
per bed: `Layer { base: bed.base_m + bedrock.shift(xz), hard: bed.hardness }`.

**Look.** `CAVE_LOOK_WGSL` has `cave_look(CaveAt) -> CaveSkin`. Paste
`foreplay_quarry::ROCK_LOOK_WGSL` before it. Every name starts with `cave_` and it binds nothing.
`CaveSkin.through` is the share of light that comes through thin calcite.

**Pictures.** A small path tracer, on any GPU or lavapipe. Scenes: `cavern`, `crystal`,
`nook` (dripstone close up), `lava`, `slot`, `tunnel`, `blasted`,
`mixed`, `mouth`.

```
cargo run --release -p foreplay-caves --features render --bin caveshot -- cavern OUT.png
```

**Cost.** 5 to 12 s for a room or 30 m of cave at a 0.10 m cell on 4 cores, about 40 s for a hero
room at 0.05. Cook once and keep the result in a file
named after `cook_id()`, which changes with this crate's code, as `foreplay-showcase`'s
`cave/file.rs` does; it is not a per-frame job. `cell` sets both cost and detail.

**In the editor.** RockForge's Cave and Tunnel previews cook with this crate. **Not here yet:**
digging while the game runs, and the editor's terrain-bound cave, which still uses
`foreplay-terrain`'s `RockCaveField`.
