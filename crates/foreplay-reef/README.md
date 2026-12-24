# foreplay-reef

RockForge under water. Reef rock is built, not broken: coral heads grow on dead coral heads, the
sea eats hollows under them, borers make holes, crusts grow over it all. No scans, no textures.

```rust
let rock = reef_rock(&ReefSpec::new(Form::Arch, Vec3::new(4.0, 3.0, 2.0), 7))?;
```

| Form | What it is |
|---|---|
| `Block` | a free-standing bommie, narrow at the foot. A tall size makes a pinnacle |
| `Ledge` | shelves over hollows for a drop-off. Its back, -z, goes into the slope |
| `Arch` | a swim-through along z. `ReefSpec::way_through()` gives the opening, which stays clear |
| `Rubble` | broken coral and cobbles on sand |

## Corals and sponges

```rust
let kind = Coral::Table;
let table = coral(&CoralSpec::new(kind, kind.usual_size(), 7))?;
```

`Staghorn`, `Table`, `Brain`, `Boulder`, `Plate`, `Pillar`, `SeaFan`, `Plume`, `TubeSponge` and
`BarrelSponge`. Branches grow from their ends towards the light, fork, and give way to each other;
massive corals swell; brain valleys are drawn by the look at one even width. `usual_size()` is that
of a grown colony. `uv.x` is 1 where a coral grows and 0 where it is old. For the two that sway
(`Coral::sways()`) it is the way from the root, 0, to the far edge, 1: bend by its square.

## Corals on rock

```rust
for c in settle(&rock, &SettleSpec { seed: 7, ..Default::default() }) {
    // draw colony `c.pick` of kind `c.coral` at c.at, c.turn, c.scale (in the rock's own space)
}
```

More `thick` adds corals and moves none, and `settle_where` leaves chosen parts of the rock bare.
`kinds` in the spec says how much of each kind.

Every kind has its light and its slope: tables and staghorn on lit tops, plates on shoulders, fans
on walls and across the current, sponges in the shade. Each keeps to its patches, big colonies
come first, and nothing settles where its crown has no room. Grow two or three of each kind and
draw them as instances.

## Cold water

`cold_rock(&ColdSpec::new(ColdForm::Pinnacle, size, seed))`: granite from `foreplay-quarry`, as a
`Boulder`, a broken `Block`, a `Pile` or a `Pinnacle`. The look grows pink crust, turf, barnacles
and gardens of small anemones on it, and leaves its foot bare where sand scours it.

## On the shelf: pick, paint, change

`foreplay_reef::kinds::stock(&mut shelf)` puts four reef rocks, four cold rocks and ten corals on
the shelf of `foreplay-bouquet`, each with its dials: size, height, colour, and for a reef rock how
many corals grow on it and which. Its corals come as parts of the rock, so they go where it goes.
`foreplay_quarry::kinds::stock` does the same for eight stones on land. A saved plan can be drawn:

```
cargo run --release -p foreplay-reef --features render --bin reefshot -- OUT.png --depth 7 \
  --eye 0,2.4,6.2 --target 0,.5,-2 --fov 55 --plan crates/foreplay-reef/plans/reef-garden.json \
  --wider 1.5 --thick 1.6
```

## What comes back

| `Piece` field | What it is |
|---|---|
| `lods` | closed meshes, finest first, at the numbers of triangles in `ReefSpec::triangles`. The vertex is `foreplay_quarry::Vertex`: `uv` = crust, share of the light from above; `aux` = openness |
| `solid` | signed distance in open water on a coarse grid: stops divers and fish, lets them through an arch |
| `footprint`, `top` | distance along the sea floor, and height of the top, for sand and plants |
| `kind` | give it to the look |

**Look.** Paste `foreplay_quarry::ROCK_LOOK_WGSL`, then `REEF_LOOK_WGSL`, and call
`reef_look(ReefAt) -> ReefSkin`: colour, normal, roughness and cover. It binds nothing. Pink stony
algae grow in the light, sponges under ledges, turf in between, sand on level places. Water,
caustics and fog are the game's own.

**Pictures.** `reefshot` is a small path tracer with its own sea:

```
cargo run --release -p foreplay-reef --features render --bin reefshot -- OUT.png \
  --eye 0,1.6,7 --target 0,.9,0 --fov 48 block:3,2.2,2.6:4:x=-2.6 arch:4,3,2:5:x=1.8
```

**Cost.** 6 to 8 s a big piece on 4 cores, 3 s for rubble (`--example cook_time`). A coral takes
0.1 to 3 s, plates and tables 7 to 9 s, cold rock 12 to 17 s. Cook at load or bake; it is not a per-frame job. Not timed on a real graphics card yet.
