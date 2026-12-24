# The valley of Giza through five thousand years

Crate `foreplay-giza`, plugin `giza-valley`. One number, the year, moves everything: which stones
stand, how the sand lies, where the river runs, how white the casing still is and which star is over
the north. Most of the work is done by other engine parts; this crate brings them together.

| Part | Where | What it does |
|---|---|---|
| Dates | `history.rs` | building, burial, digs, casing carried off, the arm of the Nile, words for each age |
| Land | `examples/giza_bake/land.rs` | SRTM heights worked over by TerrainForge |
| Stones | `stones.rs`, `examples/giza_bake/lay.rs` | about 580,000 blocks, each with the year it was laid and the year it was taken |
| Sand | `drift.rs`, `examples/giza_bake/sands.rs` | 18 ages blown in by the `dunes` solver; in between they are blended; storms run the solver live |
| River, fields, palms, boats | `valley.wgsl`, `cover.wgsl`, `green.rs` | flood by season until 1964, then the dam |
| Sky | `stars.rs`, `stars.wgsl` | precession (Vondrák 2011), own motion of each star, sun by latitude, season and hour |

Metres from the middle of the Great Pyramid, x east, z south, height above its pavement. The wind works
on a square of 1024 cells of 2.5 m; the land all round is 512 cells of 32 m.

## Use

```rust
let pack = Pack::read(&std::fs::read("valley.bin")?).ok_or("not whole")?;
let ages = Ages::read(&std::fs::read("sands.bin")?).ok_or("not whole")?;
let mut drift = Drift::new(ages);
let mut valley = Valley::new(&device, &queue, format, samples, pack);
valley.at(&queue, Then { year: 700.0, season: 318.0, hour: 8.6 });
drift.go(700.0);
drift.storm(0.10); // ten centimetres of new sand, blown where the wind takes it
```

- Files: `cargo run --release -p foreplay-giza --example giza_bake -- DIR` (about seven minutes).
- Pictures: `--example giza_views -- DIR OUT 960x600 name:700+6:310:8.6:425,13,392,335,9,434,48` is year,
  season in degrees from spring, hour, eye (up is over the ground), what it looks at, angle. `700+6` lets
  six steps of a storm blow, `700/20` a wind that takes sand away.
- Browser: `sh crates/foreplay-giza/web/build.sh OUT`, then serve `OUT`.

Years count without a break: 1 BC is 0, 2560 BC is -2559.

## What is known and what is ours

- Known: places and sizes of the pyramids, temples and Sphinx, years of building within about fifty,
  the digs of Thutmose IV and the Romans, of 1818, 1859 and 1925 to 1936, the casing taken in the 1300s, star places.
- Ours: depth of the sand between those dates, shapes of single tombs, how the hill in the south
  stands, where fields and palms are. The hill is a little higher than the real one.
- Left out: the modern city, roads, people. The Milky Way is modelled, and the moon is always full and
  opposite the sun, so that nights can be seen. The Sphinx changes from whole to worn in 1378, while it
  is buried.

Data and terms: `crates/foreplay-giza/data/README.md`. The stars come from the HYG database (CC BY-SA 4.0).
