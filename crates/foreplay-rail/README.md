# foreplay-rail

Railways made of their real parts, drawn by code. Nothing here comes from anybody's 3D files.

| Part | Where | What you get |
|---|---|---|
| Line | `alignment::Alignment` | a smooth line through points, or laid over land with a steepest grade; `at(distance)` gives a frame |
| Track | `track::TrackSpec::{express, subway}` | rails with worn heads and bolted joints, sleepers, chairs or spiked plates, broken stone, three levels of detail |
| Wheels | `bogie::WheelSpec`, `wheelset` | coned tread, flange, tyre, spoked, plate or wooden centre, axle |
| Bogie parts | `axlebox`, `leaf_spring`, `coil_spring`, `brake_block` | single parts, for a truck of your own |
| Bogie | `BogieSpec::grand_express()` | the whole thing; `pose(rolled)` turns the wheels |
| Locomotive | `engine::EngineSpec::moire()` | a four-cylinder compound express engine, 1,300 parts: boiler, cab with every valve, rods and valve gear that move as real links do (`motion::Gear`) |
| Tender | `tender::build("DAMASK")` | riveted tank, hopper with 3,100 lumps of coal, two bogies |
| Carriages | `carriage::Shell` | a 19.4 m teak car on two bogies with any row of windows, vestibule doors, bellows, gas or oil fittings below and a domed roof; `carriage::pose` turns bogies and wheels |
| Rooms | `rooms::{dining, sleeping, saloon, van}` | whole cars fitted out: 42 laid places; six rooms by day or made up for the night with washrooms and a corridor; a drawing room with a piano; a smoking room with books |
| Furniture | `furniture` | buttoned sofas and armchairs, dining chairs, laid tables, curtains with braid and tassels, lamps, piano, washstand, beds |
| Lettering | `letters::raised` | raised roman capitals |
| Looks | `look::shade` | about forty finishes (rusty rail, varnished teak, brass, velvet) worked out from a formula at any point |

Axes: `x` left, `y` up from the top of the rail, `z` ahead, metres.

## Laying a line

```rust
use foreplay_rail::{alignment::Alignment, track::{Detail, TrackSpec, bay, bays, rails}};

let line = Alignment::straight(12.0, 30.0);
let track = TrackSpec::subway();
// one sleeper with its stone, repeated; six different ones so it does not look stamped
let kinds: Vec<_> = (0..6).map(|k| bay(&track, k, Detail::Near)).collect();
for (kind, place) in bays(&track, &line, 0.0, 30.0, 6) {
    let _ = (&kinds[kind as usize], place);
}
let steel = rails(&track, &line, 0.0, 30.0);
assert!(!steel.placed.is_empty());
```

## Pictures

`cargo run --release -p foreplay-rail --features render --bin railshots -- SKY.hdr OUT_DIR bogie,subway-track,engine,engine-gear,engine-front,engine-cab,engine-rear`
and `car,car-end,furniture,table`; rooms: `dining,dining-table,sleeping-day,sleeping-night,corridor,washroom,saloon,smoking`
with `--lamps 5 --gain 0.28 --exposure 3` (lamplight at dusk).

The sky is any equirectangular `.hdr`. `--raw` also writes light, own colour and normals for a denoiser.
Not real time and not yet in the game.

## Sources for sizes

- European rail about 45 kg/m in chairs and American 100 lb rail on tie plates: standard sections of the time.
- Gauge 1435 mm, back to back 1360 mm.
- Coach bogie: 2.5 m wheelbase, 0.97 m wheels, as under the long sleeping cars of the 1890s.
- Carriages: 19.37 m long, bogies 12.5 m apart, room plans of the long sleeping and dining cars of the 1880s and 90s. The decoration is our own.
- Locomotive: published leading dimensions of the French four-cylinder compound Atlantics of 1900 (2.04 m drivers,
  340 and 560 by 640 mm cylinders, 16 kg/cm2), and photographs. The name, number, lettering and details are our own.
