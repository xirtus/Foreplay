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
| Train | `train::Train::grand_express()` | engine, tender and six cars on a line: `at(line, s)` stands every vehicle on its bogies; `train::puffs` gives the smoke and steam of a train that has come this far |
| Taking apart | `apart::Apart::new("moire", &engine.opened(), &pose)` | every part as a `strip::Piece` with what it hangs on; `foreplay_crumple::strip::Strip` gives order, tools and time, `at_time` and `drawn` show it part of the way; book `"damask"` does the tender and the carriages; pictures `engine-apart`, `tender-apart`, `dining-apart`, `sleeping-apart`, `saloon-apart`, film with `--frames N` |
| Taking apart by hand | `bench::Bench::new(stock)`, `bench::Shop` | the same for a game: a model with one bone for each piece, what has to come off first, the pieces on their way out and back; small enough to keep in a file. In the game: stand beside a vehicle at a station, O opens it, E takes off or puts back what one looks at, O again does all of it; the train waits |
| Riding | `ride::Running`, `ride::Plan`, `ride::Cars` | a train that runs from stop to stop or by hand; a floor plan with doors, read off any car's model; the moving cars as a floor and walls for people on foot |
| Works | `works` | `seek` finds a way over land that needs little digging, `Works` shapes cuttings, banks and drains, `viaduct` builds stone arches where a bank would be too high |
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

In TerrainForge country with Flora's trees (feature `country`; needs `libudev-dev` and `libasound2-dev` on Linux):
`... --features country --bin railshots -- SKY.hdr OUT_DIR viaduct --head 1230 --along 40 --off -70 --up 12`.
`map` and `run` are the other views; `--frames N` films the train going by.

The sky is any equirectangular `.hdr`. `--raw` also writes light, own colour and normals for a denoiser.
Not real time and not yet in the game.

## Sources for sizes

- European rail about 45 kg/m in chairs and American 100 lb rail on tie plates: standard sections of the time.
- Gauge 1435 mm, back to back 1360 mm.
- Coach bogie: 2.5 m wheelbase, 0.97 m wheels, as under the long sleeping cars of the 1890s.
- Carriages: 19.37 m long, bogies 12.5 m apart, room plans of the long sleeping and dining cars of the 1880s and 90s. The decoration is our own.
- Locomotive: published leading dimensions of the French four-cylinder compound Atlantics of 1900 (2.04 m drivers,
  340 and 560 by 640 mm cylinders, 16 kg/cm2), and photographs. The name, number, lettering and details are our own.

## Riding

`Running::step(line, driver, dt)` moves the train; `Driver::Itself` goes from stop to stop, `Driver::Hand` takes a regulator and a
brake. Pull, brake and how fast they change come from `Pace` (`express()`, `metro()`). A line may be round (`Alignment::around`,
`round_over`), and `s` may be set at any time.

Each tick: keep the old frame of every car, step the train, stand the cars (`Train::running` rocks them on their springs), take
along whoever is on board (`Cars::carry`), work the doors (`Cars::work_doors`), then let people take their own step against
`Cars::floor_below` and `Cars::push_out`. `Cars::on` says in which car someone stands. Another train needs only a `Plan`:
`Plan::of(model, lo, hi, floor, keep)` reads it off the model, or start from `Plan::new` and `fill` it. Doors come with the model
(`Model::hang`), and `Door::moved` turns or slides their bones. The same steps always give the same ride.
