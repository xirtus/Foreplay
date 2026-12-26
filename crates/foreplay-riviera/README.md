# Riviera

The harbour town of Fernbank Island, grown piece by piece with Polymour's kits: real pieces, each a closed solid of
one stuff, that come apart like any landmark.

| Card on Bouquet's shelf | What it grows | Settings |
| --- | --- | --- |
| `riviera.fountain` | steps, carved basin, tile floor, dolphins or a leafy column, shell bowls | width, height, middle, basin, bowls, steps, rim, carving, age, colour |
| `riviera.boat` | rowing boat, fishing boat, runabout, sloop, motor yacht, plank by plank | what, size, paint |
| `riviera.jetty`, `riviera.boathouse` | trunks with weed to the tide line, beams, braces, boards; a boathouse with its doors | length, width, head, height |
| `riviera.quay` | bays of quay for a level to bend along its shore: slabs, coping, sea wall, water steps, ropes and nets | bay, length, height |
| `riviera.paving` | a square with a sun of green stone, a lane, limewashed square and treads | what, radius, length, width |
| `riviera.beach` | surf hut with its cafe, watchtower, board rack, lounger, towel | what, size, paint |
| `riviera.hall` | a round hall all of glass where tunnels meet: dome or drum, glass floor, necks cut to the curve, rings of light, benches | roof, radius, three tunnels |
| `riviera.tube` | glass rings with light at their root, steel frames, benches, collar, cradle and pillar of a glass tunnel | part, size |
| `riviera.sea_door` | the way down to it: a house of timber and steel over a stair, and a vaulted passage | part, long, low |
| `riviera.hospital` | a small hospital to walk into: waiting room, doctor's room, ward with six beds, operating theatre, staff room, porch; `hospital::spots()` lists every seat, bed and way, `hospital::blocks()` what nobody walks through | forecourt, footing |

`kinds::stock(&mut shelf)` puts them on the shelf. `Grown::native` holds a `Fountain` with its `BuildingModel`, the
still water, and the lines along which water falls. `bake::bake` turns a model into one mesh with the light that corners
lose already in it.

## A level names roles, not shapes

Fernbank's level code only says where "harbour.fountain" stands. `crates/foreplay-showcase/data/riviera.json` says which
card and which settings that is. To try another builder or another look, change that line.

## A picture in seconds

```
cargo run --release -p foreplay-riviera --example coastshot -- OUT.png --what harbour
cargo run --release -p foreplay-riviera --example coastshot -- OUT.png --what town --at 0,1.2,0 --from 20,12,5
```
