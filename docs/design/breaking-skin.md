# Skin and flesh that break, and blood

Crate `foreplay-rive` (MPL-2.0, needs only `bevy_math`): layers of a body that teeth, blades
and hands cut, peel and tear, and the blood that comes from every break. It knows nothing of
animals, so a person, a creature or a monster can use it.

```rust
// A round patch of the posed body; `surface` finds its skin near a place: where, facing where.
let hide = Sheet::patch(Stuff::HIDE, [middle, out, along], 0.30, 0.006, surface);
let wall = Sheet::patch(Stuff::WALL, [middle, out, along], 0.30, 0.006, surface_below);
let mut wound = Rive::new(vec![hide, wall]);
let mut blood = Blood::new(1.0); // 1 while the heart beats, 0.1 to 0.2 soon after death

let lip = wound.sheets[0].grip(teeth, towards, 0.017);   // what the teeth get hold of
wound.shear(0, from, to);                                 // cheek teeth or a blade
wound.step(dt, gravity, &holds, &free);                   // pull with `Hold`s
blood.from(&wound.broke());
blood.step(dt, &wound.sheets.iter().collect::<Vec<_>>(), down, &ground);
```

`shear_on` cuts between two places of the patch as it was when whole, `sever` bites a piece
right round, `eat` takes a piece that came off, `crumbs` takes loose shreds.

## What it does

- **Skin does not rip from a cut.** Its fibres turn into the pull and the end of a cut only
  rounds off, so it has to be sheared. Muscle splits from the end of a cut on.
- **A cut gapes by itself**, because skin is stretched a little on the body.
- **Skin peels off the flesh** when the loose white web between them gives way.
- **Every break bleeds.** Blood gathers, runs down over the skin as it hangs at that moment, in
  threads that run together, leaves a film, and drips from edges to the ground.

## Thick flesh

Skin is a sheet; muscle is thick. `Meat` fills a piece of the body with places about 1 cm apart,
each with the way its fibres run, tied to those round it:

```rust
let mut meat = Meat::fill(Grain::MUSCLE, (low, high), 0.011, |p| Some(Bit { at: p, fibre, muscle, bone, fast }));
meat.shear(middle, out, along, [0.06, 0.05]);      // cheek teeth
let held = meat.grip(teeth, 0.036);
meat.step(dt, gravity, &holds, &free);             // the head pulls
if meat.loose(tip) { meat.eat(tip); }
let raw = meat.raw_from(&voxels);                  // its surface: where, facing where, torn or not
```

It stretches far along its fibres and splits soon across them, so it comes off in strips; it
parts easily between two muscles, and lets go of the bone when pulled hard enough. In the tests a
block breaks at 60 % along its fibres and at 18 % across. `snap` bites through what still leads
to a mouth, `sever` takes a piece out as the flesh was at rest.

What lies where in a zebra, horse, deer or cow says `foreplay_fauna::unlace::Under`
([carcass.md](carcass.md)).

## In a scene

`foreplay-fauna`, `cargo run --release -p foreplay-fauna --example carcass -- FOLDER first 1120 12 630`:
a lioness opens a whole zebra in six bites (`examples/carcass/first.rs`). `Walker::feeds_so` puts
her teeth where the script says; `Opening::just` keeps the guts where the whole wall held them.
`TRY=1` only works the movement out and prints how far teeth, skin and wall go from picture to
picture; `ROUGH=1`, `NET=0.008` and `SHOTS=from,to,step` make it quicker, `PEEK=1` shows what lies
under the bite.

View `haunch` goes deeper: she tears the meat off the thigh, down to the bone, in two bites
(`examples/carcass/haunch.rs`). `BARE=1` leaves her out, `PLACE` and `DEEP` move and size what was
eaten before, `LOOK=out,up,along,height,rise` moves the camera.

## Where the numbers come from

| What | Source |
| --- | --- |
| A cut in skin blunts and does not run; strength and stretch of skin | Yang and others 2015, [PMC4389263](https://pmc.ncbi.nlm.nih.gov/articles/PMC4389263/) (rabbit; human values quoted there) |
| Pig muscle breaks at 1.65 times its length along the fibres and 1.15 times across; how stiff it is | [Takaza and others 2013](https://www.tara.tcd.ie/items/934dd53d-88ee-496b-9ccc-e8cbd8af16ab) |
| Lions enter at the soft skin of the belly and shear it with their cheek teeth | [Lion Research Center, University of Minnesota](https://cbs.umn.edu/lion-research-center/all-about-lions/foraging) |

## What is still a guess

Thickness and natural stretch of zebra belly skin, how hard the web under it holds (150 N for a
metre of width), all values of the muscle wall, how much blood a torn place gives, and how fast
that fades. No free measurement was found.

## Limits

- The body under a patch has to lie still. Following a moving one is next.
- Two layers of about 4,000 moving points each run ten times slower than real time. A game uses
  a patch of some hundred points, or works the scene out beforehand.
- No clotting beyond the fading of the flow, no scabs, bruises or healing.
