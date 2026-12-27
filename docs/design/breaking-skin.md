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

## A bite anywhere on any animal

`foreplay_fauna::wound::Wound` puts skin, flesh and blood together on any four-legged animal, at any
place, while it stands, runs or is dragged. Everything is worked out on the body at rest and drawn
where its bones and its drawn skin are now.

```rust
// Once per animal, beforehand:
let (under, body) = (plan.under(), plan.grow(0.012));
// Where the teeth close; on a thread of its own, it takes about a second:
let mut wound = Wound::at(&plan, &under, &body, &pose, teeth, jaw, 4.0 * jaw, Detail::GAME);
wound.bites(teeth, head_turn);            // or `holds`: fangs only, holes that bleed
// Every picture:
wound.step(time, &pose, Some((teeth, head_turn)), &ground);
let layers = wound.layers();              // triangles by tissue, with colour and wetness
// Pulled about three jaws away, the piece is off:
if wound.loose() { let grams = wound.eats(); } else { wound.lets_go(); }
```

- The first bite takes skin: most of the way round when it is strained, the rest further out. The
  next at the same place takes flesh. `jaw` is the width of the mouth in metres.
- Leave the vertices in `covered()` out of the whole animal: the wound draws them.
- `Detail::GAME` has about 700 points of skin and up to 800 of flesh. On two threads of a cloud
  computer without a graphics card it takes 10 to 20 ms to move and mostly 5 to 10 ms to draw (25 ms
  on the thin top of a zebra's neck). `Detail::FILM` takes about half a second.
- `tests/wound.rs` bites a deer, a zebra, a boar, a wolf and a cow at belly, throat, nape, haunch and
  shoulder. Pictures: `--example carcass -- OUT.png bite-deer-haunch 720 10 540`.

Guesses: skin is as thick for an animal's size as a zebra's, and peels off more easily where it is
thin. Animals with paws have rods for bones. Hoofed ones have a horse's, moved inwards until 9 parts
in 100 of the thigh bone's length of muscle cover it, 5 for the upper arm.

## Making its pictures and films

All in `--example carcass` (`cargo run --release -p foreplay-fauna --example carcass -- OUT VIEW
WIDTH RAYS HEIGHT`), drawn on the processor. Look first at 800 by 450 with 10 rays.

- One bite, a still: `OUT.png bite-deer-haunch 960 20 720`, any animal and place that `bite.rs` names.
- A film: `OUT` is a folder and the view is `hunt`, `first`, `hauls` or `haunch`. `SHOTS=from,to,step`
  picks pictures, and those already there are kept, so a stopped film goes on where it was. The
  haunch: `LOOK=1.15,0.80,0.20,0.58,0.165`, 159 pictures of 1120 by 630 with 16 rays, an hour or
  more on four cores.
- `TRY=1` prints how far mouth and meat move from picture to picture, in a minute and a half. Read
  that before drawing: a value that jumps up for one picture is a jerk.
- To a video: `ffmpeg -framerate 24 -i FOLDER/%04d.png -vf hqdn3d=1.5:1.2:3:3 -c:v libx264 -crf 21
  -pix_fmt yuv420p -movflags +faststart film.mp4`. Then `ffmpeg -i film.mp4 -vf mpdecimate -f null -`
  counts fewer pictures than went in when some repeat.

What went wrong before, so look there first:

- The patch must be fastened to the skin as it is drawn. Muscles bulge it by 5 to 10 mm, and a
  patch on the resting body lies under it.
- Bones scaled from a horse came out through a deer's thigh. `Under` sinks them; check their depth
  in millimetres when a new animal is added.
- Skin and flesh that were swallowed must have no size left, or they float beside the wound.
- Tests do not see a wrong colour, a bald strip or a dark seam. Look at the picture, enlarged.

## On people

`foreplay-showcase/src/play/gash.rs` cuts a patch out of a person's drawn skin, pulls it, lets it
bleed and keeps the finished shape: about 5,000 corners, each fastened to a triangle of the skin, so
the wound goes with every movement at the price of drawing it. It takes about two seconds on a thread
of its own, once for each wound and again when the blood is washed off and when it has dried.
`Stuff::HUMAN` has the measured thickness of a person's skin. `marks.rs` says which injuries have one.
Pictures: `--example skin_stills -- OUT "arm:at=ulna.L,up=-0.13,yaw=90,tall=0.3,hurt=TornArm/0.02"`.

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

- A patch of its own (`Rive` alone) has to lie still. `Wound` follows a moving animal.
- Loose pieces keep out of a barrel in place of the body, so they may sink in a little.
- Two layers of about 4,000 moving points each run ten times slower than real time. A game uses
  a patch of some hundred points, or works the scene out beforehand.
- No clotting beyond the fading of the flow, no scabs, bruises or healing.

Blood on people is a layer with a thickness (`lies` in `gash.rs`), and its colour follows from that:
`darkness` holds how much light a millimetre of blood takes, measured with and without oxygen, and
how fast it turns brown. So a wipe of 0.02 mm is pale red and a pool of half a millimetre nearly
black, as in life. Scabs come at six hours and get darker as measured on people (sources in the
code). Guesses: the shapes of pools, streaks and flecks, a quarter of the blood without oxygen, and
how much red the brown part takes. One wound is 26,000 to 34,000 corners; people far away need less.
