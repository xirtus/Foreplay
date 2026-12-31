# Hunts: how cats, their prey and their wounds work

For whoever goes on with this. Eris decides who hunts whom and when, Fauna moves the bodies, Rainline
puts them on its ground and draws them.

| What | Where |
| --- | --- |
| Creeping, waiting, rushing, giving up; how long prey fights | `foreplay-eris/src/living/stalk.rs` |
| Leap, hold, fall, drag, tearing at the meal | `foreplay-fauna/src/gait/hunt.rs` |
| Bodies that stay out of each other | `foreplay-fauna/src/gait/solid.rs` |
| The bite itself: skin, fat, flesh, blood | `foreplay-fauna/src/wound.rs`, [breaking-skin.md](breaking-skin.md) |
| Hunts in Rainline | `foreplay-player/src/bin/rainline/wildlife.rs` (`catches`, `hauls`, `goes_round`, `eats`, `wounds`) |
| Wounds beside the game, and their triangles | `foreplay-player/src/bin/rainline/sores.rs` |

## Looking at it

- `cargo run --release -p foreplay-fauna --example grapple -- OUT puma deer` plays one hunt in seconds,
  draws it from three sides and says how many centimetres which part of the cat is in its prey.
  `tests/apart.rs` holds it to that. Run it for both sides: `SIDE=1` and `SIDE=-1`.
- `rainline --capture-wildlife OUT film-puma-deer` draws the whole hunt in Rainline, 24 pictures a
  second (also `film-puma-elk`, `film-lynx-hare`, `film-bobcat-hare`). Pictures that are there
  already are left out: make empty files for those you do not want, and it skips them. A stopped
  film goes on where it was. `RAINLINE_WILDLIFE_SIZE=1280x720`.
- `crates/foreplay-fauna/tools/steady.py FILM.mp4` finds a shaking camera.

## What was learnt

- Pushing bodies apart along the shortest way makes one slide along the other. `beside` moves it to a
  side or past an end, and stays with what it chose.
- Whether a point is inside a skin has to be counted along a ray. The nearest corner's normal lies.
- A foot's next place must not jump with a shove of the body: smooth the speed it is worked out from.
- A cat with prey in its mouth cannot turn on the spot, since the prey is in the way on both sides. It
  sets off the way it faces, goes straight on until the prey trails, and then turns in a wide curve.
  Told to turn at once, it wound round in two full circles.
- A foot beside dragged prey goes to the side its own shoulder is on (`beside_near`), never the
  shortest way out: from the far side the leg runs through the body. That took the forelegs from 6 to
  10 seconds in the deer to 1, in a drag of 25. And no foot goes further off than the leg is long.
- Try a drag for much longer than the first test does. Everything was fine for 6 seconds.
- Teeth look for skin where the wound last saw the body. Give the wound a step with the body's new
  pose before the first bite, or the jaws close on air after a drag.
- The skin round a wound takes no blood, so the blood has to run out before the patch ends.
- Blood in a coat is drawn hair by hair (`coat_material` in Rainline's `environment.wgsl`): thick
  between the tufts, thin on top. One even film over the hairs looks like a sticker.
- Fangs press the skin in while the flesh below stays: hide the flesh over such a dent
  (`dents` in `wound.rs`), or it shows as pale flecks in the blood.
- The ground held up only what hangs off a wound, but it also pushed the skin of a neck that had
  sunk into it, and tore the throat open. A place that itself lies in the ground stays there.
- On a hillside a fallen deer lay level, half a metre in the slope. It lies as the ground does now
  (`tumbles`), and each leg feels the ground under its own bones (`ground_at` in `gait/hunt.rs`).
- Drops drawn one by one look like beads. Those that lie are one puddle (`puddle` in `sores.rs`): a
  grid sums up how thick the blood is, and one skin with a round edge goes over it.
- A paw jumped 80 cm for one picture: a foothold that had moved was read as a speed (`finds` in
  `gait.rs`). Watch every leg's length in the game itself, not only in Fauna's tests.
- Raw meat is bundles of fibres, some 4 to 11 mm thick, with pale sheets between them
  (`raw_material` in the same shader); from three metres away only the thickest show.
- Leaves poked through the cat and hid what it did: plants go round every body (`pressed` in
  `environment.wgsl`, fed by `Wildlife::bodies`), and the camera knows that (`pressed` in `main.rs`).
- Nobody may be shoved out of the way faster than it could jump (`PUSH`): an elk that whirled round
  threw the cat aside at 11 m/s, and its elbow snapped.
- For a clear picture count every triangle between the camera and the teeth (`Stands` in `main.rs`).
- Springs blow up at 24 to 60 steps a second, small animals first. Try every movement at 1/24 s too.
- Measured times: a doe is held for about a minute, an elk for two (Wang and others 2015, Movement
  Ecology 3, 2). Big prey is bitten in the throat, small prey in the nape, and opened behind the last
  rib (Mountain Lion Foundation).

## Looking at it quickly

- Single pictures of a film: make empty files for all the others, `OUT/film-puma-deer/0000.png` to
  `1399.png`, then `RAINLINE_WILDLIFE_SIZE=1280x720 rainline --capture-wildlife OUT film-puma-deer`.
  Only the missing ones are drawn. The puma's film has 745: 0 to 170 leap and fall, to 265 the throat,
  to 525 the drag, then the meal. All of it takes 45 minutes on 4 cores.
- As a film: `ffmpeg -framerate 24 -i %04d.png -c:v libx264 -crf 18 -pix_fmt yuv420p film.mp4`, then
  `python3 crates/foreplay-fauna/tools/steady.py film.mp4` for shaking.
- On a hillside: `STEEP=0.3 FALLS=1.5 DRAGS=2 cargo run --release -p foreplay-fauna --example grapple --
  OUT puma deer`; `FALLS` is which way it lies, in radians. It prints how deep each lies in the ground.
  With 0.3 the doe is 6 to 7 cm in it at the worst moment, a slope of 0.6 gives 8 to 11 cm; it was 24
  and 55. With `STEEP=0.6 FALLS=3.1` the puma never reaches its deer.

## Guesses

Where the forepaws grip; how often it rests while it drags, and how far; how far apart the bites of a
meal lie, and how deep each goes.

## Everyone else who eats

Wolves, coyotes, foxes, bears and whoever comes to a carcass get a `Catch` too (`dines` in
`wildlife.rs`): once the other one lies still they go round to its belly and tear it open there,
one at a time. They have no hold and no drag. All of them open their jaws for it
(`Plan::with_jaws`).

To give another dog open jaws: lay a skull of its own kind (a scan, or a photograph from the side)
into its head by eye and nose, set the chin round the jaw bone, and tell `lip_at` in `dog_jaws.rs`
where its coat paints the lips. A chin that is too slim leaves the lower fangs in the air. Look at it
with `GAPE=0.5 DRAFT=1 portrait OUT.png coyote_lean-face`, beside a photograph of one that yawns.

An animal with teeth of its own kind has its own `Mouth`, as the bear in `bear_jaws.rs`: teeth, gums,
tongue and hinge in the millimetres of its scanned skull. Its `tip` must be where the head's bone
really ends (`SKULL.mm` of it), or the whole set of teeth comes out too small: a test measures that.
The bear's upper front teeth are missing in the scan; their length is a guess.

## Not there yet

Birds eat in Rainline without opening the skin. A pack's other wolves wait. An elk that lies down has
its antlers in the ground. Whoever goes home from a meal can walk through a boulder.
