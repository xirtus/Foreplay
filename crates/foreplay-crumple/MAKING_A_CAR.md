# Making a car

A car is one file, `src/<name>.rs`, and one word in the `garage!` list in `src/lib.rs`. The island,
the driving system, the tests and the films find it from there.

Give it a cloth name of our own. No maker's names, model names, badges or logos in code, file names,
commits or pictures, and no reference pictures or measured drawings in the repository.

## Start from the nearest one

| Like | Copy from |
|---|---|
| a body that is one smooth shape: vans, wedges, hatchbacks, round cars | `twill.rs`, `calico.rs` (`works::Hull` over a signed distance function) |
| a low car with crisp folds, a rail cage, an engine of one or two rows, reclined seats | `lame.rs`, `chiffon.rs`, `tulle.rs`, `organdy.rs` (`wedge::Drape` through a few lines along the car, `wedge::Cage`, `Legs`, `Mill`) |
| a low car with the engine in the middle and a tube frame | `taffeta.rs`; `georgette.rs` is a new skin over the same frame, engine and cabin |
| a big car on a frame with a vee-eight in front, a pickup | `brocade.rs`, `corduroy.rs` (`works` has the vee-eight) |
| a two-door with the engine in front, hardtops and coupes | `denim.rs`, `gingham.rs`, `paisley.rs` (`tailor` for the skin, `chassis::Coupe` for the shell, `hardtop::Cut` for the cabin and doors) |
| a small or large saloon with struts or trailing arms, one exhaust | `houndstooth.rs`, `melton.rs` (`running`: `struts`, `trailing`, `single_exhaust`, `stiffen`); four framed doors are `hardtop::Cut::behind`; a door zone that reaches over the glass gives a two-door frames, see `houndstooth_v2.rs` |
| a coupe with a pickup bed | `madras.rs`, `batik.rs` (`hardtop::Cut::bed`, `Coupe::open_back`) |
| a two-seater with the engine behind the seats | `velvet.rs`, `charmeuse.rs` (`tailor`, `chassis::Mid`, `chassis::Coupe::outline`) |
| the cabin of an American coupe: pleated chairs, clocks with figures, drilled spokes, console | `muscle.rs` (`Chair`, `Clock`, `spokes`, `Helm`, `console`) |
| doors that swing up | `damask.rs`, `charmeuse.rs` |
| an open two-seater with a long nose | `roadster.rs` |
| a bus or a truck on a ladder frame, dual rear wheels, gear that moves | `hopsack.rs`, `gauze.rs` (truck cab), `nankeen.rs`, `worsted.rs` (bus), `buckram.rs` (cab over the engine); `heavy::Gang` is both axles with springs, brakes and tyres |
| a modern car, front-wheel drive, welded shell, plastic bumper covers | `poplin.rs` |

`works.rs` has what cars share: seats, steering, bumper blades, box beams, cast and pressed wheels, bright lines
(`bead`, `rim_of`). `running::wrap` bends a chrome bumper round a nose or tail from one section (`round_face`).
`kit::Tyre` cuts the tread. Add to them rather than copying a second time.

## Order of work

1. **Measure.** From a square side photo: scale by the wheelbase, note `x` behind the front bumper
   and `z` above the road for the outline, arches, shut lines and windows. Then front, rear and
   interior from other photos. A table of numbers first, code second.
2. **Skin.** `nose`, `tail`, `flank`, `crown` as tables, joined with `smooth_max`. Look at it from the
   side beside the photo before going on: a wrong outline can't be saved by parts.
3. **Cut** hood, doors, lids, windows, lamps and arches out of that one skin, so that every gap is even.
   `hem` folds the edges. `rides` puts on stripes, two-tone paint, seals and bright trim.
4. **Inside**: rails, floors, posts, crossmembers, engine, gearbox, axles, tank, exhaust, seats, dash,
   dials, wheel, pedals, casings. About 200 to 250 parts.
   Seats: finish them `Leather`, or `Cloth` with `seat` in the name, and the grain or weave comes by itself.
   Stitches are a mesh of their own that rides on the seat, so they crumple with it:
   `stitch::rows(&seat, |p| (p.x - middle).abs() - 0.15, |_, n| n.y > 0.1, 0.0065)` sews both sides of the
   line where the function is zero (metres), wherever the second function allows; then
   `b.rides("front seat stitches ~", rows, Finish::Lining, 0.02, "front seat cushion ~")`.
   `stitch::piping` lays a piped edge the same way. `family::chair` has both seams already.
   Lamps: a headlamp is a `Mirror` bowl, a bulb and a cover in `Fluted` (ribs that bend the light) or
   `LampGlass` (clear, for newer cars); draw no ribs of your own. A coloured cover over a real bowl is
   `RedLens` or `AmberLens`. A solid lens is `Red`, `Amber` or `White` with `lamp`, `marker` or
   `reflector` in its name, and the moulded prisms come by themselves.
5. **Joints**: `weld` for sheets, `bolt` for what comes off (hinges, latches, engine mounts, axles).
6. `weighs` and `drives` in `CAR`, from published figures.

These names mean something to the driving system: `hood`, `bonnet` or `front lid`; `boot lid`, `tailgate` or
`engine lid`; `front door ~` or `door ~`; `front bumper cover`, `rear bumper cover` (or without `cover`);
`front tyre ~`, `rear tyre ~`; `windscreen`, `rear window`, `front door glass ~` (or `door glass ~`);
groups `front ~ corner` and `rear axle`.

Doors, hoods and lids open by those names too, with whatever is fastened to nothing but them. The usual
way: doors at their front edge, `hood` at the screen, `bonnet` and `front lid` at the nose, the rest at
the top of their front edge. A car that does it differently (gullwings, a canopy, rear doors hung at the
back) gets a line in `odd` in `src/live/doors.rs`. A frame under a panel is called `hood frame`,
`boot lid frame` and so on, or it stays behind. Look at it: `crumple live SKY.hdr out.png --car NAME
--open all --until 0`.

## What went wrong before

- `mat`, `carpet` or `floor` in the name of a `Cloth` part gives it a pile, `seat` the coarse weave, anything else is canvas.
- Only `sheet`, `caged` and `lump` parts can be welded or bolted, not `rides` or `inner`.
- A post or rail closer than about 4 cm to the skin pokes out where the skin curves.
- A headlining needs to clear the roof bows.
- A rigid shaft from engine to axle props the car up in a crash: make it `inner`.
- Straight frame rails don't buckle: give them a kink ahead of the cabin.
- Heavy ones need big bolts: 140 kN and up at axles, engine and cab, or a wall strips the frame bare.
- `Finish::Tyre` is for the four road wheels only: the driving rig takes whatever has it for one. Inner
  duals, dollies and spares are `Rubber`.
- Whatever stands foremost must be a `sheet`, or the wall meets nothing that folds.
- Dark inside? `--expose 2.5` opens the camera; it adds no light.
- Clippy refuses 3.14, 0.318 and other near-constants in tables.
- Chrome on everything looks like a toy. Paint, rubber and matte black do most of the work; tyres are matte.

## How it comes apart

`Strip::of(&CAR)` works out by itself how a car is taken apart: from the part names, what welds and
bolts them, and what stands in the way. Help it like this:

- Use the names a mechanic would, the thing last: `front bumper cover`, `lower arm ~`, `front door glass ~`.
  Numbers go after the thing: `crossmember 2`.
- Make each part one that is sold on its own: cover, foam, beam and bracket, not one `bumper`.
- Say truthfully what holds it: `bolt` for real bolts and hinges, `weld` for spot welds, `rides` for what is
  clipped or screwed onto another part.
- Read the result with `crumple book --car NAME`. A part that comes off at a silly moment needs its words in
  `USUAL` in `src/strip/rules.rs`, or a line in `its_own` when only this car does it so.
- `cargo test --release -p foreplay-crumple --test strip` takes every car apart and puts it back.

A second, closer drawing of a car goes beside the first: `NAME_v2.rs`, called `NAME-v2`. It uses the lines of
the first in `strip/rules.rs` and `live/doors.rs` until it has its own.

## On two wheels

- One file in `cycles/` and its name in `shed!`. `cycles/kit.rs` has tyres, laced wheels, chains, discs,
  finned barrels and cables; `moto.rs` forks, bars, callipers and cast wheels; `pedal.rs` bicycle parts.
- A laced wheel folds: its tyre is a sheet, the rim and spokes ride on it, and `lace` ties it to
  a hub of its own. A cast wheel is a lump; bolt to its casting, not to the group `front wheel`.
- Start the name of what turns with the bars with `front `, `fork`, `bar `, `handlebar`, `headlamp` or `stem`.
- Measure `Fit` on the grips, pegs and seat as drawn; `tests/cycles.rs` checks that a rider reaches them.
- A mudguard needs real sides: rows squeezed to nothing tear themselves apart in the solver.
- One at a time: `BIKE=NAME cargo test --release -p foreplay-crumple --test cycles`.

## Look and check

```sh
cargo build --release -p foreplay-crumple --features render
target/release/crumple still SKY.hdr car.png --car NAME --samples 12 --size 960x540 --eye 2.9,1.35,4.0 --at 0,0.84,-0.95 --fov 37
CAR=NAME cargo test --release -p foreplay-crumple --test cars one
target/release/crumple live SKY.hdr wreck.png --car NAME --velocity 0,0,14
cargo test --release -p foreplay-crumple
cargo clippy -p foreplay-crumple --all-targets --features render
```

`x` is left, `y` up, `z` forward, metres, the front axle at `z = 0`. SKY is any equirectangular `.hdr`,
for example `kloofendal_48d_partly_cloudy_puresky_4k` from Poly Haven (CC0). Look from the front corner,
square from the side, the rear corner, the driver's seat and from under the hood
(`--without hood`), and with the doors open (`--open 1`). A picture to show: 36 to 40 samples at 1500x860.
