# MrsDaisy handling lab

The lab compares stock input with a bounded post-handbrake countersteer assist at 120 Hz. The assist works through ordinary steering, gives near-full player input priority, fades at high speed and tapers to zero after 450 ms. The shared tire solver and drift judge still determine handling and score. Stock remains the default.

```sh
cargo run -p foreplay-gameplay --example mrsdaisy -- handling-compare > handling.csv
cargo run -p foreplay-gameplay --example mrsdaisy -- linked-drift --profile stock > stock.csv
cargo run -p foreplay-gameplay --example mrsdaisy -- linked-drift --profile countersteer > assisted.csv
```

`handling-compare` produces one row per trial and profile. Individual trials give four wheel rows per simulation tick, with requested and applied steering, contact height, compression, sidewall, slip work, water and field feedback. Retry starts from the same fixture and policy. Line up the two traces by tick. Recovery uses the last release and a 1.5-second measurement window. `settle_s` is the time to twelve consecutive ticks within 7° of the car's travel direction and 0.35 rad/s yaw, with three or more supporting wheels and speed of at least 3 m/s. A blank settle time means the run did not meet that condition in the window.

| Trial | Measured outcome |
| --- | --- |
| Stock asphalt linked drift | Both runs keep one link; the assist banks 92 points to stock's 93. Opposite-slip peak drops from 16.27° to 16.15°, settle time from 1.242 s to 1.192 s, and both leave at 17.6 m/s. |
| Spin recovery | Both runs register one spin, past 140°, and drive off straight at 10.1 m/s. Both miss the settle window. |
| Matched dry and wet contacts | The 2 mm film lowers initial grip from 0.925 to 0.813 and end speed from 17.29 to 14.19 m/s. The assist shortens settlement from 0.542 to 0.517 s dry and from 0.517 to 0.500 s wet. These lower-grip runs do not bank a link. |
| Unilateral curb | The SUV cleared the 14 cm step with 30 ticks of edge support and zero reported structural impulse. |
| Firm and muddy grade | On the same 12% grade, the firm run reached 16 m in 9.41 s (aired-down tyres roll harder). With mud beginning after the entry, the SUV stalled around 6.2 m with 0.479 m peak wheel sink and 0.432 m tire-observed rut depth. Inspect the soil load, rut and throttle traces before tuning a crawl preset. |

These are scripted fixture results. The comparison matrix repeated byte-for-byte on the same build. Use the assisted trace as a candidate for a human driving comparison. [MrsDaisy reference audit](mrsdaisy-reference-audit.md)

The scripts were timed again on 2026-12-23 for the tyres below: a locked or spinning tyre no longer holds the car sideways, so slides build and last longer.

## Tyres

`vehicle/tyre.rs`, on every car with four wheels. `cargo run --release -p foreplay-gameplay --example tyre_bench` prints the numbers.

- One curve over the combined slip. A tyre that spins or locks pulls straight against its slide, so gas swings the tail out and the handbrake needs no special grip number.
- Friction work heats the tread. Rubber and road share it by how long each stays in the contact: a locked wheel leaves most of it on the road, a burnout takes most of it into the tyre. Body and air warm up behind the tread, and pressure follows.
- Grip depends on tread temperature, pressure and tread left. Over standing water it also depends on speed and how deep the grooves still are.
- Tread is kept in 24 pieces round the wheel. A locked wheel grinds a flat spot, and the wheel thumps from then on. Worn through to the cords, the tyre bursts and the corner drops (`VehicleEvent::TyreBurst`).
- Gas and brake together at a standstill hold the wheels the engine does not turn, on cars driven by one axle.
- `Vehicle::tyres` has the live state, with `smoke` and `mark` for the renderer. `Vehicle::fit_tyres` changes the compound (`ROAD`, `SPORT`, `SLICK`, `ALL_TERRAIN`), `Vehicle::abs` turns the anti-lock brakes off, `Vehicle::air_c` is the day's temperature.

| Measured on flat dry asphalt | Apex GT | Vanguard V8 |
| --- | --- | --- |
| 0 to 100 km/h | 4.38 s | 5.96 s |
| 100 to 0 km/h, anti-lock | 32.9 m | 37.2 m |
| 100 to 0 km/h, locked | 38.2 m, 2.0 mm flat spots | 43.0 m, 0.9 mm flat spots |
| Most cornering | 1.15 g | 1.02 g |

A Vanguard burnout reaches 166 °C on the tread after 10 s and bursts a rear tyre after 169 s.

From publications: rubber and road properties, air cooling and flash heat (Mavros, [thermo-frictional tyre model](https://repository.lboro.ac.uk/articles/A_thermo-frictional_tyre_model_including_the_effect_of_flash_temperature/9224234)), hot-tread fade while drifting ([arXiv 2407.12989](https://arxiv.org/pdf/2407.12989)) and Horne's aquaplaning speed. Our own estimates: the wear rate, the smoke temperature, the grip windows of the compounds and the weight of a tyre from its size.

## Curbs, flat tyres, bare rims, tired suspension

`vehicle/corner.rs`, one `Corner` per wheel in `Vehicle::corners`. A sharp edge (kerb, pothole, rock) is an
energy budget: the air in the tyre takes what it can until the sidewall is squeezed flat, the rest goes into
the rim and through it into the arms.

- **Tyre:** a pinch makes a slow leak or a cut; a bullet makes a hole (more holes, faster). A soft tyre sits
  lower and is pinched sooner. A flat one that is driven on goes to shreds and comes off (`TyreShed`).
- **Rim:** then the car runs on metal: about a third of the grip on asphalt, sparks (`Scrape`), and the rim
  grinds away until the wheel is gone and the hub is on the road. A hard edge bends it, so it wobbles; bent
  by 9 cm it breaks off at once.
- **Alignment:** what reaches the metal pushes that wheel out of line (`toe`, `camber`), for good: the car pulls
  to one side and the tyre wears on its edge.
- **Suspension:** hard strokes and hits on the bump stops tire the damper, settle the spring and loosen the
  joints; a landing deep into the stop breaks the spring.

`KEEP=1 cargo run --release -p foreplay-gameplay --example crash_bench -- curb,flat,worn poplin,denim` prints it:

| | saloon (`poplin`, 1549 kg) |
|---|---|
| left wheels over a 15 cm kerb, 30 km/h | rim bent 3 mm, tyre holds |
| 60 km/h | both left tyres cut, rims bent 28 and 25 mm, front toe 1.9 degrees |
| 100 km/h | rims bent 88 and 81 mm, front toe 6 degrees |
| front tyre shot out, held at 70 km/h | off the rim after 0.67 km, wheel gone after 3.9 km |
| 4.4 km of 6 cm humps every 12 m at 80 km/h | front dampers at 58 and 62 %, springs settled 12 mm |

The strength of rims and the rates of wear are our estimates, set for a game: a real damper lasts far longer.

## Rolling over, and how hard a car is

- **Cars touch in every tick.** Two crashing cars used to pass through each other in one tick out of three.
- **Tripping:** a wheel that meets an edge broadside cannot roll over it. The edge stops the bottom of the car
  and the top goes on, as hard as the arms bear, and they bend. Above 15 m/s broadside a loaded tyre folds under
  and leaves its bead; the rim, or soft ground piling up, then holds more than the car needs to stand up.
- **Climbing:** a turning tyre bites into the other car (friction 0.9, bare metal 0.35) and climbs it.
- **`Vehicle::drama`:** 0 leaves a crash to the metal, 1 throws the corner that was hit up like in a film. It
  starts at 0.6 and works above 4 m/s, on the closing speed or the speed the lighter car lost, whichever is
  more. Then torn metal lets go: the two rub a tenth as hard, or one would hold the other down.
- **`stout(name)` in `foreplay-crumple/src/live.rs`:** how much harder than its sheets say a car is to fold. It
  sets the order in which cars give up and is not measured. Into a wall at 100 km/h the muscle car (`denim`)
  folds 1.03 m and its engine still runs; the saloon folds 1.56 m and its engine is finished.

`KEEP=1 cargo run --release -p foreplay-gameplay --example crash_bench -- roll denim,denim` prints it
(`DRAMA=0` for the metal alone):

| | |
|---|---|
| saloon sideways into a 15 cm kerb, 30 km/h | tilts 5 degrees |
| 50 km/h | tilts 116 degrees, comes back onto its wheels |
| muscle car clips the rear corner of another, 130 against 70 km/h | rolls 0.7 turns, 0.5 m up, ends on its side |
| saloon hit in the flank by another at 70 km/h | the one that is hit rolls 1.3 turns |
| at 100 km/h | the one that hits flies 1.2 m up, the other ends on its side |
| corner against corner, 80 against 80 km/h | 0.3 to 1.0 m up, tilts 10 to 40 degrees |

Muscle cars are heavier and stiffer: hit in the flank they tilt up to 26 degrees and stay on their wheels.

To see it on the island: `suprasurfer_island --play --spawn parts_clash:poplin,poplin`. One car turns across in
front of another at 100 km/h, you stand at the roadside.

On the island a hard hit (over 8000 N s) throws sparks, dust and grit the way the cars were going, breaks crumbs off
lamps and trim, and grinds for 0.2 s. All cars run at a third of their speed for at most 0.03 s, less the further
away you are (`Garage::hold`), so that the hit can be felt.

**The jerk.** `crash_bench jerk poplin` prints how each cabin slows down, every 17 ms. The saloon at 64 km/h
(40 mph) against a wall is at rest after 0.07 s; at 100 km/h into the flank of a car that turns across, it loses
54 km/h (34 mph) in a tenth of a second. `Vehicle::lurch` is how far a belted head is thrown by that: 5 cm under
full braking, 36 cm at that wall. The driver's eyes, the driver's back and the chase camera follow it. To see it:
`suprasurfer_island --play --spawn parts_seat:poplin,poplin`, and V for the driver's own eyes.

**Panels on their last bolts.** After a crash `Wreck::unzip` (`foreplay-crumple/src/live/dangle.rs`) takes the outer
panels that have lost half of their joints or more, lets the ones at the torn side go too, and hangs the panel from
the rest: on a hinge if they lie in a row, else on one bent bolt. It swings with the car and the wind, drags on the
road with sparks, and drops off when it is worn or its bolts are tired. The next crash takes it as it hangs.
`DANGLE=1` lists them in `crash_bench`.

**At the wheel.** `Cockpit` (read off the car's own drawing) knows the rim's thickness and where the hands go
(`held_at`, `on_rim`); the driver takes it with `foreplay_people::grip`. The wheel turns with `Vehicle::helm`. Cars
with parts named `driver airbag` or `front passenger airbag` fire them (`Vehicle::airbags`) once a body is about to go
forward at 20 km/h; `play/drive/airbag.rs` draws the cloth. `live/cowl.rs` gets the hood out of the
cabin: it gives like thin sheet during the blow (a firm stop there halves how high cars jump), then rides up the
windscreen.

**Windscreens** are laminated: `live/crack.rs` keeps up to five webs of cracks, where the frame has bent 6 mm, where
hood metal comes down on the glass, and round bullet holes; the pane stays until its frame lets go of it.
`play/drive/cracks.rs` draws them.

**Small dents** (`live/dent.rs`). What is finer than the nodes a crash folds lies in the sheet itself:
a kick, a punch, a swung blade, a bullet, a parking bump. A dome pressed into a panel stretches it by
about its depth, so the work is π · yield · thickness · depth² (200 MPa, 0.75 mm); 2 J spring back. A
hard kick (110 J) leaves about 15 mm, a punch 9 mm, less on a stout car. Blows on one place add up.
Bumpers forgive a walking pace (1.1 m/s), doors 0.4 m/s; from 2.5 m/s it is a crash. Plastic keeps a
quarter of the work, rubber nothing; side windows shatter above 45 J. `Vehicle::struck` is the way in
for anything that hits a car. The share of a bump that bends metal (12 %) and the free speeds are
judged, not measured.

**Traffic.** The island's drivers (`foreplay-showcase/src/play/traffic.rs`) sit in cars made of parts and drive like
Eris's people (`foreplay_eris::living::street::Driver::of`): each with their own haste and distance, and each looks
away now and then, a drunk one often. `Traffic::mishaps` scales that. After a blow a driver is dazed for as long as
their head was thrown hard, or out cold; the others stop, come round and drive on in what is left of the car.

**Pile-ups.** A car between two others is stepped once a tick, however many it touches. One that
runs into a wreck folds as well, and every new blow throws the cars back on its own. Two cars that fold together
run side by side on two cores; a car further than 50 m from the player (`Vehicle::far`) folds in steps twice as long,
which comes out up to a third deeper. Of the cars on screen that fold in one moment, one is bent anew each frame.
`crash_bench pile poplin,denim` (`FAR=1` for the coarse steps) prints what a 60 Hz frame costs. On a cloud machine
with four slow cores, twelve cars running into a queue: 14 ms while metal folds and 45 to 50 ms at worst, with four folding in one moment.

**Under the hood** (`bay.rs`, `Vehicle::bay`, cars made of parts). Radiator, fan, belt, battery, oil pan, engine,
air box, brake cylinders, fuel tank, gearbox and driveshaft each give when the metal round them has moved further than
that part stands, or when a bullet goes through them. What follows takes its time: without water the engine boils after
two to three minutes and seizes some two minutes later; without oil it seizes sooner; without a belt nothing pumps
water or charges the battery; a car without a fan boils only standing still; brake fluid goes as the pedal is used;
petrol catches fire where metal strikes sparks. `VehicleEvent::Failed` tells of each, `Fault::says` in words for the
driver. The island shows steam, a line on the dash, and puddles and drops on hard roads (`play/drive/stains.rs`).
Into a wall, the saloon and the off-roader lose at most a radiator at 18 km/h, also belt, fan and air box by 56 km/h,
and at 100 km/h the engine leaves its mounts (`crash_bench wall poplin,denim`). How far each part may move, the size
of the leaks and the heat balance are judged, not measured.

**Out of the car** (`foreplay-showcase/src/play/bailout.rs`). One driver in ten wears no belt, nor does one who has
been drinking (`Traffic::aboard`). When the car stops they keep going: after 55 cm they are at the windscreen, and
faster than 29 km/h, seen from the car, they go through it (`Vehicle::burst`), or through a side window that has already
burst; the rest of the speed throws them. They tumble as a ragdoll that cars push aside, and stay down after a blow
above 36 km/h. Whoever still sits in a car that will not go on comes to, opens the door, turns round on the sill, stands
up and walks four metres off; a jammed door takes a second longer, from a car on its roof one crawls, from a burning
one one runs. Cars can hit them again. `FP_WATCH=1,-3,2.2,-5` keeps the camera that far from the driver of car 1. The
speeds and shares are judged, not measured. The player and passengers are not thrown out yet.
