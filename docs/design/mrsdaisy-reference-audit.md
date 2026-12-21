# MrsDaisy reference audit

MrsDaisy extends the [Foreplay driving and gameplay plan](foreplay-2027-driving-and-gameplay.md).
It uses the shared 120 Hz vehicle and `WorldQuery`. CausalFields owns the
road state. The car owns its tire and damage state. The lab captures the
interaction with replayable inputs so we can improve the handling without
guessing which variable changed.

The [Rust racing source inventory](mrsdaisy-rust-reference-inventory.md)
records the pinned repos, relevant implementation and limits of the checks.
The [vehicle reference inventory](mrsdaisy-vehicle-reference-inventory.md)
covers the earlier pasted links and separates dynamic vehicle sources from
cockpit, authoring and offline crash research. The
[RainGame crash audit](mrsdaisy-rain-crash-reference.md) records the actual
model separation and the two available Foreplay damage paths.

All nine STRADA tire-contact and tire-mark tests passed on the pinned revision
in an isolated Node run. They exercise the donor's split-water braking,
contact force budget, puncture progression and frame-rate-independent marks.
The same design cases are useful for Foreplay without requiring matching
numbers between two different vehicles.

## What to borrow and how to prove it

| Reference | Finding | MrsDaisy use |
| --- | --- | --- |
| **STRADA** | The source caps each contact separately, allocates more torque to the planted tire as a request approaches saturation, and emits a contact record with normal and tangent impulse, slip and dissipated collision energy. One route table feeds elevation, heading, curvature and banking. Its tire tests include mirrored split-water braking, pressure loss over time, casing failure and axle compression after contact. [Chassis](https://github.com/Leonxlnx/Strada/blob/49c6e860c5370dbeac152e8b1a59f57cb88c219a/src/chassis.js) · [Road survey](https://github.com/Leonxlnx/Strada/blob/49c6e860c5370dbeac152e8b1a59f57cb88c219a/src/route.js) · [Tire tests](https://github.com/Leonxlnx/Strada/blob/49c6e860c5370dbeac152e8b1a59f57cb88c219a/tests/tyre-contacts.test.js) | Build mirrored split-grip braking first. Test a torque-bias differential on corner exit and across a painted/wet curb against open and locked presets. Keep wheel force and crash telemetry available to sound and visuals. |
| **LibreCorsa** | Its source includes load-sensitive relaxation length, tread-specific water clearance and transient surface flash heating. The validation report labels its one logged race-car comparison separately from reference tables and plausibility bands. [Tire relaxation](https://github.com/librecorsa/librecorsa/blob/0c8c1a1dbcf54fecdc40cc320063a0e1526a0b3b/src/lib/sim/f12026-car/brush-tyre.ts) · [Wet tires](https://github.com/librecorsa/librecorsa/blob/0c8c1a1dbcf54fecdc40cc320063a0e1526a0b3b/src/lib/sim/wet-tyres.ts) · [Flash heat](https://github.com/librecorsa/librecorsa/blob/0c8c1a1dbcf54fecdc40cc320063a0e1526a0b3b/src/lib/sim/f12026-car/tyre-flash-thermal.ts) · [Validation](https://github.com/librecorsa/librecorsa/tree/0c8c1a1dbcf54fecdc40cc320063a0e1526a0b3b/docs/physics) | Start with one rolling-distance tire response per wheel, then pair one road and one wet compound with a film-depth sweep. Test the long-slide/regrip heat cycle before adding pressure bands or three-strip state. |
| **RevRacers** | Speed Dreams `simuv5` is the physics engine under the browser presentation. RevRacers adds a drying line, weather strategy, replays, and displays damage and flat spots. [Architecture and features](https://github.com/prayanshchh/revracers/tree/36590b86e5b099f898154d954a84fe0dccc5eaef) | Use the replay and drying-line behavior as race design references. Keep a simple free-drive session and instant sector retry before full race control. A replay must observe the same tire and field state as the competing players. |
| **DriftCarG4 and Déjà Vu Racing** | DriftCarG4 separates grip and drift controllers and controls yaw during drift. Déjà Vu gives a sphere the travel direction and eases visual body yaw independently, including a faster steering unwind on release. [DriftCarG4 controller](https://github.com/tomaga-dev/DriftCarG4/blob/e90c910d264db3b80dca41095a3661cccb04082e/Drift%20Car/Scenes/VehicleController/VehicleController.gd) · [Déjà Vu controller](https://github.com/LemoniceIT/deja-vu-racing/blob/269cda355d36f6a7017966cbcd6781072c4d2bcc/scripts/vehicle.gd) | Compare countersteer ramp and a velocity-biased chase camera. Offer a bounded steering assist on pad or keyboard and retain an unassisted mode. Score the simulated angle and contact, including misses and spins, while presentation follows smoothly. |
| **rustyAC** | The project reports original-binary parity for its vanilla physics. Its tire oracles and fixture organization are the most useful comparison. Its explicit license table lists the game and physics as GPL-3.0-or-later, despite the repository badge for part of the tree. [Tire-step verification](https://github.com/thesupersupersigma/rustyAC/blob/a84fa7ba2dd3e02e33a388a0e1972c37ab91318a/docs/port/tyre_step.md) · [License by component](https://github.com/thesupersupersigma/rustyAC/blob/a84fa7ba2dd3e02e33a388a0e1972c37ab91318a/LICENSING.md) | Use external traces as reference shapes under reproducible conditions. Build original fixtures for a longitudinal step, lateral step, combined brake-and-steer, differential and vehicle replay. Keep donor assets and GPL or AGPL solver code out of the shared runtime. |
| **Jolt, OxiJolt and Open Car Dynamics** | Jolt separates the wheel collision tester from the vehicle and offers ray, sphere and cylinder casts. OxiJolt exposes a Rust comparison path. Open Car Dynamics documents validation against AV-21 data and offers multibody comparison. [Jolt contact interface](https://github.com/jrouwe/JoltPhysics/blob/master/Jolt/Physics/Vehicle/VehicleCollisionTester.h) · [Rust bindings](https://github.com/pockerhead/oxijolt) · [Open Car Dynamics](https://github.com/TUMFTM/Open-Car-Dynamics) | Keep Foreplay's adaptive multi-point support and A/B a shape sweep on curb lips, joints and thin bridge decks. Use the multibody model to compare bump, rebound and roll sensitivity. Derive damping from corner mass and target frequency as an editor starting value, then fit suspension data and verify travel at full load. |
| **NeuralVisionRacer and Open Web Racer** | NeuralVisionRacer documents collider cleanup and matched scan/collision overlays with cases for false steep bridges, gaps and surface posts. Open Web Racer publishes an authoritative Rust server and shared browser sim. [Scan collision review](https://github.com/monstercameron/NeuralVisionRacer/blob/87e95586eef89acae852d75a92d69b9d8dc5745c/documents/collision-cleanup.md) · [Open Web Racer](https://github.com/Svahnen/open-web-racer/tree/99a68ecde31ddd72a5fc6ccec0d23582e94415bc) | Review the Kotor and Oxide wheel support under exactly the same route and camera as the terrain or splat render. Run car ownership, input sequencing, late join and replay as gameplay tests. The roadside scan and the driving collision have separate visual and physical budgets. |
| **Formula Game and RobotNativeEngine** | Formula Game's current pinned sim uses a simplified tire force budget with load sensitivity, a temperature window and wear. Its live renderer provides a seeded moving benchmark with frame traces and captures. RobotNativeEngine documents a four-wheel Ackermann suspension comparison with matched Rapier and MuJoCo inputs, split friction and stated calibration limits. [Formula Game tire](https://github.com/jR4dh3y/formula-game/blob/90b32e69bb0d62c75fb567324c2eaef7825b5bd1/sim/src/car/tyre.rs) · [Rendering benchmark](https://github.com/jR4dh3y/formula-game/blob/90b32e69bb0d62c75fb567324c2eaef7825b5bd1/tools/verify_benchmark.sh) · [Ackermann and suspension](https://github.com/rsasaki0109/RobotNativeEngine/blob/3d5750d24efe66ab3dbbd4b054a237936031e93e/docs/MOBILITY_ACKERMANN_SUSPENSION_V1.md) | Run matched high/low-speed tight turns, mirrored split-grip braking and mirrored curb strikes with per-wheel steering angles and loads. Collect the moving frame cost under a seeded field and camera pass before changing solver frequency. |
| **Demolition Derby, Jolt prototypes and BeamNG** | The browser derby applies local mesh dents and independent paint scuffs. The Jolt discussions describe a third-party Godot prototype that changes constraint rest state after deformation. BeamNG's public documentation distinguishes permanent yield from breakage and groups events by part. [Derby dents](https://github.com/drcollect/demolition-derby/blob/f559fc60a7f2ee3a21a4faf77e998ae31ad67c43/game/src/car/damage.ts) · [Jolt prototype](https://github.com/jrouwe/JoltPhysics/discussions/1715) · [Jolt follow-up](https://github.com/jrouwe/JoltPhysics/discussions/1886) · [BeamNG beams](https://documentation.beamng.com/modding/vehicle/sections/beams/) | Build on Foreplay's dent records, glass, released parts and steering/travel damage. Add independent plastic yield and break thresholds to a single bumper or fender cage and use the existing host damage events. Verify a scrape, an offset curb strike, and a head-on hit. Full node-beam fleets and neural crash surrogates are later experiments. |

Other references have narrower uses. [TLab](https://github.com/bhubbard/tlab-vehicle-physics-rs),
[Pacejka MF](https://github.com/JyNing04/Pacejka-tire-model) and
[car-physics-pacejka](https://github.com/svenlr/car-physics-pacejka) give
steady-force and differential comparison cases. [SimpleCar2](https://github.com/bhubbard/simplecar2-rs)
and [Godot Easy Vehicle Physics](https://github.com/DAShoe1/Godot-Easy-Vehicle-Physics)
are smaller suspension and setup references. [ronny_rally](https://github.com/ronnyengineering/ronny_rally)
is useful for searching repeatable control traces, alongside a human feel
test. The pinned [`ronny_rally` physics and CLI](https://github.com/ronnyengineering/ronny_rally/blob/469e9d7c38ac6915514cec5555163b608038a7e5/README.md#driving-physics-srccarrs)
also expose selectable lateral and combined slip, a drift sweep and a
power/coast/preload differential to use as comparison cases.
[Arena Drift](https://github.com/froks/arena-drift) and the demo games
give derby loop, restart and crash legibility references. The [CarCrashNet](https://github.com/Mohamedelrefaie/CarCrashNet)
and [PhysicsNeMo crash](https://docs.nvidia.com/physicsnemo/latest/physicsnemo/examples/structural_mechanics/crash/README.html)
projects are structural simulation research, useful later for offline review.
[Fluorite](https://fluorite.game/) is a cockpit authoring reference for linked
gauge and switch targets. [TurboMPC](https://github.com/ToyotaResearchInstitute/turbompc)
is an AI line and control experiment. Toyota's [DBM](https://github.com/ToyotaResearchInstitute/DBM)
focuses on impaired-driving behavior and gaze.

NeuralVisionRacer also documents distance-spaced tire marks from fixed-step
wheel contacts, bounded mark storage, and rendering that checks the projected
mark against scan depth. Reuse that separation to consume MrsDaisy's actual
contact work for visual marks while CausalFields keeps the physical surface
state. [Tire marks and validation](https://github.com/monstercameron/NeuralVisionRacer/blob/87e95586eef89acae852d75a92d69b9d8dc5745c/documents/tire-marks.md)

### Drift tuning and setup sharing

CarX is a reference for exposing a tune players can compare and share. The
public [CarX2ModLoader README](https://github.com/l3g3nd2410/CarX2ModLoader)
describes a general loader and config UI. Kino documents shareable tunes,
replays and differential tuning. Use these as workflow references and the
public CarX tuning guides as a list of controls to evaluate.
[Kino tune files](https://kinomod.gg/t/kino-content-installation-guide/66) ·
[Kino differential controls](https://github.com/trbflxr/kino/releases/tag/v3.38.0) ·
[CarX community tuning guide](https://steamcommunity.com/sharedfiles/filedetails/?id=2058800604)

Start the garage with versioned presets and independently visualized front
wheel angles, steering lock, spring rates and travel, differential preload and
lock, and front and rear tire state. Our current rig applies the same heading
to both front wheels. Add signed Ackermann geometry first and check the inner
and outer steer angles on the low-speed circle and during high-angle
countersteer. Caster and trail need a steering-force model. Pressure needs
a tire state that changes response and heat. Give those controls meaning in
the simulation before exposing them in the editor. Save the exact tune and
device settings alongside the replay.

The most direct drift comparison is the rear-grip recovery after releasing
the handbrake. Our stock lateral grip multiplier changes with the lock flag.
Rust-racer treats grip return as a short transition. Test a bounded return
over time on the same banked figure-eight, record peak post-release yaw,
exit speed and slip work, and check whether the run still links. Keep this
separate from lateral tire relaxation, which already lost the link at the
first 0.4 m trial. STRADA's near-saturation torque allocation is another
useful experiment for a wet inside wheel. Compare it with an explicit
limited-slip differential and the current equal-split baseline.
[Rust-racer grip recovery](https://github.com/nicolas-found42/rust-racer/blob/b9ff532743111e947ed69c44b812f84eeb1af6c4/core/src/sim.rs#L377-L392) ·
[STRADA axle allocation](https://github.com/Leonxlnx/Strada/blob/49c6e860c5370dbeac152e8b1a59f57cb88c219a/src/chassis.js#L126-L146)

## First changes and measurable gates

1. **Use the work the tire actually did.** Foreplay already separates travel
   velocity from tread slip. Use the applied tangential tire force after its
   combined-slip limit and the corresponding slip velocity to compute
   `E = max(0, -dot(F_tire, v_slip)) × dt`, using a tire-relative-to-road slip
   vector. Keep water drag and sliding work separate. A free roll should
   compact soil under load with effectively zero tread slip heating. Test
   braking lock, power wheelspin, and lateral scrub. The road gets a bounded
   share of dissipated energy. Add tire temperature as a separate state once
   the work trace supports a measurable warm-to-hot grip window.
2. **Tune transient grip before adding more solver frequency.** Test a tire
   response that approaches steady grip over rolling distance. For a constant
   target over one tick, use `1 - exp(-distance / length)` as the blend.
   Apply the current force limit after the transient response so a dry-to-wet
   boundary cannot carry dry forces into a slick patch. Gate by steering-step
   rise time, yaw overshoot, linked drift recovery and low-speed brake hold.
3. **Make a split-grip run the first road fixture.** Compare dry, wet and
   mirrored split-water passes at matched input and speed. Record per-wheel
   normal load, force, slip work, yaw, braking distance, field heat and a
   replay digest. A load-weighted footprint split must preserve total wheel
   load. Keep road film in physical depth units and derive rendering and
   wet traction from the same cells. Materials and drain profiles determine
   where the racing line dries. Paint and skid VFX consume the interaction
   events and the current surface state.
4. **Connect it to Oxide.** Drive the original linked-turn fixture and bank a
   score with a clean exit. A host and two clients must see the same car,
   score, track effects and damage after reconnect. Confirm the steady chase
   camera and cockpit using the same recorded run. Verify native frames and
   timings before using the result as the starter default.
