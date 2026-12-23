# MrsDaisy · Foreplay 2027 driving and gameplay template

Build one sandbox around a great drift, a clean dismount, and a responsive
character. Oxide is the co-op acceptance level. Kotor is the precision road
test. SupraSurfer exercises vehicle damage, off-road driving, and transitions.
Threadline supplies a forest route and two-wheel contact tests. Use the same
vehicle, surface, input and replay contracts in each project.

## What runs today

| Project | Current path and evidence | Next gap |
| --- | --- | --- |
| Shared Foreplay vehicle | `foreplay-gameplay::vehicle::Vehicle` advances at 120 Hz. It has adaptive multi-point tire support, spring and damper loads, combined-slip limits, a gearbox, rear handbrake, water drag and damage. The renderer-free tests cover braking, handbrake oversteer, wet grip, terrain and bridge support, collisions and determinism. | Tune progressive breakaway, maintenance throttle, transitions and recovery on repeatable courses. Expose the same per-wheel telemetry to the editor, replay and game. |
| CausalFields | `WorldField` and `ResponsePalette` can provide grip, yield, water and effects to the contact patch. `step_120hz_causal` reads the field, solves the vehicle and writes compaction, ruts, heat and dust back. Clean rolling now uses tread slip for shear and friction heat. The road response still receives wheel travel velocity. | Ship a visible, repeatable field demo. Show the same wet line and ruts in contact debug views, terrain shading and both clients. The tire and road need independent heat state and cooling. |
| Kotor | The hub records a 450 m shared-rig route with a blind pass, a reverse into a driveway, and wet crown and gutter sampling. Its filmed replay is evidence for low-speed clearance, input and camera. The worktree has the current local prototype. | Add a separate drift turnout on the same surface contract. Promote the road cross-section and drainage fixture once the filmed and physical lines agree. [Verified Kotor prototype](https://github.com/xirtus/Foreplay/issues/6#issuecomment-7852754930) |
| SupraSurfer and Fernbank | The hub identifies shared enter/exit, car damage, crawl, beach and ford play scripts. The Hyper/Fernbank F8 presentation in the current branch also has its own vehicle controller. Athenaion has a separate bicycle-style vehicle implementation. | Move each consumer after matching its controls and replay. Use one shared rig for drifting, with per-project data and camera profiles. [Hub system pins and play scripts](https://github.com/xirtus/Foreplay/issues/6#issuecomment-7852649229) |
| Oxide | The Timber Camp 601 uses the shared vehicle and collision in local and hosted sessions. The host owns the driver seat, damage, detached rigid bodies, and drift scoring. The car has cockpit and chase cameras, FWD road and RWD drift tunes, optional countersteer and a crawl control. | Run the complete route with the car, skate and rifle in one fixture. Extend road feedback and the fleet and check the original route under measured latency. [Oxide coverage](../ports/fernbank/oxide-mst-coverage.md) |

The two main engine entry points are the [vehicle rig](../../crates/foreplay-gameplay/src/vehicle/mod.rs)
and [surface response](../../crates/foreplay-gameplay/src/surface.rs). Use
`WorldQuery` to adapt a scene. Use the hub's `fpkit` sandbox and plugin metadata
on the shared template line rather than inventing another generator.
[Foreplay template PR](https://github.com/xirtus/Foreplay/pull/5)

The [MrsDaisy reference audit](mrsdaisy-reference-audit.md) collects the
decisions for the next megawave. Its companion inventories cover the
[13 STRADA and Rust racing references](mrsdaisy-rust-reference-inventory.md)
and the [drift, suspension, collision and crash references](mrsdaisy-vehicle-reference-inventory.md)
from the pasted research list. The [skating and shooting appendix](foreplay-2027-skate-shooter-megawave.md)
defines the scene-contact, grind, rifle handling and Voyager movement tests.
The [RainGame crash audit](mrsdaisy-rain-crash-reference.md) ties the vehicle
damage work to the real donor meshes and verification evidence.
The [MrsDaisy handling lab](mrsdaisy-handling-lab.md) records the controlled
wet, curb, drift recovery and crawl tests and their limits.
The [Foreplay road corridor plan](foreplay-road-corridors.md) covers terrain
grading, roadside ecology, drainage and the Gemini-to-MatSynth UV study.

The first pass passed all 57 shared gameplay tests and all nine Oxide weapon
tests. The native host and two-client combat fixture also passed, with both
clients seeing the giant defeated and the host restoring the same outcome
after restart. The hosted fixture covers combat and persistence. Driving and
skating are the next additions to that route.

## Reference games and what to measure

| Reference | Reusable idea | Our comparison |
| --- | --- | --- |
| [Costa GT Rally](https://costa-gt-rally.vercel.app/) and [STRADA](https://github.com/Leonxlnx/Strada) | Review them as two separate games. Use Costa for presentation and immediate control feedback. STRADA documents a continuous route with free drive, races and ghost trials. | A player can find the first good corner quickly, retry it, beat their own ghost, and continue free driving. Review with a controller and cockpit/chase cameras. |
| [DrivePhysicsLab](https://github.com/WIKKIwk/DrivePhysicsLab) | Headless scenarios, combined-slip data and tire load visualization. Its published validation is analytical and numerical. | Run one input trace on dry and wet skidpads, over a curb and through a slalom. Plot steering, load, wheel slip, yaw rate and angle. Compare at 120 Hz and optional tire/contact substeps before raising the sim cost. |
| [Forza Horizon](https://support.forza.net/hc/en-us/articles/360005369933-FH3-Racing-Event-Types) and [Burnout Paradise](https://eaassets-a.akamaihd.net/eahelp/manuals/burnout-paradise-remastered-manual_switch_en-gb.pdf#page=10) | Scored drift zones, visible goals and events you discover while driving. | Stage original skill routes where players can earn a clean bank across a linked pair of turns and restart within seconds. Give damage a readable effect on control and a quick recovery option. |
| [VDrift](https://github.com/VDrift/vdrift), [LibreCorsa](https://github.com/librecorsa/librecorsa), and [OpenRacer](https://github.com/WeArtStudioNL/openracer-agent-port) | Study drift scoring and replay, wet-line behavior, thermal tires, steering feedback and optional damage fidelity. These are behavior references. | Use race-tire and road-tire baselines. Record braking distance, steady cornering, entry/catch time, snapback overshoot, cooling, and change in grip across a drying line. Put rich deformation behind a measured performance budget. |
| [RaceCraft](https://github.com/jR4dh3y/formula-game), [rust-racer](https://github.com/nicolas-found42/rust-racer), and [TLab vehicle physics Rust](https://github.com/bhubbard/tlab-vehicle-physics-rs) | Native Rust comparators for drift envelopes, linked scoring, controller tuning and tire curves. | Pin revisions, inspect licensing and asset provenance, and reproduce a small input trace before adopting an idea. Compare with our live car and adjust the shared rig where the data and playtest agree. |
| [IW4L](https://github.com/vladtrc/iw4L) and [the 2010 mashup](https://github.com/chasmlol/2010-rust-rewrite-mashup) | Take the timing of rifle presentation, two-hand grip and ADS as the user's shooter reference. Study scene collision and grind admission. Keep Voyager's grounded running, jump transitions and parkour as the user's movement reference. | Film an empty-handed sprint and jump, rifle raise and aim, and board mount → grind → dismount with the same original avatar. Compare first person and the observing client's view. |
| [RainGame crash audit](mrsdaisy-rain-crash-reference.md), Jolt and BeamNG | Retain the shared car, wheels and collision authority. Use compliance, permanent set, individual latches and the authored wheel assemblies to reproduce the visible impact and resulting drivability. | Review slow scrape, offset pole strike, T-bone, rear impact and wheel failure. Compare rebounding panels, deformed clearances and part trajectories at fixed ticks. |

Use original Foreplay assets and layouts with recorded provenance. Keep native
dependencies within the runtime license boundary. Inspect reference behavior and
write an input trace and acceptance rubric before adopting individual ideas.

## Milestones and release gates

The overhaul is called **MrsDaisy**. It extends the shared Foreplay vehicle.
The first delivery is a repeatable drive with three parts developed in
parallel. Record the actual tire force and slip work, judge a linked drift
from grounded vehicle motion, and run the scenarios through a native Rust
telemetry lab. The lab must make clean rolling, lateral slip, a deliberate
spin, and wet-road feedback distinguishable. It should use the same vehicle
step and surface interfaces as the future Oxide car.

The integration order is contact and telemetry, drift feel and scoring,
continuous wet-road feedback, a driven Oxide road with two clients, then
damage, toolkit and template polish. Release requires the original car and
route to run from a clean template, an unassisted drift and recovery on
controller, matching co-op replays under latency, visible wet-road and
damage feedback, and measured solver and render costs. Keep the 120 Hz
vehicle step as the baseline and compare targeted substeps in the lab.

## Next megawave handoffs

| Work | Deliverable and acceptance gate |
| --- | --- |
| MrsDaisy handling | A/B rear grip recovery, then open versus preload/power/coast differential on the same handbrake recovery, wet exit and figure-eight. Record peak countersteer, yaw overshoot, links, exit speed and applied slip work. Test keyboard, pad and unassisted input. |
| Roads and CausalFields | Install the original survey on Timber Camp terrain. Keep graded collision, render mesh, wet-line samples and road materials aligned. Add a curb and bridge comparison before changing the contact shape, and expose reproducible wet grip and skid traces. |
| Crash physics and asset authoring | Start with one car with real parts and recoverable seams. Verify yield, rebound and release on the front bumper and one wheel assembly. Record attached, bent, released and resting states through replay. Extend the cook to both sides, rear and interior after those gates. |
| Skating and traversal | Use the real road, dock and rail collision. Validate swept wheel contacts, committed grinds, clean exits, grounded foot plants and Voyager takeoff and landing. Reuse the same tested avatar for vehicle entry and dismount. |
| Gun handling | Author support-hand grips and sights on one rifle first. Verify raised/sprint/aim/reload transitions and fire timing with the owner's first-person view and the second client's third-person pose. |
| Multiplayer and template | Join host with two clients. Drive, collide, dismount, link a skate route and aim/fire. Replay with latency, a dropped packet and reconnect. Ship the original car, authored parts, route and gameplay presets through the existing Foreplay starter only after the shared contract works in the playable route. |

## Structure and damage on the first authored car

Author separable exterior and hidden structure with stable asset IDs. A car
needs its shell and pillars, inner wheel wells, front and rear subframes,
engine bay and trunk liner, hood and trunk lid, front and rear bumpers,
fenders, doors and hinges/latches, mirrors, lights and glazing. At each
corner keep the tire, rim, hubcap or center cap, hub/brake assembly, axle or
half-shaft, knuckle and suspension links separate. Connect them with authored
pivots and joint limits. Keep window and trim ownership with the relevant
door or shell group so a released part takes its own intact trim and glass.
Road contact still uses the loaded tire or exposed hub in the shared rig.

Each load-bearing or breakable group needs rest transforms in meters,
one owning part per triangle, an inner surface where separation exposes it,
mass and inertia, a coarse proxy, and attachment axes and limits. Fit bend,
plastic yield and joint release separately. For a running vehicle, let the
host solve one coarse rigid state and evaluate a bounded deformation cage
around the impacted assembly. The renderer follows the cage and original
materials. When a joint fails, preserve the currently bent mesh and motion
in the detached instance. Keep wheel toe, travel, drive and braking tied
to the resulting suspension and axle state. Only nearby awake components
need full contact updates.

Verify each asset at rest and in crash replay. Use a scrape with no major
release, a front-corner strike with one-side damage, a side impact with a
door and its trim, a rear impact with a separate trunk lid, and a wheel loss
that changes handling and leaves a hub scrape. Require no duplicate part
draw and no apparent teleport when a part comes free. Capture both clients
at impact, rebound and rest, then reconnect and verify the same damage and
loose-piece state. Inspect a low chase and cockpit shot for exposed liners
and clipping. Measure awake part costs on a staged multi-car impact.

## Verified MrsDaisy lab and road survey

The [lab example](../../crates/foreplay-gameplay/examples/mrsdaisy.rs) runs the
shared vehicle and field interfaces. It reports one CSV row per wheel per
tick, including the resolved tire force and the work that tire spent slipping.
The judge banks a linked drift after the car straightens and discards a chain
on a spin or hard impact. The example also runs the original forest connector
and exports its stations and OBJ from the [same road sampler](../../crates/foreplay-gameplay/src/camp_road.rs).

```sh
cargo run --locked -p foreplay-gameplay --example mrsdaisy -- all > driving.csv
cargo run --locked -p foreplay-gameplay --example mrsdaisy -- all --relaxation-m 0.4 > relaxation.csv
cargo run --locked -p foreplay-gameplay --example mrsdaisy -- camp-road > camp-drive.csv
cargo run --locked -p foreplay-gameplay --example mrsdaisy -- road-profile > camp-stations.csv
cargo run --locked -p foreplay-gameplay --example mrsdaisy -- road-mesh > camp-road.obj
```

The stock inputs banked 74 points with one link. The deliberate spin discarded
its chain and recovered to a straight 9.2 m/s run. The optional 0.4 m tire
relaxation experiment lost the link on the same inputs and remains off by
default. With the shallow-film drag correction, the mirrored braking fixture
pulls toward the dry tires. The separate 24 m/s lab fixture reached its stop
threshold at 33.30 m dry and 48.17 m in a 2 mm water film. These are simulation
fixtures. Two runs produced byte-identical stock CSVs.

The connector is 176.67 m long, with 5.30 m of crowned pavement, 0.75 m dirt
shoulders and a 2.30 m widening at the turnout. The shared car drove to
station 173.18 m and came to rest with a peak centerline offset of 0.69 m.
The OBJ has 1,519 vertices and 2,592 upward faces. Its vertices match the lab
road support sampler to within 3.5 cm. The live Oxide fit uses the same survey
and measures agreement between the rendered terrain triangle and the road
support to within 1 mm.

### Play the Timber Camp 601

Launch the player with `--oxide --island`, go to Timber Camp and approach the
cream 601 on the uphill approach. Press **K** to enter or leave, use **WASD**
and **Space** to drive and handbrake, and press **V** for cockpit or chase.
Hold **Shift** to meter power at crawl speed. With the car stopped, **O**
switches between the FWD road and RWD drift tunes, **Y** toggles bounded
countersteer, and **U** recovers the car at the turnout. Default steering
is unassisted. Drift points bank after regaining a controlled heading.

The local donor mount is
`port_mounts/mrsdaisy/rain-601-assemblies.glb`. Use `OXIDE_MRSDAISY_GLB` to
override its path. A procedural car is available when the authored donor
is absent. The exact RainGame-derived cook is a local development asset.
The host saves the damaged chassis, loose part transforms, tune and best
score. Reopening the host starts with the car unoccupied. During a live
session, sequenced input and the host's 120 Hz solve govern both clients.

The LAN fixture reaches the shoulder barrier on normal drive inputs,
rejects a competing seat request and compares the full replicated car
state before both viewpoints render. Separate severe front and rear fixtures
check the correct lid, axle, suspension and wheel breakaways. The linked
drift, wet braking, curb and crawl comparisons remain available in the lab.
The deep 12% mud fixture still stalls around 6.2 m, so it remains a tuning
and terrain benchmark. [Saloon cook and crash evidence](mrsdaisy-rain-crash-reference.md#live-oxide-and-the-full-assembly-cook)

### 1. A predictable drift in a small space

Start with one rear-drive car and the existing shared rig. Author a dry/wet
skidpad, a dusty edge, a linked left-right pair and one curb. Benchmark entry
by lift, brake or throttle, then grade how easy it is to catch the car, hold
the angle with throttle, transfer across the center and straighten. Keep
one combined-slip force budget. Add relaxation or a smooth breakaway curve
only where the telemetry shows a discontinuity. Author per-device steering
return and assists that preserve driver countersteer and can be turned off.

Record fixed-tick steering, inputs, minimum speed during transition, grip
recovery time, yaw overshoot, wheel contact, slip and impacts. Keep a visual
trace overlay for regressions. Reproduce both a clean transition and an
intentional spin. Compare keyboard and pad before tuning wheel force feedback.
Use blind paired playtests for controllability and whether players want a
second lap. Compare the fastest setting with the easiest setting in a separate
test, since they measure different goals.

### 2. Make the road remember the drive

Route crown, drainage, standing water, ruts and material changes through one
surface query. Send normal pressure and signed tread slip to the field. Apply
wetness, water depth and deformable support when solving the next contact.
Use field masks for persistent surface changes, local contact events for
audio and skid marks, and Gaussian splats for bounded dust and spray.
Introduce tire temperature and wear after a useful cold-to-warm grip window
is measured. Give effects at a fast roll, wheelspin and lateral drift
distinct inputs. Measure road-field cost, contact-query cost and the active
cell budget for a full session.

### 3. Prove it in live Oxide

The Timber Camp road has a clear turnout and one host-owned car. The
first driver lease, ordered input and matched damage snapshots are live.
Extend them with local driver prediction, passenger seats, and replicated
field effects. Exercise blocked exits, disconnect while driving, and
reconnect under controlled packet loss. A future ghost uses a replay and
leaves the live track state alone.

The road uses `OxideCollisionWorld` for the same road heights and support
normals on both peers. The host steps the vehicle against build collision,
Neptune water and surface types from the fitted survey. Near the footprint,
dirt and damp rock use the CausalFields response and asphalt uses its tuned
surface response. Replicated wheel marks and broader road cell painting are
release work.

The host grants one driver's seat after checking proximity, stops seat changes
while the car is moving and takes the driver's position from the vehicle.
Snapshots contain the body, wheels, driver, crush state and released parts.
Death or disconnect clears the lease. Mount and dismount use the shared avatar
state, and the landed wreck remains after a host restart.
[Oxide terrain and player](../../crates/foreplay-player/src/oxide_mst_view.rs) ·
[Oxide host and client](../../crates/foreplay-player/src/oxide_mst_view/network.rs)

Use a short, original forest connector as the first road. Keep trunks, rock
faces and the ditch close enough to show speed, with continuous shoulder and
wheel clearance. Sequence a blind uphill entry, a brief opening, a downhill
direction change and a turnout wide enough for a clean recovery. Widen blind
passing points locally. Author bank, crown and water runoff with the centerline,
using the same cross-section for mesh, rigid support and paint masks. Leave
the playable shoulder visible in cockpit and chase view. The forest stays
close through the turn, with just enough sightline to plan the next one.
Use the road profile to exercise a gentle bump, a wet gutter and the lane-to-
gravel transition. Keep the road scale, assets and collision authored for
Timber Camp. [STRADA road and game modes](https://github.com/Leonxlnx/Strada)

The player route goes from the cave to the cabin, drives and links two turns,
then parks, exits, skates the dock, and runs and jumps before raising the
rifle. Use the dock collider for wheel support and editable grind edges.
The current first-person weapon sits at a fixed camera offset. The body and
wrist attachment drive the third-person silhouette. Use the same grip data
to connect the weapon and hands in both views.
Provide two hand grip targets per weapon, solve grip and support hand after
body animation, and verify muzzle/front sight alignment with the actual view
and authoritative shot. Blend aim through dismount and stance transitions and
keep Voyager's foot plants and takeoff and landing phases. Match chase, cockpit,
first-person on foot, and observer views. Verify both clients see the same car,
driver, grind, shots, catch, build, damage and wet-road state. Compare before
and after on the same inputs and run under latency and loss.

### 4. Ship the starter and keep improving it

Expose the original showcase route, map inputs, device settings, assists,
camera presets and replay exercises through the existing sandbox plugins.
Each new project gets a playable template with owned assets and selected
capabilities through `fpkit`. Prove create, open in the editor, change the
scene, run, save, export, and start the export from a clean workspace. Verify
controller, keyboard, and the supported renderer and platform combinations
on documented hardware.

Keep a reference library by interaction. Record one good run and one common
failure for each feel target, then build a small original fixture and agree
on what improvement looks like. Start with drift entry and recovery,
skate approach and landings, grounded starts/stops, and rifle readiness.
Use AI to propose bounded tuning sweeps, rerun the fixed traces, and surface
tradeoffs. Accept changes after blind playtests alongside deterministic
receipts. Share pins and runnable proofs in the engine hub.
[Foreplay issue #6](https://github.com/xirtus/Foreplay/issues/6)
