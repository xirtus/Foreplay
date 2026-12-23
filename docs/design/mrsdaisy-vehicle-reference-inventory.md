# MrsDaisy vehicle reference inventory

This appendix records the vehicle sources supplied for the Foreplay driving
overhaul. The [reference audit](mrsdaisy-reference-audit.md) contains the pinned
source comparisons and the [Rust racing inventory](mrsdaisy-rust-reference-inventory.md)
covers the Rust rewrite and native simulation list. Use those alongside the
[overhaul plan](foreplay-2027-driving-and-gameplay.md) to track implementation.

## What moves the overhaul forward

1. **Measure grip and recovery on the same road.** Follow the STRADA test
   structure for matched dry, full-film and mirrored split-film runs. Compare
   wheel load, combined force, dissipated work, yaw and stopping distance.
   Use LibreCorsa's relaxation and water models to design transient sweeps.
   Add open and torque-bias differential comparisons on the same corner exit
   once the baseline behaves consistently. [STRADA tire tests](https://github.com/Leonxlnx/Strada/blob/49c6e860c5370dbeac152e8b1a59f57cb88c219a/tests/tyre-contacts.test.js) · [LibreCorsa validation](https://github.com/librecorsa/librecorsa/tree/0c8c1a1dbcf54fecdc40cc320063a0e1526a0b3b/docs/physics)
2. **Check support geometry before tuning the spring.** A/B the existing
   adaptive probes and a shape sweep at a bevel, curb lip and bridge seam.
   Use DrivePhysicsLab for the repeatable test workflow and Open Car Dynamics
   for load transfer. Log wheel travel, contact loss, load spikes and chassis
   acceleration, then drive the same road in Oxide with a host and two clients.
   [Jolt cast interface](https://github.com/jrouwe/JoltPhysics/blob/master/Jolt/Physics/Vehicle/VehicleCollisionTester.h) · [DrivePhysicsLab](https://github.com/WIKKIwk/DrivePhysicsLab) · [Open Car Dynamics](https://github.com/TUMFTM/Open-Car-Dynamics)
3. **Turn what players feel into replayable setups.** Save the car tune,
   device settings and course with each drift input replay. Compare drift
   initiation, countersteer and grip recovery before promoting a setup.
   For damage, let an instrumented bumper become the first part with distinct
   plastic yield and break thresholds. Capture the same host-owned damage event
   on both clients. [Kino tune files](https://kinomod.gg/t/kino-content-installation-guide/66) · [BeamNG beam documentation](https://documentation.beamng.com/modding/vehicle/sections/beams/)

**Checked** means the public repository and technical material were inspected.
**Narrow** marks a demo, workflow, comparison or listing whose conclusions are
limited to the stated use. **Unresolved** marks a particular unavailable
source, unclear claim or license. Listed licenses reflect the checked public
revision or project documentation. Confirm the exact file, license, assets
and dependency terms before considering code reuse. This inventory is a
source review, with run results reported separately in the reference audit.

## Driving simulators and drift feel

| Reference | Finding and Foreplay use | Source |
| --- | --- | --- |
| STRADA and Costa GT Rally | Checked STRADA's MIT repository and test cases for split-water braking, force caps, axle allocation, damage and surveyed routes. Use those test shapes and road inputs. Costa GT is a separate hosted presentation lead, with a physics-source relationship unresolved. | [STRADA](https://github.com/Leonxlnx/Strada) · [Hosted STRADA](https://strada-passo-sera.lexn8.chatgpt.site/) · [BrowserGaming listing](https://browsergaming.com/games/strada/) · [Costa GT Rally](https://costa-gt-rally.vercel.app/) |
| LibreCorsa | Checked, AGPL-3.0. Source includes load-sensitive relaxation, tread-specific water clearance and transient tread surface heating. Validation documentation distinguishes logged comparisons from plausibility bands. Compare transient and wet behavior at Foreplay's tick budget. | [Repository](https://github.com/librecorsa/librecorsa) · [Playable site](https://librecorsa.org/) |
| RevRacers | Checked, GPL-3.0 repository. Its documented browser architecture uses the Speed Dreams `simuv5` physics engine. Study replay organization, changing track wetness and damage feedback. | [Repository](https://github.com/prayanshchh/revracers) |
| Déjà Vu Racing | Checked, MIT. Its controller separates physical travel direction and presentation yaw, and eases both turn input and release. Compare chase camera response with fixed physics and controls. | [Repository](https://github.com/LemoniceIT/deja-vu-racing) |
| DriftCarG4 | Checked, CC0-1.0. Grip and drift control are separate modes with yaw control during drift. A/B an optional bounded countersteer aid against unassisted runs. | [Repository](https://github.com/tomaga-dev/DriftCarG4) |
| DrivePhysicsLab | Checked, MIT. A headless JavaScript core and browser lab expose contact, suspension, drivetrain and combined slip to test maneuvers and CSV telemetry. Use the lab interaction pattern for corner tuning and fixture selection. | [Repository](https://github.com/WIKKIwk/DrivePhysicsLab) |
| OpenRacer agent port | Checked. README states GPLv3 and lists separately licensed models. It describes a quarter-car suspension and configurable tire state. Compare tune schema and HUD accessibility. The README alone leaves structural deformation and cross-simulator fidelity unresolved. | [Agent-port repository](https://github.com/WeArtStudioNL/openracer-agent-port) · [Hosted OpenRacer](https://openracer.eu/) |
| VDrift and Stunt Rally 3 | Checked repositories, both list GPL-3.0. Use VDrift for legacy tire and drivetrain behavior comparisons and Stunt Rally 3 for authoring roads and rough-surface courses. Check the actual fork and revision for each claim about shared code. | [VDrift](https://github.com/VDrift/vdrift) · [Stunt Rally 3](https://github.com/stuntrally/stuntrally3) |
| pakastin/car | Narrow, MIT. The compact top-down project is a useful reference for immediate drift response and skid cues. Network and physics fidelity remain outside this comparison. | [Repository](https://github.com/pakastin/car) · [Hosted demo](https://car.js.org/) |
| VibeRacer | Narrow, license unresolved. The README describes an arcade track builder with scoring and configurable steering. Compare retry time and drift rules in a repeatable course. | [Repository](https://github.com/Randroids-Dojo/VibeRacer) |
| CarX, Kino and CarX2ModLoader | Narrow. Public CarX and Kino material supports a shared setup workflow with tune files, releases and replay presentation. Kino's source license was unresolved. The CarX2ModLoader repository documents the public interface and expressly reserves rights to its closed code. There is no public physics comparison here. | [CarX tune guide](https://steamcommunity.com/sharedfiles/filedetails/?id=2058800604) · [Kino](https://github.com/trbflxr/kino) · [Kino files](https://kinomod.gg/t/kino-content-installation-guide/66) · [CarX2ModLoader public documentation](https://github.com/l3g3nd2410/CarX2ModLoader) |

## Vehicle dynamics, tires and suspension

| Reference | Finding and Foreplay use | Source |
| --- | --- | --- |
| Open Car Dynamics | Checked, Apache-2.0. Documented multibody and Indy Autonomous Challenge comparisons make it a useful sanity check for steering response, suspension forces and load transfer. Preserve Foreplay's own car and course inputs. | [Repository](https://github.com/TUMFTM/Open-Car-Dynamics) |
| MathWorks 14-DOF example | Checked, with a custom redistribution license. Its step-steer and rough/variable-friction maneuvers supply test design for axle heave, roll and transient behavior. The Simscape model requires its MATLAB tooling. | [Example](https://github.com/mathworks/Vehicle-Dynamics-14DOF-Simscape-Multibody) · [License text](https://github.com/mathworks/Vehicle-Dynamics-14DOF-Simscape-Multibody/blob/master/LICENSE.md) |
| MATLAB 14-DOF implementation | Narrow, MIT. A second Simulink model for ride and handling comparisons. Its default parameters should be recorded as example inputs if tested. | [Repository](https://github.com/jaykumarpatil9099/vd-14dof-full-vehicle-matlab-simulink) |
| mvsim | Checked, BSD-3-Clause. A 2.5D simulator for vehicle and robotics environments. Useful for configurable road shapes, wheel friction experiments and multi-agent fixtures. | [Repository](https://github.com/mrpt/mvsim) |
| Awesome multibody dynamics simulation | Narrow, CC0-1.0 on the index. The supplied repository redirects to Awesome Robotics Simulation. Follow the original linked paper or solver for technical details and license. | [Original pointer](https://github.com/jslee02/awesome-multibody-dynamics-simulation) · [Current repository](https://github.com/jslee02/awesome-robotics-simulation) |
| tlab-vehicle-physics-rs | Checked. Its README advertises MIT/Apache-2.0 and identifies a translated upstream. Confirm both terms before copying anything. Use its Rust Magic Formula curves to sanity-check longitudinal and lateral force, camber sign and saturation. | [Repository](https://github.com/bhubbard/tlab-vehicle-physics-rs) |
| evan-el/pacejka | Checked, reuse license unresolved. The reader accepts `.tir` parameters with slip and load as inputs. Useful to design a fixture format that records parameter provenance and units. | [Repository](https://github.com/evan-el/pacejka) |
| BrianN92 Pacejka model | Checked, Apache-2.0. The old repository and its linked lateral file redirect to JyNing04. The lateral function is useful for force and axis conventions. Compare expected sweeps for pressure, camber and load against model coverage before adding editor controls. | [Original pointer](https://github.com/BrianN92/Pacejka-tire-model) · [Canonical repository](https://github.com/JyNing04/Pacejka-tire-model) · [Lateral comparison source](https://github.com/JyNing04/Pacejka-tire-model/blob/main/MF_lateral.py) |
| car-physics-pacejka | Checked, BSD-2-Clause. Its generated C/C++ four-wheel model includes combined slip and differential behavior. Useful for designing identical inputs across tire and power/coast differential fixtures. | [Repository](https://github.com/svenlr/car-physics-pacejka) |
| vehicle-dynamics-estimation | Narrow, Apache-2.0. Physics-informed estimation examples can inform offline fit and validation against separately captured signals. Treat live noisy-sensor ABS or production tire identification claims as unresolved. | [Repository](https://github.com/raahimnawaz/vehicle-dynamics-estimation) |
| simplecar2-rs | Checked. Its README advertises MIT/Apache-2.0 and identifies the translated upstream. Verify the exact artifacts before code reuse. Compare spring setup, anti-roll and inner/outer steering angles with the existing vehicle. | [Repository](https://github.com/bhubbard/simplecar2-rs) |
| Jolt vehicle constraints and OxiJolt | Checked. Jolt's collision tester exposes multiple wheel-cast shapes. Use native comparison runs to evaluate where a volume improves Foreplay's support estimate. The #1628 discussion concerns custom tire force integration. Verify binding and native library versions when making an A/B run. | [Jolt license](https://github.com/jrouwe/JoltPhysics/blob/master/LICENSE) · [Wheel contact types](https://github.com/jrouwe/JoltPhysics/blob/master/Jolt/Physics/Vehicle/VehicleCollisionTester.h) · [Discussion #1628](https://github.com/jrouwe/JoltPhysics/discussions/1628) · [OxiJolt](https://github.com/pockerhead/oxijolt) |
| Godot Easy Vehicle Physics | Checked, MIT. The suspension setup workflow relates rates to vehicle mass and target ride frequency. Cross-check the generated setup in a step, sweep and loaded curb pass. | [Repository](https://github.com/DAShoe1/Godot-Easy-Vehicle-Physics) |
| hayden-donnelly/vehicle-physics | Narrow, MIT. Custom Unity suspension and tire forces provide a compact diagnostic reference for travel and contact readouts. | [Repository](https://github.com/hayden-donnelly/vehicle-physics) |
| icurtis1/raycast-vehicle | Narrow, MIT. Browser raycast vehicle with interactive parameters. The key reference is the fast edit-and-replay workflow for wheel-by-wheel diagnosis. | [Repository](https://github.com/icurtis1/raycast-vehicle) |

## Damage, deformation and derby

| Reference | Finding and Foreplay use | Source |
| --- | --- | --- |
| Arena Drift | Narrow, reuse license unresolved. A public Rust/Bevy arcade arena with varied obstacles, feedback and pad support. Compare response legibility and restart speed. | [Repository](https://github.com/froks/arena-drift) |
| drcollect/demolition-derby | Checked, MIT. The source links local mesh deformation and independent scrapes to each impact. Use impulse, contact position and part ID to drive effects from Foreplay's host event. Claims of a structural soft-body solver remain unverified. | [Repository](https://github.com/drcollect/demolition-derby) · [Damage source](https://github.com/drcollect/demolition-derby/blob/f559fc60a7f2ee3a21a4faf77e998ae31ad67c43/game/src/car/damage.ts) |
| DemolitionX-Jam | Narrow, Apache-2.0 repository. Its multiplayer survival and damage scoring are a useful derby loop reference. | [Repository](https://github.com/scscgit/DemolitionX-Jam) |
| Unity3d.DestructionDerby | Narrow, reuse license unresolved. The documented health and ramming loop is relevant to readable impact feedback, with no verified physics validation. | [Repository](https://github.com/VeeramHirekhan/Unity3d.DestructionDerby) |
| mudrally | Narrow, GPL-3.0. A Fennel/LÖVE example for lightweight course flow and legible rally controls. | [Repository](https://github.com/ane/mudrally) |
| Jolt deformation discussions | Checked. #1715 and #1886 describe related work by a third-party Godot prototype author on acquiring permanent deformation via changed constraint rest state and assigning stiffness to parts. Use that design for a one-part proof in Foreplay. | [Discussion #1715](https://github.com/jrouwe/JoltPhysics/discussions/1715) · [Discussion #1886](https://github.com/jrouwe/JoltPhysics/discussions/1886) |
| CarCrashSimulator | Narrow, MIT. A Godot crash sandbox useful for impact angles, reset and replay UX. Its structural calibration remains unresolved. | [Repository](https://github.com/lightcodegit/carcrashsimulator) |
| joegrabski/soft-body-simulation | Narrow, reuse license unresolved. A Rust/Bevy prototype useful for inspecting size and stability of a small deformable constraint network. | [Repository](https://github.com/joegrabski/soft-body-simulation) |
| JellyPhysics and Spring | Narrow. JellyPhysics is MIT and provides a 2D car example using deformable bodies. Spring demonstrates 2D mass-spring-damper contact with continuous collision detection and has an unresolved reuse license. Both are useful for small stability experiments and visual debugging. | [JellyPhysics](https://github.com/setanarut/jelly_physics) · [Spring](https://github.com/Piripant/spring) |
| BeamNG | Checked public documentation on permanent beam deformation, break thresholds, damage groups and component behavior. Treat as architectural evidence for staged damage and validate with original fixtures. | [Beam documentation](https://documentation.beamng.com/modding/vehicle/sections/beams/) |
| CarCrashNet | Narrow, paper and project README checked. Structural FEA dataset and hierarchical learned solver with substantial data/validation cost. Check model, code and dataset access and terms separately before any offline study. | [Repository](https://github.com/Mohamedelrefaie/CarCrashNet) · [Paper](https://arxiv.org/abs/2605.07098) |
| NVIDIA PhysicsNeMo crash | Narrow, Apache-2.0 framework. The structural crash example documents learned comparisons against offline simulation meshes. Use later to evaluate deformation envelopes, with dataset and trained model terms checked independently. | [Crash example](https://docs.nvidia.com/physicsnemo/latest/physicsnemo/examples/structural_mechanics/crash/README.html) · [Framework license](https://github.com/NVIDIA/physicsnemo/blob/main/LICENSE.txt) |
| Discovery indexes | Narrow. The vehicle-damage-detection index is about visual recognition and the demolition-derby topic is a discovery pointer. Pacejka and Rust vehicle dynamics topic filters index independent projects under their own terms. The supplied Destruction Derby search is a game-name reference. | [Vehicle damage detection](https://github.com/topics/vehicle-damage-detection) · [Derby topic](https://github.com/topics/demolition-derby-game) · [Pacejka topic](https://github.com/topics/pacejka?o=asc&s=forks) · [Rust vehicle dynamics topic](https://github.com/topics/vehicle-dynamics?l=rust) · [Game search pointer](https://www.google.com/search?kgmid=%2Fm%2F065y6mm&q=vehicle+demolitions+github+destruction+derby) |

## Toyota and cockpit workflow

| Reference | Finding and Foreplay use | Source |
| --- | --- | --- |
| Fluorite | Checked official site and archived FOSDEM session. They support a Dart/Flutter and Filament architecture and a Blender/glTF authoring workflow. Adopt the idea of tagging switches, gauges and panels in the editor. The February coverage describes Jolt as planned, and the checked material does not establish a shipped Fluorite automotive solver. License for the complete engine source unresolved. | [Official project](https://fluorite.game/) · [Primary FOSDEM session](https://archive.fosdem.org/2026/schedule/event/7ZJJWW-fluorite-game-engine-flutter/) |
| Fluorite coverage and community links | Narrow. The Verge, Phoronix, autoevolution and Reddit repeat the announcement. Use the primary archive for the talk because the supplied YouTube, daily.dev and dealer URLs did not open in this check. Exact SDL3 shipping details and claims of Toyota proprietary tire physics were not established. | [The Verge](https://www.theverge.com/games/875995/toyota-fluorite-game-engine) · [Phoronix](https://www.phoronix.com/news/Fluorite-Toyota-Game-Engine) · [autoevolution](https://www.autoevolution.com/news/toyota-announces-fluorite-not-a-car-but-a-game-engine-265468.html) · [Reddit discussion](https://www.reddit.com/r/gaming/comments/1qyfqch/toyota_developing_a_consolegrade_opensource_game/) · [Supplied video](https://www.youtube.com/watch?v=98n32VstnpI) · [Supplied daily.dev post](https://daily.dev/posts/the-new-toyota-game-engine-yes-that-toyota--dmpkzusdc) · [Supplied dealer mirror](https://www.diehltoyotabutler.com/toyota-announces-fluorite-not-a-car-but-a-game-engine/) |
| tcna-packages, ivi-homescreen-plugins and flutter-fluorite | Checked. tcna-packages advertises BSD-3-Clause. The official plugin tree publishes its own license and the external demo documents dependency on its embedded Filament integration. Compare simultaneous gauge and scene views, with plugin-specific terms and platform support verified for the exact files. | [TCNA Flutter packages](https://github.com/toyota-connected/tcna-packages) · [Official native plugins](https://github.com/toyota-connected/ivi-homescreen-plugins) · [Independent integration demo](https://github.com/chengboonrong/flutter-fluorite) |
| TurboMPC | Checked, MIT. Numerical trajectory/control optimization is relevant to a later AI driver or automated line-finding experiment. Keep track evolution and emergency controller behavior in separate fixtures. | [TRI repository index](https://github.com/orgs/ToyotaResearchInstitute/repositories) · [TurboMPC](https://github.com/ToyotaResearchInstitute/turbompc) |
| Toyota Driver Behavior Models | Narrow, CC BY-NC 4.0 in the repository LICENSE. Its report focuses on impaired driving and visual attention. It can inform offline driver-input variation. The supplied TRI landing page did not open in this check, and its page title alone does not support racing applications. | [DBM repository](https://github.com/ToyotaResearchInstitute/DBM) · [Supplied TRI project page](https://www.tri.global/our-work/human-interactive-driving) |
