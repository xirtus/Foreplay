# Rainline Ravine

Rainline is an original Foreplay environment study. The route follows a gravel
approach across a low stone causeway into a wet broadleaf ravine. The terrain and layout are generated in Rust. The close-range woodland also
uses textured beech and broadleaf meshes, photographed fern and mossy-rock
assets, and provenance recorded in [the asset manifest](data/PROVENANCE.md). It runs without mounted source assets.

The [Rainline Realism Megawave report](../../../../../docs/design/rainline-realism-megawave.md)
tracks the next playable route, Oxide integration, and native evidence gates.

```sh
cargo run --locked -p foreplay-player --bin rainline
cargo run --locked -p foreplay-player --bin rainline -- --capture /tmp/rainline-review
cargo test --locked -p foreplay-player --bin rainline
```

Walk with WASD and hold Shift to move faster. Click the view to look with the
mouse, or use the arrow keys. Press 1 through 4 to visit the causeway, creek, falls, and plunge pool. Escape releases mouse capture or closes the window. Run
with `--mute` to disable the desktop audio output.

## Editable Flora patch

Open [the saved Rainline fixture](data/flora-patch.fscn) as a Flora workspace.
Expand **Rainline Flora patch** in WorldForge to adjust the pinned leaf cup
and twist or a companion plant's size, wind response and relative position.
**Apply patch** groups the changes into one undoable command. Save the FSCN
scene and use it as the input for a player replay. The hornbeam stays on the
pinned Rainline site. A different tree seed requires rebinding its local leaf
correction.

```sh
cargo run --locked -p foreplay-editor -- --flora-workspace crates/foreplay-player/src/bin/rainline/data/flora-patch.fscn
cargo run --locked -p foreplay-player --bin rainline -- --flora-patch crates/foreplay-player/src/bin/rainline/data/flora-patch.fscn
cargo run --locked -p foreplay-player --bin rainline -- --capture-flora-patch /tmp/rainline-flora crates/foreplay-player/src/bin/rainline/data/flora-patch.fscn
```

The capture repeats the established hornbeam macro and adds a ground camera for
eight fescue tufts and three wild geraniums. It records a combined geometry
count and checks the saved growth anchor and companion mesh after a cold
recook. All three plants submit their poses to the same shader palette.

## RainGame 601 and player saves

In the regular game window, press **T** to enter the RainGame 601. Drive with
**WASD**, use **Space** for the handbrake, and press **P** to start or stop the
local storm. **F5** saves and closing the game saves the same slot. The next
launch resumes the player, 601, and the worn, wet state of the trail. **V**
enters the separate K10 drive.

For the native restart check and the drainage measurements, see
[Persistent contact trails](../../../../../docs/design/persistent-contact-trails.md).

In winter, the occupied 601 writes tire tracks from the wheel load and tread
slip. The near camera resolves the packed tread floor and berms in the local
shadow pass. The player journal stores the rut field and both loose and settled
snow clumps. The proof drives the normal 601 model on the timber terrace and
checks the Causeway support during the drive and after a cold reopen.

```sh
cargo run --locked -p foreplay-player --bin rainline -- --capture-snow-drive /tmp/rainline-snow-drive
```

Use a fresh output directory. `--verify-snow-drive` runs the same drive and
journal checks without rendering frames.

### Voxel snow ledge

The winter ledge fixture uses the same 601, terrace, and rake camera. Loaded
tires can fracture the 3D crust. Detached pieces retain their own motion and
save with the ledge's cut, the tire tracks, and the rest of the winter pack.
The local shadow pass uses the same slab geometry as the visible scene.

```sh
cargo run --locked -p foreplay-player --bin rainline -- --capture-snow-ledge /tmp/rainline-snow-ledge
```

`--verify-snow-ledge` runs the contact, protected Causeway support, and cold
reopen checks without rendering. The motion capture also writes the intact
starting journal, which the ordinary player can open for an interactive pass.

```sh
cargo run --locked -p foreplay-player --bin rainline -- --player-save-dir /tmp/rainline-snow-ledge/intact-player-journal
```

## Footprints and slides

Press **F6** to visit the timber foot trails. Walk with **WASD**, sprint with
**Shift**, and press **Left Ctrl** while sprinting to slide. Mud, sand, and
snow retain footprints, raised rims, and slide tracks. The player save keeps
the marks and their water when you quit. **P** toggles the local storm, and
Neptune supplies and receives water where the terrain and pool levels allow.

### Shared snow sandbox

Run `--play-deep-snow` for the bounded Rainline drift where the K10, walking
boots and hand tools change the same snow cells. Use **V** to switch between
walking and the K10 and **C** to switch between the first-person and mounted
Oxide Andreas view. **G** digs, **P** packs, **R** throws a snowball, **Q**
places the next wall course, and **E/F** rolls and stacks snowman pieces.

**F5** saves the shared-snow slot, and closing the sandbox saves it as well.
The journal restores the field, K10 and its bow/spray state, carried and
in-flight snow, wall course, snowman and player view. The round-trip gate is:

```sh
cargo test --offline --locked -p foreplay-player --bin rainline \
  shared_snow_journal_reopens_the_exact_field_and_midair_snowball -- --nocapture
```

The third-person Andreas rig samples the existing Oxide HyperMotion idle/walk
clips for its spine, head and arms. `BootRig` remains the authoritative leg
and snow-contact solver; the `--capture-deep-snow` walk/profile views now also
render the Andreas GLB rather than the old procedural body.

## Falling rain and snow

The live shared precipitation pass is `foreplay_render::precipitation::PrecipitationPass`.
In winter, Rainline shows falling snow. Press **P** to toggle rain: outside
winter that shows rain; during winter the same toggle shows a mixed sleet
configuration (snow plus a smaller rain intensity). Snow uses procedural
sixfold crystal silhouettes with a soft subpixel splat, a six-lobe star, a
branched dendrite and a hero tier by projected diameter. Rain uses a sampled
0.5–5 mm drop distribution, the Atlas/Gunn–Kinzer terminal-speed curve and a
shutter-derived velocity-aligned streak. The pass is depth-tested against the
main scene depth with no depth write, and draws after the opaque composite but
before the water layer. It does not own snow depth or wetness mass.

The deterministic native capture writes 1440 × 900 winter snowfall (vista,
creek and a narrow flake-detail view against the waterfall rock), winter sleet
and summer rain from the real Rainline world and the live pass. Every live
shot names a same-camera, same-time zero-intensity control. The flake-detail
shot uses the existing creek eye with a 34° lens and a presentation-only
near-shell partition (16% of the same ids in a 3.2 m shell); particle
diameters, the 0.6–12 mm range and terminal-speed samples are unchanged. Use a
fresh output directory; the receipt records adapter/backend, camera, fixed
time, `role`, `view`, paired `control`, active counts, snow LOD counts, draw
calls, capture wall time (including readback, not a GPU timestamp) and image
fingerprints. The per-pair RGB difference thresholds are in the evidence
`diff-analysis.json`.

```sh
cargo run --locked -p foreplay-player --bin rainline -- --capture-precipitation /tmp/rainline-precipitation
```

Completed captures, the public test/capture receipt, detail crops and
`diff-analysis.json` live under
[the rain and snow precipitation evidence](../../../../../docs/design/foreplay-road-tool-evidence/rain-snow-precipitation/).

### High-shutter near-drop lens preview

`--capture-rain-lens OUTPUT_DIR` exercises the first near-drop liquid-lens
slice. It is a presentation-only screen-space partition of the same
deterministic 0.5–5 mm rain ids, with a 3 px soft-lens → 6 px hero diameter
gate and a 1.25-diameter shutter-smear gate. Default lens settings are off;
the default 1/48 s path remains the ordinary streak.

```sh
cargo run --locked -p foreplay-player --bin rainline -- --capture-rain-lens /tmp/rainline-rain-lens
```

The command writes six 1440 × 900 shots at the summer creek view: 1/48 s
streak control and gate-closed control, 1/2000 s hero and hero-control, and
1/4000 s field and field-control. The hero shot aims candidate 563 across a
leaf/sky edge; its detail crops and the receipt are in
[the raindrop-lens evidence](../../../../../docs/design/foreplay-road-tool-evidence/raindrop-lens/).
The seam samples the resolved opaque colour and depth targets (so no
transparent water/falls and no TAA yet); see
[the implementation notes](../../../../../docs/design/raindrop-lens-implementation.md).

## East timber mud trail

Press **M** to walk the east timber terrace. Press **V** to start or leave
the Chevrolet K10. Use **W** for throttle, **S** for brake and reverse,
and **A/D** to steer. Hold **Shift** for full throttle. Stop and release the
throttle before shifting between **H** for 4H and **L** for 4L. Press **C**
to switch between the chase camera and the driver's seat. Press **R** for
one windshield wipe.

Causeway's dirt support carries wheel-cut ruts, loose rock and graded shoulders.
The authored rain and wear history sends runoff into four local Neptune
shallow-water grids and deposits sediment splats along the wheel paths.
The Kotor K10's 120 Hz tire solver reads those same ruts, water depths and
causal grip values. Loaded tires leave fresh deposits based on measured slip work
and the local wet soil. Rainline loads the [K10 coach asset](../../../../../docs/design/k10-coach/README.md)
from `docs/design/k10-coach/K10.glb`. Set `CAUSEWAY_K10_GLB` to use a staged
copy of the same articulated asset.

```sh
cargo run --locked -p foreplay-player --bin rainline -- --capture-mud-trail /tmp/rainline-mud
```

The persistent contact-trail fixture uses the RainGame 601 to mark the mud,
move out of the local render window, reload the saved trail and drive back over
the wet ruts. The headless verification and matched captures are documented in
[Persistent contact trails](../../../../../docs/design/persistent-contact-trails.md).

The capture writes a trail view, a rut close-up, a frame from the driven
replay and a receipt for runoff, wheel contacts and wet grip.

The middle crossing has a deep wheel line and a shallower submerged shelf.
The depth receipt reports free water and saturated clay separately. Four
smaller puddles stay on the approaches and exit. Loaded K10 tire footprints
sample the shared causal field and Neptune stage, with distributed water load
on the chassis, wheel-driven surface wakes and airborne Gaussian mud.

```sh
cargo run --locked -p foreplay-player --bin rainline -- --capture-mud-comparison /tmp/rainline-mud-film
```

This requires FFmpeg. Both runs use the same parked start, rear locking
differential, terrain and driving policy. The native 120 Hz preflight requires
both transfer ranges to reach deep water and climb out under their own power.
The film has matched head-on, low suspension, cab-wipe and runoff views, with
the 4H exhaust and contact sound biased left and 4L biased right.
`comparison.json` records wheel load, slip, travel, locker engagement, coating
and runoff. See [the photo references and filming plan](mud-reference.md).

Review the two fixed cameras together after material or geometry edits. The
shoulder should grade from packed clay through exposed rock and wet litter to
the native forest floor, with no triangle outlines at the transition. At the
waterline, look for the darker damp margin outside the puddle and the visible
bed at the thinnest edge. The wider view should show foreground plants and
staggered canopy behind the road while keeping the tire lanes legible.

`cargo test --locked -p foreplay-player --bin rainline mud_` checks that the
drawn mesh and tire support agree, the native terrain color is preserved at
the terrace boundary, the damp margin leaves Neptune's water ledger intact,
and the K10 climbs out of the wet ruts in both 4H and 4L and deposits fresh mud.

## Waterfall bank wetting

Rainline uses the same Gaussian water deposition as Oxide's waterfall. Current
Neptune lips seed a bounded four-second spray exposure on the exposed terrain
around the plunge pool. Terrain height qualifies the material lookup so
overhangs, cave ceilings and separate supports stay out of the bank film.
Cold reopen reconstructs the same film from the restored water state.

```sh
cargo run --locked -p foreplay-player --bin rainline -- --capture-bank-film /tmp/rainline-bank-film
```

This records matched dry and wet views at the falls and shoreline, verifies
that restoring the dry control restores its pixels, and reports the retained
spray volume and open-boundary remainder.

## Live RockForge editing from Polymour

Start Rainline with its local authoring connection enabled.

```sh
cargo run --locked -p foreplay-player --bin rainline -- --live-authoring
```

Press **8** to frame the creek boulder. In the Foreplay editor, open the
Polymour **Model** dock and expand **Rainline RockForge boulder**. With the
default address `127.0.0.1:49731`, press **Read boulder state**, add about
**2 m** to **World X**, and keep **World Z** at its current value. Press **Move
boulder**. The dock shows the new revision once the player submits its frame. Enter
the original coordinates again to move the boulder back. A second editor or an
outdated revision requires a fresh read. The player accepts placements only
within the small authored creek reach and rejects a move that would overlap
the walker.

One background cook prepares the new RockForge mesh and exact triangle walking
support, moves the obstacle in the running Neptune grid, and recooks sedges
near the old and new rock footprints. The player swaps the render and contact
data together. When the editor covers Rainline, the player can submit an authoring
frame to a private render target and show the revision when the window is visible.
After the edit, later Neptune ticks refresh the rendered water surface. The player
keeps its camera, clock, water history, road, and distant forest through the swap.

Run the native replay to exercise the same authoring client and transaction
with no manual viewport interaction.

```sh
cargo run --locked -p foreplay-player --bin rainline -- --verify-live-edit /tmp/rainline-live
```

The replay saves matched before, edited, water follow-through, and restored
frames. Its receipt records walking support, water volumes and face flux, local
Flora edits, stale request rejection, and the advancing Neptune tick.

## Live Causeway ditch editing

With `--live-authoring` enabled, press **9** to frame the west-abutment ditch.
Open **Rainline western ditch outlet** in Polymour’s **Model** dock and press
**Read ditch state**. Leave **World X** at `0.14`, change **World Z** from `22.18`
to `23.02`, and press **Move ditch outlet**. The boulder and ditch share the
same committed revision. Read the current state before editing either one.
Use **Undo live move** and **Redo live move** in either panel to revisit its
confirmed positions during the session.

Rainline draws and walks on the recooked ditch triangles while the Causeway
deck and travel surface retain their support. The original inlet keeps its
stored and queued water, and its discharge enters the new Neptune receiver.
Flora re-evaluates the old and new ditch margins and reuses plants outside the
affected area. Enter the original coordinates to restore the ditch geometry
and route subsequent runoff to the original receiver.

```sh
cargo run --locked -p foreplay-player --bin rainline -- --verify-live-ditch /tmp/rainline-ditch
```

The replay measures contact against the published mesh, protected road support,
both runoff receivers, the volume ledger and flow delta, and changed plant slots.
It saves before, edited, follow-through, and restored frames.

For a fixed-camera motion capture and a saved ditch checkpoint, use a new output directory.

```sh
cargo run --locked -p foreplay-player --bin rainline -- --capture-live-ditch /tmp/rainline-ditch-motion
```

The replay records the same camera as key **9**, checks water transfers before
and after the edit, and recooks the saved project into a fresh player instance.
The timeline includes measured runoff at the rendered water tick and the
projected channel line for a diagnostic overlay. It also records the bank
support and checks all Causeway support stations before, during and after the edit.

## Sculpt the live bank and pin sedges

In the same Polymour panel, open **Bank sculpt and plant pins** and click
**Read bank state**. Enable **Sculpt a bank cut**, then set the center, radius,
and depth. Set a second world position and click **Pin nearest sedge** to
select a plant. Edit its root position as needed. **Apply bank edit** publishes
the cut and up to four pins together. Undo and redo operate on the whole edit.
Pins keep their authored horizontal positions and follow the rebuilt bank
height. The cut tapers toward the road and outlet throat, and pin placements
inside the channel or road clearance are rejected.

```sh
cargo run --locked -p foreplay-player --bin rainline -- --capture-live-bank /tmp/rainline-bank-motion
```

The fixed-camera replay applies a cut and two pins, moves the outlet to force
another cook, saves the recipe, and opens it in a fresh Rainline session.
The receipt checks matching collision, plant roots, protected road support,
and runoff through the new outlet.

## Save and reopen a Rainline project

```sh
cargo run --locked -p foreplay-player --bin rainline -- --live-project ./rainline-project.json
```

In Polymour’s **Rainline western ditch outlet** panel, click **Read project
status**, then **Save Rainline project** after a ditch, boulder, or bank edit.
**Reload saved project** restores the placements and bank recipe in the running player.
Starting Rainline with the same path opens the last saved state. Live move
history resets on reload.

The boulder panel also has **Read project status**, **Save Rainline project**
and **Reload saved project**. The saved revision and Neptune tick are shown
beside the project controls.

The file records both authored positions, the bank recipe, Neptune tick, depth, face flux,
foam, and Causeway water storage and outfall queue. Rainline regenerates
walking support and nearby Flora before submitting the restored state as one
frame. A rejected checkpoint leaves the running reach intact.

```sh
cargo run --locked -p foreplay-player --bin rainline -- --verify-live-project /tmp/rainline-project-proof
```

The replay saves a project, supersedes it with an unsaved move, reloads it
through the Polymour connection, and opens it in a new player session.
Use an output directory with no existing `rainline-project.json`.

For the boulder motion proof, use the same camera as key **8**.

```sh
cargo run --locked -p foreplay-player --bin rainline -- --capture-live-rock /tmp/rainline-rock-motion
```

It records PNG frames, a per-frame timeline, the saved project, and a
verification receipt. The replay uses the Polymour authoring connection to
move, save, supersede and reload the boulder. The final section opens the
saved file in a fresh player and checks collision, the water checkpoint and
the regenerated rock and plant meshes.

## Live RockForge cave portal

Run with `--live-authoring` or `--live-project PATH` and press **0** to frame
the east-bank cave outlet. In Polymour’s **Rainline RockForge cave portal**
panel, click **Read portal state**, leave **World X** at `4.62`, change
**World Z** from `42.90` to `44.02`, and click **Move portal**. The inlet is
fixed. **Undo live move** restores the previous portal position.

The two terrain tiles use the same RockForge cook for drawing and Rapier
support. Flora recooks the affected part of the old and new portal footprints.
Neptune keeps a separate underground shallow-water grid fed by rain at the
inlet. The outlet transfers water to the surface creek against the receiving
water level. Portal edits retain stored underground water and recompute the
outlet coupling. Rainline publishes the cave, collision, Flora and rendered
water together. Saving a Rainline project also saves the cave portal and the
underground water checkpoint.

```sh
cargo run --locked -p foreplay-player --bin rainline -- --verify-live-cave /tmp/rainline-cave-live
```

The replay drives the Polymour connection, walks the matching Rapier collision
meshes in both directions, measures redirected outflow and compares the
reopened project. Use an output directory with no existing
`rainline-cave-project.json`.

## FSCN caves, navigation, and stacked flow

```sh
cargo run --locked -p foreplay-player --bin rainline -- \
  --live-caves cave.fscn rainline-project.json 814:1:0:end
```

The selector specifies the starting RockForge source node index and
generation, zero-based passage index, and endpoint. Rainline loads the whole
cave overlay. In the **Rainline RockForge cave portal** panel, click
**Read cave portals** and select any listed endpoint. **Move portal** edits the
selected endpoint in XZ while retaining its authored elevation. **Check walking
route** queries the currently published navigation. Press **0** to frame the
active endpoint.

Terrain tiles use the Rainline 0.5 m lattice and meet the surrounding terrain
at equal elevations. The loader accepts connected and disjoint terrain tile
groups inside the playable Rainline terrain and protects the existing
Causeway. Project checkpoints bind to the source FSCN. They restore the active
endpoint and every saved portal move. Use a separate project file for a
different authored scene.

The navigation graph samples Rapier support and capsule clearance in 3D.
Nearness in XZ alone creates neither a walking shortcut nor a Neptune
connection. Eligible downhill passages own independent shallow-water layers.
A shared 3D endpoint transfers water to the next layer. At a split, receiving
openings share the discharge according to their widths and hydraulic heads.
An open outlet within the creek grid transfers to surface water. Closed
outlets retain their water. Each layer keeps its state when an endpoint moves.

For a pressurized passage, set `rainline_neptune_surcharge_m3` on its FSCN
RockForge source to a map from passage index to initial surcharge volume in m³.
The passage crown comes from native cave collision. Water above a filled
section's crown is stored as pressure head capped at 1.5 m of water. That head
can drive flow over a rising sill or back into a connected passage. Rendered
water stays below the crown.

```sh
cargo run --locked -p foreplay-player --bin rainline -- \
  --verify-live-cave-scene /tmp/rainline-fscn-cave-proof
```

The replay writes and loads an FSCN scene with three terrain tiles and two
vertically overlapping passages, then drives the normal Polymour connection.
Use a new output directory for each run.

```sh
cargo run --locked -p foreplay-player --bin rainline -- \
  --verify-live-cave-pressure /tmp/rainline-pressure-cave-proof
```

This replay selects and moves both outlets of a pressurized split, walks the
updated routes with the Rapier capsule, and checks branch and surface transfers.
It also reloads the checkpoint while Rainline runs and cold opens the saved
project to compare both edits, the active endpoint, Flora, and Neptune state.

## Hornbeam comparison

Press **5** for the trunk, **6** for the crown and **7** for a close look at a
living shoot. Press **B** to swap the procedural hornbeam and the existing
beech scan at the same placement without moving the camera. The shoot view
frames a branch on the procedural tree.

The [Rainline hero recipe](../../../../foreplay-ir/data/rainline-hornbeam.flora.json)
is also a WorldForge Hornbeam preset. Open a saved scene with
`foreplay-editor --flora-workspace scene.fscn` to see its tree beside the leaf
and canopy controls. The comparison accepts either the saved scene with one
Flora tree or a standalone recipe.

```sh
cargo run --locked -p foreplay-player --bin rainline -- --capture-hornbeam /tmp/hornbeam-review
cargo run --locked -p foreplay-player --bin rainline -- --capture-hornbeam /tmp/hornbeam-edit scene.fscn
```

The command saves matched trunk and crown images, a procedural shoot close-up,
the resolved recipe and a native capture receipt.

For motion, capture five seconds at 24 fps from the original fixed macro view.
The same recipe input is optional.

```sh
cargo run --locked -p foreplay-player --bin rainline -- --capture-hornbeam-wind /tmp/hornbeam-wind
ffmpeg -framerate 24 -i /tmp/hornbeam-wind/frame-%04d.png -pix_fmt yuv420p hornbeam-wind.mp4
```

## Paved road review

Rainline can recook the surveyed approaches as asphalt while using the existing
stone causeway deck, creek, woodland, and sky. The narrow 3.74 m tread has edge
markings and an unstriped center. The material uses the existing MatSynth
aggregate and normal maps, with a compacted chip-seal tread and an irregular
gravel shoulder.

~~~sh
cargo run --locked -p foreplay-player --bin rainline -- --capture-road-look /tmp/rainline-gravel-review
cargo run --locked -p foreplay-player --bin rainline -- --capture-paved /tmp/rainline-paved-review
~~~

Both commands capture the same two cameras and lighting time. The paved
receipt measures interior render triangles against the native height query
and checks the deck and creek bed separately. Both commands save their road
and bridge to `causeway-support.fscn`. Rainline remains a walking and visual
study. Use the Fernbank fixture for the paved driving replay.

## What the scene exercises

- Foreplay places trees by canopy height, terrain and road clearance. Flora
  grows the procedural stands and understory. Mature beech, textured
  broadleaf trees and scanned ferns carry the foreground detail. Flora's
  shape profiles give the close leaves curved outlines and midribs. The
  photographed leaf masks also drive depth and shadow coverage.
- MatSynth bakes the road and supporting material sets at startup. Photographed
  bark, litter and mossy stone add detail to the native terrain and RockForge
  geometry. The ravine wall is a connected RockForge surface with shared
  dipping beds, intersecting joints, ledges and ferns rooted on the stone.
  The renderer
  uses sunlight shadow maps, screen-space contact shading and creek
  reflections, and atmospheric haze.
- The road uses Foreplay's Causeway-backed cook. The exported
  `causeway-support.fscn` contains the shared bed and independent deck
  support. The road uses the Timber Camp surface approach: metric tracks,
  raised gravel shoulders, and embedded chips. The tests reopen the fixture
  through the normal player, query both
  supports, and compare wheel-track heights against the scene within 1 mm.
- The creek is initialized and settled on a bounded Neptune grid. Its
  detected lip positions drive the attached cascade, the aerated plunge
  pool, and the Neptune GPU droplet streaks and spray volume. A
  deterministic road rain pulse feeds the west-abutment outfall on that
  grid at scene creation. The surface shader animates the rendered creek flow.
- Foreplay synthesizes canopy wind, water, and gravel footsteps. The capture
  command also exports a ten-second stereo audio preview.

`--check` verifies scene construction without graphics. `--capture` writes
six PNGs, the audio preview, an adapter receipt, and the native causeway
support fixture. `--tour` writes 192 frames intended for playback at 24 fps.

[Electric Dreams](https://dev.epicgames.com/documentation/en-us/unreal-engine/electric-dreams-environment-in-unreal-engine)
was studied for its use of canopy, rock assemblies, and flowing water. Rainline's
layout, watercourse, road and audio were authored for Foreplay. The asset
manifest records the CC0 material and model sources.

## Animals

`wildlife.rs` puts four deer, two elk, two snowshoe hares, two red squirrels, a bear,
two wolves, a coyote, a red fox, a mountain lion, a lynx, a bobcat and two raccoons
into the ravine. Eris (`foreplay-eris`) decides when each one eats, drinks, hunts, rests or
runs, and where; Fauna (`foreplay-fauna`) grows and moves the bodies. The file
surveys the drawn ground, creek, trunks and rocks once, finds meadows, cover and
drinking places by itself, and steers everybody between them. Skins are bent on the
graphics card. The bodies grow on other threads, so the ravine opens at once and the
animals are there some seconds later. All but the deer wear real fur: tens of
thousands of locks (`Body::furred`) that move with the skin. Animals out of sight are
not drawn, and those far off wear fewer locks. Each has the iris and pupil of its kind
(`foreplay_eyes`), which the shader draws on the ball of the eye.

They watch you from 27 m. A deer runs at 12 m, a wolf at 15 m, a bear at 7 m, all of
them sooner if you run. Prey also runs from whoever hunts it. The mountain lion hunts
deer and elk, the coyote, fox, lynx and bobcat hares and squirrels. When Eris says that a hunt
succeeds, the hunter runs its prey down and eats, and others come to what is left.
The three cats do not run their prey down. They creep up while it feeds, belly to the
ground, crouch and wait while its head is up, rush the last few metres and leap, on the
back of a deer or an elk (`living/stalk.rs` in Eris says when, `Walker::leap` in Fauna how).
From the start of its rush to the end of its leap a mountain lion covers 10 m or less, as
measured (Laundré and Hernández 2003). One that is seen too soon gives up: the
lynx after 24 m, the bobcat after a jump that missed.
What a cat catches does not drop dead. The cat hangs on with both paws and bites, a deer
at the throat and a hare at the nape, the prey staggers on under its weight and is pulled
down on its side, on dry ground if there is any near, and kicks ever less while the cat
holds its bite. A doe fights for a minute, an elk for two, a hare for two or three seconds
(`Kill` in `living/stalk.rs`; fawns under one minute and large bucks over two were measured
by Wang and others 2015, Movement Ecology 3, 2; the rest, and where the paws grip, are
guesses). Then the cat walks round the legs to the belly and eats. Everybody near who is
prey runs from it.
Once nothing is left and nobody looks, another animal comes in from far off. Where the
creek is too deep for its legs, a small animal swims. Squirrels do not climb yet.

They run about half as fast as the fastest of their kind in the open, which are from
Garland 1983 (J. Zool. 199, 157-170). The mountain lion's 14 m/s comes from collars on
two wild ones fleeing hounds (Bryce, Wilmers and Williams 2017, PeerJ 5, e3701); it is a
short peak worked out from the collar's shaking, not timed. The lion's and the lynx's
walks were filmed (Day and Jayne 2007, J. Exp. Biol. 210, 642-654), and the bobcat walks
like the lynx. The runs of the bobcat and the lynx (no measured one was found), the other
walks and how close they let you come are guesses.

`flock.rs` adds a great horned owl and three crows. Eris drives them too: the owl
sleeps on a branch by day and drops on mice from it at night, the crows go about on
the ground, come to what lies dead and roost. The file finds branches of the right
thickness with room over them, and lays each flight clear of trunks and crowns.
A golden eagle and two turkey vultures circle over the trees by day and roost on strong
branches: the eagle folds its wings and falls on a hare or a squirrel when Eris lets it
have one, the vultures come down to a carcass, and both leave when you are 15 m away.
`salmon_run.rs` keeps five sockeye salmon in a sunny stretch of the creek below the
falls: they hold against the stream and shoot away from whoever steps up to the bank.
The bear does not catch them yet, and the owl's mice are not seen.
`rainline --capture-flock OUT` takes their pictures.

`rainline --capture-wildlife OUT` takes pictures of all of them eating, drinking,
resting and hunting without a window, or only those whose names begin with the words
after it, such as `hunt-puma elk`. `film-puma-deer`, `film-puma-elk`, `film-lynx-hare`
and `film-bobcat-hare` write a hunt as pictures, 24 for each second, only when asked for.
`RAINLINE_WILDLIFE_SIZE=1920x1200` makes the pictures larger.
