# Persistent contact trails

A contact can leave a surface that the next contact has to cross. Rainline tests
this with the RainGame 601 on the existing mud trail. The vehicle records its
tire load and slip while braking and turning, exits a 20 m focus area, reloads
the saved trail, and returns through the wet marks.

The 601 uses the firm side of the Rainline terrace. The playable approach
uses a continuous crossfall through the axle crossing and feathers into the
native upper terrace. The renderer and the wheel solver use the same bed
profile, and persistent cuts begin on the soft part of the route.

## Surface and presentation

`foreplay_terrain::contact_trail` stores depth, raised material, compaction,
shear, pigment and retained water on sparse world tiles. The support ID is part
of every key. Stamps placed on a deck and on the ground below it can share XZ.
An oriented, swept contact stamp avoids gaps as the vehicle changes speed.
Material-specific coefficients control the response to the same load and slip.
Apply the stamp after the contact solve so it affects the following tick.

On a boot landing, a per-foot tracker writes the first print and applies only
additional load to that print while planted. Lifting rearms the tracker. A slide
can supply sweeps from the body parts actually touching the surface. The
material coupons exercise both of these input paths with fixed geometry and
loads. Rainline's live driving fixture exercises the tire path.

`TrailWindow` is a CPU reference for the local presentation map. Holding an
immutable committed state, it snaps to integer texels, saves overlapping samples
and reconstructs newly exposed cells from world coordinates. Rendering and
camera position leave the committed trail state unchanged. The native Rainline
renderer cooks a close ground patch, resamples its normals and material response,
and draws water at the measured sample depths. The renderer uses the same trail
state sent to gameplay. The projection targets 2 cm spacing near the skid and
3.5 cm across the surrounding patch.

## Reproduction

```sh
cargo test --offline --locked -p foreplay-terrain --lib contact_trail
cargo run --offline --locked -p foreplay-player --bin rainline -- \
  --verify-contact-trail /tmp/rainline-contact-trail-proof
cargo run --offline --locked -p foreplay-player --bin rainline -- \
  --capture-contact-trail /tmp/rainline-contact-trail-native
```

The verification command emits a serialized trail, wheel telemetry, a native
drive receipt and matched material coupons. The capture command also renders
the fixed-camera progression and a separate 601 frame. [Road tool review](foreplay-road-tool-review.html)

Agents can call `foreplay/terrain_contact_trail_preview` through MCP with
`stamps` and optional `rain` and `probes` arrays. Set `cell_size_m` to choose
the preview sampling density. Each stamp takes `support_id`, `kind`, `material`,
`start_xz_m`, `end_xz_m`, `direction_xz`, `half_length_m`, `half_width_m`,
`load_n`, `slip_work_j` and `wetness`. A rain item carries `support_id` and
a `step` with rainfall, infiltration and evaporation in metres. A probe takes
`support_id`, `position_xz_m`, `material` and `base_wetness`. The tool returns
stamp and water receipts and before/after samples including relative grip.

The controlled fixture applies rain to the marked cells and transfers excess
to adjacent cells on the same support. Its reference ledger treats the
undisturbed base as level within each transfer.

## Playable Rainline

Start the Rainline player. Press **T** to enter or exit the RainGame 601,
**WASD** to drive, **Space** for the handbrake, and **P** to toggle the local
test storm. **F5** and normal quit write the player slot. The next launch
restores the player view, 601 pose and motion, trail relief and grip state,
retained water, and the local Neptune receiver grids and inlet queues. Use
`--player-save-dir PATH` to choose a separate profile. **V** still opens the
K10 mud drive.

The gameplay tick feeds measured tire contacts into the sparse terrain field.
The collision height, normals, material response, and live terrain mesh sample
that field. Water follows the deformed bed and surface head. Spill from the
marked strip can enter a nearby Neptune pool when the gradient and downstream
head permit it. The receiving grid advances its own water and flow state.
Runoff outside those catchments is accounted for at the boundary.

```sh
cargo build --offline --locked -p foreplay-player --bin rainline
python3 scripts/verify_rainline_contact_play.py target/debug/rainline /tmp/rainline-601-restart
```

The verifier opens the actual game window twice with an independent player
slot. Automated controls travel through the game's driving tick. The first
process drives away and quits through the normal save path. The second renders
the restored terrain before stepping it, then returns to test loaded wheel
contacts. The replay accelerates the local storm so one drive records both
retention and drainage. The output contains both process logs, two wheel
traces, drainage and drive receipts, and matched native captures.

## Walking and sliding

The timber terrace has three soft-ground sections for mud, sand, and snow.
The snow strip is a contact-test fixture with a fixed starting thickness.
Landscape snow needs continuous coverage and drifting that follow the native
terrain.
Press **F6** to visit the trailhead. Walk with **WASD**, sprint with **Shift**,
and press **Left Ctrl** while sprinting to slide. The fixed gameplay tick alternates planted left and right
boots, applies their increasing load at the same landing, and sweeps a
continuous slide mark as the player actually moves. The slide uses the
surface slope and grip, so each material slows the player differently.

The 12.5 mm foot field stores tread lugs, the surrounding raised material,
and the slide relief as terrain samples. Its rounded outsole response varies
the pressure from heel to toe and redistributes displaced material into
the rim. The ground mesh and collision share the same surface layer. The
player journal packs up to 96,000 foot cells separately from the coarse 601
field. Older player slots open with an empty foot field and keep their 601
tracks.

The terrace’s Neptune pools and the foot field exchange water when the bed
gradient and water level permit it. Sand absorbs more of the contact water,
snow contributes a limited snowmelt supply, and mud depressions can hold
standing water. Water volumes and the remaining snowmelt allowance survive
the same save as the marks.

```sh
cargo build --offline --locked -p foreplay-player --bin rainline
python3 scripts/verify_rainline_foot_play.py target/debug/rainline /tmp/rainline-foot-restart
```

The native test walks and slides on all three surfaces, leaves the patch,
quits, and reopens the normal player slot in another Rainline process. It
captures the restored marks and water before the next simulation step.

## Experiments

| Experiment | Measurement |
| --- | --- |
| Material coupons | Deliver the same planted boot, swept tire and slide inputs to snow, sand and mud. Measure landing and loaded depth, then compare tire and slide responses. |
| Track memory | Move the presentation window by one texel, leave the region, then return. Measure overlapping texel reuse and check that the reconstructed mark equals its original projection. |
| Rain, drying and rewetting | Run the same storm twice with evaporation in between. Check the dry rut survives, water returns to the same cells and the wet material response repeats. |
| Skid reconstruction | Fit the dominant line of a shear field from committed samples. Compare the recovered unsigned axis with the authored six-metre diagonal. Report anisotropy so a mixed or rounded patch can be rejected by consumers. |

The diagonal control establishes orientation only. Determining travel direction
or age needs time-ordered deposits or asymmetric tread. A full production pass
can reuse this query for in-world tracking and for replay diagnostics.

Further experiments include carrying wet sediment between supports, evolving
tracks under wind and fresh snow, and preserving small-scale sole or tread
detail with a material height profile. The Rainline terrace provides a local
Neptune integration to extend when testing snowpack and larger catchments.
Profile dense patch updates and GPU texture projection on the target hardware
before choosing the shipped detail budget.
