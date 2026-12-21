# Humanoit projects and provider handoff

Persona reads local `.humanoit` bundles and legacy JSON recipes. The reader
keeps authored body, face, look and pose settings, retains look and wardrobe
libraries when present, and checks embedded sources against the archive's SHA-256
receipts. It reads stored or deflated ZIP entries with per-entry and archive
budgets. Source names are display values. Embedded data is read in memory and
originals stay in their source application or workspace.

Inspect the project alongside the original or rigged export before deciding how
to use it.

```sh
cargo run -p foreplay-persona --example inspect_humanoit -- "/path/to/Character.humanoit"
```

Andreas, Old Fat Lady and Fat Man contain separate indexed DNA 2.5 body and face
attachments. Use their rigged GLB export when the authored surface, UVs, clothing,
and animation need to carry into the existing scene placement path. A DNA
attachment preserves the underlying data for inspection and conversion. The
assembled look uses the exported GLB while effect settings and wardrobe recipes
still need mapping into Persona's runtime.

Humanoit documents its own distinction between editable projects and rigged
exports. The archive reader was implemented against the project format in
revision `29ef3b4d`. [Humanoit editor guide](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/docs/editor.md)

## Publish a paired project and GLB to Persona

Choose the editable Humanoit archive and the matching GLB preview or rigged export.
The handoff lists the GLB's authored facial controls, then identifies which saved
expression values can use those controls. The default keeps the exported pose.

```sh
cargo run -p super-persona --bin persona-humanoit -- inspect "/path/to/Character.humanoit" "/path/to/Character.glb"
cargo run -p super-persona --bin persona-humanoit -- publish "/path/to/Character.humanoit" "/path/to/Character.glb" "/path/to/New Persona Character"
cargo run -p super-persona --bin persona-humanoit -- verify "/path/to/New Persona Character"
```

Publish creates a portable directory with the untouched `Source.humanoit`,
`Character.glb`, a normal `Character.persona.json`, and a handoff receipt containing
both source digests and the pinned Persona revision. Move the directory as a unit.
Verification recalculates the receipt and loads the pinned revision, including
after you publish later edits. The operator chooses the source pair. The receipt
records the pair and checks its integrity across moves.

Pass `--neutral-export` to inspect or publish when the GLB has a neutral base
pose. Under that option, a nonzero Humanoit `lookX` or `lookY` is split by sign
into the named left/right or down/up gaze morph. Blink and jaw opening can map
to matching authored targets. Ordinary posed GLBs can already include the look
or expression, so applying saved values again can stack the deformation. For
that reason pose retention is the default. The import reports missing or
ambiguous targets, preset names, and raw expression overrides. Simultaneous
bilateral and individual blink settings stay in the original recipe pending
an evaluation that preserves their interaction. [Humanoit facial control definitions](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/src/head/catalog.js) · [Humanoit expression evaluator](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/src/head/rig.js)

Andreas, Old Fat Lady and Fat Man each published with four authored gaze
morphs and their original rigged GLB. None of these source archives has an
active semantic facial expression. The handoff kept their base geometry,
look, outfits and pose byte for byte. The neutral-export regression uses
an authored expression fixture and verifies the mapped controls, the preserved
source pair and the historical revision after moving the publication.

### Save an edited expression back to a Humanoit project

Publish the complete set of expression overrides against the current
`Character.persona.json` revision, then export that revision to a new editable
project. Use the revision returned by `show-character`. This example uses a
fresh neutral handoff at revision zero and a character with left and up gaze:

```sh
cargo run -p super-persona --bin super-persona -- show-character "/path/to/New Persona Character/Character.persona.json"
cargo run -p super-persona --bin super-persona -- publish-controls "/path/to/New Persona Character/Character.persona.json" 0 '{"face/gaze_left":0.375,"face/gaze_up":0.625}'
cargo run -p super-persona --bin persona-humanoit -- save-project "/path/to/New Persona Character" "/path/to/Edited.humanoit"
cargo run -p super-persona --bin persona-humanoit -- inspect "/path/to/Edited.humanoit" "/path/to/Character.glb" --neutral-export
```

The returned receipt lists the saved revision, expression settings that
changed, and any Persona controls that remain in the Persona document. The
source handoff must have been published with `--neutral-export`. The export
reopens the edited recipe and checks that it restores the same gaze, blink and
jaw weights. It refuses to export conflicting directions, ambiguous aliases,
or expression overrides that would fail this check. The derivative retains
the source recipe values and attachments. Numeric values in untouched fields
keep their original JSON representation, including the fit coefficients.

The local fixture verifier publishes a real paired archive, sets nondefault
gaze, saves the derivative, and publishes it again. It compares the full
recipe, source attachment bytes, and both published revisions.
Andreas, Old Fat Lady and Fat Man completed that round trip with
`lookX = -0.375` and `lookY = 0.625`. Humanoit's upstream validator opened
each derivative and verified both embedded DNA files. Foreplay Player loaded
each restored character at revision 1 with two gaze controls and one source
skin.

```sh
PERSONA_HUMANOIT_ARCHIVE="/path/to/Character.humanoit" \
PERSONA_HUMANOIT_GLB="/path/to/Character.glb" \
cargo test --offline -p super-persona --test humanoit_handoff local_humanoit_archive_round_trips_real_gaze_and_keeps_full_recipe -- --ignored
```

### Edit body, face, neck and hair recipes

The recipe checkout writes an empty patch file pinned to the paired source
files and the current Persona revision. It also prints the values explicitly
stored in the archive. Edit only the fields you want to set inside the
`edits` object, keeping the receipt fields at the top of the file.

```sh
persona-humanoit recipe-checkout "/path/to/Paired Character" "/path/to/Recipe Edit.json"
persona-humanoit recipe-save "/path/to/Paired Character" "/path/to/Recipe Edit.json" "/path/to/Edited Recipe.humanoit"
```

Example `edits` object for an Epic v3 project that has no saved groom:

```json
{
  "body": { "shoulder": -6, "waist": 12 },
  "face": { "jawWidth": 18, "noseWidth": -12 },
  "neck_fit": { "length": 6, "width": -3 },
  "hair": {
    "visible": true,
    "color": "#713b20",
    "preset": "waves",
    "length": 118,
    "density": 8100
  }
}
```

Body supports arm length, rib width, head width, hips, shoulders, thighs and
waist as relative percentages. Face supports cheek volume, chin length,
eye spacing, jaw width and nose width in Humanoit's signed slider units.
Neck fit length uses millimeters and width uses percent. The hair length
slider uses percent and density is a strand count. Built-in Studio preset
insertion is available for recipes without a saved groom.
The save also rejects out-of-range controls, stale character revisions,
and a mismatching source digest. Other recipe fields preserve their exact
stored values.

The edited Andreas project reopened in the actual Humanoit normalizer and
was evaluated using its original attached body and face DNA. Its solver
moved 42,307 body vertices and 6,676 head vertices. Hair Studio fitted 8,100
Waves fibers and an independent length comparison changed all 480 guide
tips with their roots held at the same positions. Persona rendered the
evaluated mesh and sampled fiber ribbons for visual inspection.

Open the edited recipe in Humanoit and pair a new export to use its updated
shape and appearance in Persona. Native evaluation of these body and head
parameters, the original Hair Studio groom, wardrobe recipes, and
appearance shaders still needs the corresponding rig and surface
implementations.

### Native jaw and nose width controls

The separate **Andreas Native Head Study** uses the original user's Humanoit
body and face DNA with Humanoit's matching topology. The original Tripo
export has a 15,240-vertex skin mesh. The new clay reference uses Humanoit's
56,742 UV-split vertices and 342 joints. It keeps the reference UVs, materials,
joint weights, inverse binds, and diagnostic eye meshes through the morph
append. The Tripo skin and wardrobe belong to its original topology.

The local major controls are **Jaw width wider**, **Jaw width narrower**,
**Nose width wider**, and **Nose width narrower**. Each starts at zero and
reaches the corresponding Humanoit slider value of +64 or −64 at weight
one. Use one direction per axis. All four endpoints reconstructed the
upstream vertex positions exactly in float32. Four tested in-range singles
and two-axis poses had a maximum vertex error of 0.000240 mm. The neutral
Persona render was pixel-identical to the reference. The tested mixed
pose differed from the exact upstream sample in two pixels by more than two
RGB levels through the same native morph render path. Foreplay Player opened
the revisioned scene with the two active controls and a source skin.

The helper `scripts/bake-persona-head-basis.py` accepts an exactly matching
neutral GLB, sampled endpoints and measured held-out geometry. It retains the
original binary payload before the new morph data. The verification covers
the tested samples within the −64 to +64 range for the two controls. Further
head features and runtime hair or body solving remain separate work.

### Native waist, forearm and thigh width controls

The separate **Andreas Native Body Study** adds six one-way controls for
widening or narrowing the waist, forearms and thighs. An active slider reaches
the corresponding Humanoit ±12% endpoint at weight one. The source mesh,
342-joint skin, inverse binds, body UVs, clay materials and eye geometry are
preserved. The clay study carries neither the Tripo clothing nor a refitted
outfit. Use one direction per body region.

The `Humanoit flex and counterpose` clip uses the installed upstream solver's
captured local joint channels on the fixed source rig. In the sampled poses
these width controls leave the main shoulder, elbow, wrist, hip, knee and foot
pivots within 0.001 mm of the posed neutral. Some corrective helper joints
move in the upstream shape and retain their original bind in Persona.

At the sampled keyframes, the largest error in the *shape change* across
the six endpoint shapes and two held-out combinations was 0.341 mm.
Measured separately, the fixed-rig posed baseline can differ from the
upstream surface by 6.70 mm at its worst vertex. Native Player reopened the
revisioned scene and showed the same mixed body edit through both poses and
the return to rest. It left the two eye meshes identical with the controls
on or off. The native viewport comparison was within 0.256 mm for the mixed
held-out shape in the reach pose.

Shoulder span and arm length need a varying bind and joint placement. At
+10%, those controls move the original elbow by 17.02 and 26.87 mm
respectively. The fixed-bind study leaves them out. The measured tolerances
apply to the recorded poses and sampled body width range.

The helper `scripts/bake-persona-body-basis.py` assembles the samples, checks
neutral positions and joint order, and verifies held-out shape effects under
the captured open-format clip before writing the derivative.

## Meshy, Tripo and Nano Banana

Use local GLBs downloaded from Meshy and Tripo through Persona's existing GLB
entry point. Keep an unmodified source file to check silhouette, face, outfit and
authored animation against any later fit or sculpt. Nano Banana provides
reference images for a later fitting or mesh-generation step. [Meshy task
API](https://docs.meshy.ai/en/api/v2/tasks) · [Tripo task
lifecycle](https://developers.tripo3d.ai/en/docs/task-lifecycle) · [Gemini
image generation](https://ai.google.dev/gemini-api/docs/image-generation)

The native `provider_jobs` ledger serializes into project state and records
the reviewed provider, requested operation, exact request digest and credit
estimate. It reserves the local submission before an external request. If the
process restarts before obtaining a remote receipt, it holds that intent for
reconciliation and rejects an equivalent request under a new local ID. The
project store needs to persist the submission intent as one revisioned write
before a connector contacts the provider. Once a response is recorded, the
ledger binds downloaded bytes to that result's receipt so the chosen artifact
can be verified before intake.

Studio and agent job screens, provider adapters, credential storage and live
consent flows remain to be integrated. The current ledger exercises lifecycle
and receipt handling offline.
