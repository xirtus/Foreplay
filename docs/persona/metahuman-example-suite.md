# MetaHuman and existing Persona example suite

**Snapshot:** 2026-12-20 working tree. Scope: the four local Fab MetaHuman
packages, the Halloween Creator DCC export, and every existing study/project
folder under `/Users/xmacbookm5/Projects/persona/`. This expands the MC Tina
reference to the other supplied examples, especially the normal adult
Halloween body, and records which local outputs are real Persona projects.
See [super-persona.md](super-persona.md) for the programme and
[halloween-reference.md](halloween-reference.md) and
[metahuman-native-preview.md](metahuman-native-preview.md) for the earlier
format/DCC studies.

Companion regression test:
[crates/super-persona/tests/metahuman_examples.rs](../../crates/super-persona/tests/metahuman_examples.rs).
It uses only public `super-persona` and `foreplay-persona` APIs and skips when
the local references are absent.

## Bottom line

- **Only MC Tina's `.mhpkg` contains class-indexed DNA, grooms, outfits and
  textures.** It yields two DNA 2.8 streams (face 8 LODs / 870 joints; body 4
  LODs / 342 joints), 3 grooms, 3 outfits and 97 classified textures.
- **Halloween, MHC_NR and skotukeda are single editable
  `MetaHumanCharacter` packages, not DCC dependency bundles.** They yield no
  class-level DNA stream, no groom/outfit plan, and therefore no DNA/LOD/geometry
  summary. This is an absence, not a failed decode. MHC_NR has two extra
  `Texture2D` UAssets (`Ref/Base4K`, `Ref/Normal4K`), both currently
  unclassified.
- **Halloween's usable geometry comes from the separate DCC export.** Its
  standalone `head.dna` and `body.dna` are **DNA 2.5**, not 2.8. Strict
  `DnaV28Document::parse` rejects both; `foreplay_persona::metahuman_dcc::import_dcc`
  accepts the pair through its Creator-DCC-specific path: 8/4 LODs, 870/342
  joints, six LOD0 meshes (63,327 positions / 120,818 triangles), and six
  editable face controls.
- **Round 3 extracted UE 5.9 look JSON for the other three packages**
  ([metahuman-look-extraction.md](metahuman-look-extraction.md)). Each now
  resolves exactly one live `Character` selection; the remaining collection
  items stay unresolved (Halloween 50, MHC_NR 28, skotukeda 47). MC Tina's
  retained look JSON resolves 4/4 live selections and still reports 9
  unresolved collection items.
- **The existing Persona tree contains 13 real CharacterDocuments**, not Super
  Persona projects: Andreas head rev0/rev1, Andreas body rev0/rev1, two MC Tina
  performance revisions, the skin scene, three rigged-cast characters, the MHR
  motion-study starter, and the two Athletic Cast Motion Studies characters.
  Nine `.fscn` scenes resolve to twelve document references. All thirteen
  documents open with verified GLB hashes in the new test.
- The other folders are authored GLBs, recipes, receipts or raw sources rather
  than project documents: 63 GLBs across the study folders, including
  Tripo-cast variants, Tripo/bald-female experiments, the MHR starter and a
  blink study. They are evidence, not revisioned authoring state.

## Package inspection comparison

All four packages were read with
`super-persona inspect <pkg> --json` (current CLI; see the `--bin` note below).
`ZIP` and `UAsset` bytes are the `archive_total_bytes` and
`uasset_total_bytes` fields. All four report
`manifest_total_matches_uasset_sum == true` and
`file_list_matches_archive_uassets == true`.

| Package | ZIP bytes / UAsset bytes | ZIP entries / UAssets | Classes | DNA streams | Grooms / outfits / textures | Look / identity |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `halloween.mhpkg` | 443,822,314 / 443,820,531 | 3 / 1 | 1 | 0 | 0 / 0 / 0 | [look JSON](../../port_mounts/persona-halloween-look.json): 1 live resolved, 3 log-derived missing, 51 collection items (1 resolved / 50 unresolved), 11 slots |
| `mhc_nr.mhpkg` | 466,988,693 / 466,986,392 | 5 / 3 | 2 | 0 | 0 / 0 / 2 | [look JSON](../../port_mounts/persona-mhc-nr-look.json): 1 live resolved, 5 log-derived missing, 29 collection items (1 resolved / 28 unresolved), 11 slots |
| `skotukeda6.mhpkg` | 466,124,166 / 466,122,383 | 3 / 1 | 1 | 0 | 0 / 0 / 0 | [look JSON](../../port_mounts/persona-skotukeda-look.json): 1 live resolved, 6 log-derived missing, 48 collection items (1 resolved / 47 unresolved), 11 slots |
| `mc_tina.mhpkg` | 1,535,073,547 / 1,534,848,356 | 282 / 280 | 22 | 2 | 3 / 3 / 97 | [look JSON](../../port_mounts/persona-mc-tina-look.json): 4 live resolved, 2 log-derived missing, 16 collection items (7 resolved / 9 unresolved), 11 slots |

The four packages are under `/Users/xmacbookm5/Projects/rustgames/fab/`.
Package identity and class detail (all from `inspection.class_counts`):

- **Halloween** — `MetaHumanCharacter ×1`; object
  `/Game/Characters/Halloween.Halloween`; 1 UAsset (443,820,531 bytes).
- **MHC_NR** — `MetaHumanCharacter ×1`, `Texture2D ×2`; object
  `/Game/MyMetahumans/NR/MHC_NR.MHC_NR`. The two textures are
  `Ref/Base4K.uasset` and `Ref/Normal4K.uasset`, both role `unknown` (the
  path-rule planner found no skin/groom/outfit role).
- **skotukeda** — `MetaHumanCharacter ×1`; object
  `/Game/Characters/skotukeda.skotukeda` (package file `skotukeda6.mhpkg`).
- **MC Tina** — `AnimBlueprint 1`, `ChaosClothAsset 3`, `ChaosOutfitAsset 3`,
  `ControlRigBlueprint 3`, `ControlRigShapeLibrary 1`, `DNA 2`, `Dataflow 4`,
  `GroomAsset 3`, `GroomBindingAsset 3`, `Material 13`, `MaterialFunction 66`,
  `MaterialInstanceConstant 15`, `MetaHumanCharacter 1`,
  `MetaHumanWardrobeItem 6`, `PhysicsAsset 6`, `SkeletalMesh 10`,
  `SkeletalMeshLODSettings 2`, `Skeleton 6`, `StaticMesh 33`,
  `SubsurfaceProfile 1`, `Texture2D 97`, `Texture2DArray 1`.
  Texture roles: skin 33, groom 22, outfit 32, placeholder 10, unknown 0.

The three small packages carry the same three plan warnings: the Fab-group
membership is a directory-root heuristic, **no face DNA asset (class DNA) was
resolved**, and **no body DNA asset (class DNA) was resolved**. All four
packages now have a look, so each also reports the same two identity warnings:
direct head/body/face object references are unavailable (three lookup errors
retained) and collection items are partially unresolved (Halloween 1/50,
MHC_NR 1/28, skotukeda 1/47, MC Tina 7/9 resolved/unresolved); unresolved
items are never promoted to selected identities. The new look details are in
[metahuman-look-extraction.md](metahuman-look-extraction.md).

There is no geometry summary for the three small packages because
`SuperPersonaProject.face_dna` and `.body_dna` are `None`. Their editable
`MetaHumanCharacter` UAsset contains DNA-like prefixes, but the class-based
planner did not find standalone indexed `DNA` class streams. The previous
[halloween-reference.md](halloween-reference.md) study notes the same
format distinction. `halloween.mhpkg` is therefore an authored-settings and
inventory source, not a geometry source in this suite; the round 3 look JSON
does not change that.

## MC Tina DNA summaries

Both streams are `foreplay.super-persona/1` summaries from
`SuperPersonaProject::from_package_path`; geometry values are FNV-1a
fingerprint/count summaries, not retained arrays.

| Stream | Version / layers | Stream bytes (offset) | LODs | Joints | Raw / GUI controls | PSD / ML / RBF controls | RBF solvers / poses | Meshes | Geometry positions / faces | LOD0 positions / faces |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | ---: |
| Face | 2.8 / 11 | 11,046,526 (2,136) | 8 | 870 | 263 / 174 | 545 / 0 / 18 | 1 / 38 | 50 | 68,744 / 65,820 | 33,845 / 32,231 |
| Body | 2.8 / 11 | 4,563,067 (2,238) | 4 | 342 | 176 / 0 | 0 / 0 / 215 | 72 / 215 | 4 | 42,390 / 42,376 | 30,455 / 30,408 |

Face LOD0 also carries 82 animated maps; LOD1 keeps 82, LOD2+ have 0. Both
streams have 0 blend-shape channels. Current evaluator capability flags are
`psd=true, rbf=true, joints=true, blend_shapes=true, animated_maps=true`
(`blend_shapes` denotes implemented evaluator support, not channels in these
two streams).

| LOD | Face joints | Face meshes | Face positions | Face faces | Body joints | Body meshes | Body positions | Body faces |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 840 | 9 | 33,845 | 32,231 | 342 | 1 | 30,455 | 30,408 |
| 1 | 617 | 9 | 18,649 | 17,551 | 198 | 1 | 7,622 | 7,606 |
| 2 | 413 | 8 | 9,283 | 8,959 | 108 | 1 | 3,328 | 3,364 |
| 3 | 301 | 7 | 3,789 | 3,653 | 40 | 1 | 985 | 998 |
| 4 | 84 | 5 | 1,796 | 1,896 | — | — | — | — |
| 5 | 70 | 4 | 788 | 888 | — | — | — | — |
| 6 | 41 | 4 | 383 | 424 | — | — | — | — |
| 7 | 26 | 4 | 211 | 218 | — | — | — | — |

These are DNA position/face counts, not Unreal render-vertex counts (which
include attribute splits; the earlier study measured 34,657 face and 32,334
body LOD0 render vertices for Halloween but those are a different measure).

## Halloween DCC DNA: 2.5, not 2.8

Inputs under `/Users/xmacbookm5/Projects/persona/metahuman/Halloween/DCC/`:

| File | Bytes | Indexed version | Layers | Layer tags |
| --- | ---: | --- | ---: | --- |
| `head.dna` | 59,592,445 | 2.5 | 9 | `desc defn bhvr geom mlbh rbfb rbfe jbmd twsw` |
| `body.dna` | 4,630,834 | 2.5 | 9 | `desc defn bhvr geom mlbh rbfb rbfe jbmd twsw` |

`DnaV28Document::parse` is deliberately strict 2.8. On **both** files it
returns `DnaV28Error::UnsupportedFileVersion(2, 5)`, whose display text is:

```text
cannot decode .../head.dna: unsupported DNA file version 2.5; expected 2.8
cannot decode .../body.dna: unsupported DNA file version 2.5; expected 2.8
```

The supported route is `foreplay_persona::metahuman_dcc::import_dcc` (which
uses the module-private Creator 2.5 gate). On this pair it returns an assembled
GLB preview and:

| Item | Value |
| --- | --- |
| Head / body DNA version | 2.5 / 2.5 |
| Head / body LODs | 8 / 4 |
| Head / body joints | 870 / 342 |
| Source face blend-shape channels | 782 |
| Editable face controls (baked targets) | 6: `Blink both`, `Jaw open`, `Gaze left`, `Gaze right`, `Gaze up`, `Gaze down` |
| Shared bind joints | 27 |
| Body pose clips | `Persona forearm check`, `Persona neck check` |
| Assembly warning | none |
| Omitted shader meshes | `saliva_lod0_mesh`, `eyeshell_lod0_mesh`, `eyelashes_lod0_mesh`, `eyeEdge_lod0_mesh` |

LOD0 preview mesh detail (`DccReport.meshes`):

| Mesh | Vertices | Triangles |
| --- | ---: | ---: |
| `head_lod0_mesh` | 24,408 | 48,004 |
| `teeth_lod0_mesh` | 4,595 | 8,350 |
| `eyeLeft_lod0_mesh` | 802 | 1,536 |
| `eyeRight_lod0_mesh` | 802 | 1,536 |
| `cartilage_lod0_mesh` | 386 | 576 |
| `body_lod0_mesh` | 32,334 | 60,816 |
| **Total** | **63,327** | **120,818** |

The generated preview GLB was 10,415,240 bytes in this run. The current
`DccReport` exposes six editable face controls and the 782 source blend-shape
channels; it does **not** expose a raw/GUI control count for the 2.5 stream.
Do not infer those counts from the 2.8-package summary.

Notes for acceptance:

- Use the DCC path for Halloween geometry and keep `DnaV28Document::parse`
  strict. Adding 2.5 to the general parser would change the 2.8 contract.
- The preview is LOD0, clay, and deliberately omits the four shader meshes
  listed above. It is not a full appearance result; materials/grooms/outfits
  remain separate gaps.
- An absent optional reference is reported as a warning/`None`, never
  fabricated: the small packages have no face/body summaries, and the MC Tina
  identity stays 7/16 items resolved even with its look.

## All existing Persona projects and studies

A recursive scan of `/Users/xmacbookm5/Projects/persona/` (excluding `.app`
bundles) found **13 `.persona.json` CharacterDocuments** in seven study areas,
**9 `.fscn` scenes** containing **12 document references**, and **63 GLBs**
across the study folders. The existing files use
`schema: "foreplay.persona.character/1"` — the revisioned, GLB-backed
`CharacterDocument` — not the package-level `foreplay.super-persona/1`
`SuperPersonaProject`. No existing study is a Super Persona project.

The new test opens all 13 documents with `CharacterDocument::open` (which
verifies each source GLB hash/size) and resolves all 12 scene references with
the exact recorded revision. All pass at this snapshot.

### Project-backed studies (CharacterDocument + scene)

| Study | Documents / scenes | Authored state | Evidence and boundary |
| --- | --- | --- | --- |
| **Andreas Native Head Study** | `Character.persona.json` rev1 plus hidden `.Character...revision-0.persona.json`; `Andreas native editable head.fscn` points at rev1 | `face/jaw_width_wider` = 0.578125; `face/nose_width_narrower` = 0.640625 | Source is `Andreas editable head.glb` (7,394,124 bytes, hash `e2c74cec…`); three meshes, one 342-joint skin, four morph targets, no clips/gaze/blink, no texture maps by the capability probe. `Editable head receipt.json` records 56,742 UV-split source vertices, endpoint error 0 and held-out max error ≈0.000239 mm against a 0.01 mm allowance (held-out blends use the stored control values). Render receipt: neutral vs derivative-rest changed 0 pixels; native edit vs neutral changed 14,804 pixels; native edit vs upstream morph path changed 192 pixels. Head-only study: no facial controls/take, no materials. |
| **Andreas Native Body Study** | `Character.persona.json` rev1 plus hidden rev0; `Andreas native editable body.fscn` references rev1 with `persona_clip = "Humanoit flex and counterpose"` | `body/fit/forearms_slimmer` = 0.75; `body/fit/thighs_fuller` = 0.6666667; `body/fit/waist_wider` = 0.5833333 | Source is `Andreas editable body.glb` (8,759,356 bytes, hash `3aa50478…`, origin humanoit): 3 meshes, one 342-joint skin, six fit morphs, one clip, and no gaze/blink/maps by the capability probe. `Body basis receipt.json` records 56,742 source vertices, 342 joints, 4,560,672 unchanged BIN-prefix bytes, 62 clip tracks, six fit controls, three poses × eight shape samples, and 0.01 mm rest / 0.5 mm pose-delta tolerances. `Upstream control limits audit.json` records waist/chest/hip joint and probe displacements. This is the full-body Andreas native-topology study; the earlier Andreas Head Study remains a separate head-only project. |
| **MC Tina - Persona Performance Scene** | `characters/MC Tina.persona.json` rev1 plus hidden rev0; two scenes: `Scene.fscn` and `Original GNM samples.fscn`; two takes | One committed control `face/gaze_right = 0.0`; same source GLB hash as the authored skin output (`1b50a430…`, 11,230,744 bytes) | Two `persona.houdini.control-take/1` records at 24 fps: the original has 3 samples; the retimed study has 72 samples (jaw/blink values). Both scenes pin `persona_clip = "Persona forearm check"` and a take with its SHA-256. `README.md` reports Player Metal neutral/jaw/blink previews; iris and mouth shading remain separate. This proves scene/revision/take wiring, not complete shading/animation. |
| **MC Tina - Persona Skin Scene** | `characters/character-1-1.persona.json` rev0; one `Scene.fscn` node revision 0 | Controls: none | Reuses the same 11,230,744-byte authored-skin GLB (`1b50a430…`) and exposes it through a CharacterDocument + scene. No skin material is applied by this document itself; the material evidence is in the adjacent Skin Preview receipt. |
| **Persona Rigged Cast Scene** | Three rev0 documents (`character-1-1`, `character-2-1`, `character-3-1`) referenced by one three-node `Scene.fscn` | Controls: none for all three | Labels: Lean Athletic Woman, Bodybuilder Woman, Pregnant Woman. GLB metadata: 3 meshes each; one skin each; joints 23 / 23 / 88; one clip on the first two only; 8 primitive morph targets each. This proves a saved three-character cast scene; the first two body-rig outputs have fewer joints than the 88-joint pregnant study, so do not treat them as equivalent rigs. |
| **Persona-Native-Starter / MHR Motion Study** | `characters/MHR Starter.persona.json` rev0; `Scene.fscn` (Planted squat) and `Reach.fscn` (Right reach) | Controls: none; `persona_clip` set per scene | Source is the 9,669,832-byte `MHR Starter - Planted Squat and Reach.glb` (`b2bc63db…`): 2 meshes, 1 skin, 126 joints, 3 animations, 468 primitive morph slots. `Motion verification.json` reports 121 sampled poses per clip, zero shorts-penetration samples, and measured sole/wrist/shorts motion. The top-level MHR starter receipt records 18,439 source vertices → 19,455 UV-split export vertices, 36,874 triangles, 126 joints, 20 body / 20 head / 5 hand / 72 expression controls, neutral max error 1.09e-6 m, pose max error 4.77e-6 m, and `pose_correctives: false`. |
| **Persona-Tripo-Cast / Athletic Cast Motion Studies** | Two rev0 documents (`Lean Athletic Woman.persona.json`, `Bodybuilder Woman.persona.json`); `Scene.fscn` with two nodes and clips; `Persona.foreplay`, README, `Verification.json`, four previews | Controls: none; `persona_clip` set per node | New project-backed motion study inside the cast folder. Sources are 34,013,696-byte Lean and 28,648,708-byte Bodybuilder GLBs (hashes `a45c675f…` / `92622223…`, origin `tripo`). Each has 3 meshes, one 23-joint skin, two animations (forearm check plus `Athletic planted squat` / `Athletic right reach`), eight primitive morph targets and eight images. `Verification.json`: 121 sampled poses each, returned body and eye drift 0, gait/gaze measurements; garment geometry is baked into the original skinned body primitive, so independent garment clearance is explicitly not proven. |

### Authored outputs without a CharacterDocument

These are GLB/recipe/receipt outputs, not Persona project files. Their
metadata still proves that the step was run; it does not give them a tracked
revision or scene binding.

| Output / study | Manifest or receipt | GLB/metadata snapshot | What it proves — and what it lacks |
| --- | --- | --- | --- |
| **MC Tina - Persona Authored Import** | None | `MC Tina - Authored Body and Face.glb`, 10,414,364 bytes: 2 meshes, 2 skins (870 head joints max), 2 animations, 30 primitive morph targets | The assembled authored body+face GLB with separate head/body skins; also four reference PNGs. No CharacterDocument, no scene, no receipt and no stored controls. |
| **MC Tina - Persona Groom Attachment** | Two `MC Tina - MessyWavy … Receipt.json` (clay and skin), two 2,448,228-byte `.pgbind` files | `groups.render.root_count` = 67,290; `groups.guides.root_count` = 715; 2,226 mapped target vertices; max UV error 0; max position error ≈9.55e-5 mm | Two authored target bindings on the authored-import GLB and authored-skin GLB; the receipts record different native binding hashes while sharing the same source roots. No `.persona.json` or scene and no groom playback GLB here. The 67,290/715 counts are source strand groups, not a full strand rendering claim. |
| **MC Tina - Persona Skin Preview** | `Material Binding Receipt.json` | `MC Tina - Authored Skin GLB.glb`, 11,230,744 bytes; 2 meshes, 2 skins, 870 joints, 2 animations, 30 primitive morph targets | Mixed DCC DNA 2.5 head / 2.8 body; two base-color bindings only (`Head.png`, `Body.png`); output GLB hash `1b50a430…`; `position_buffers_unchanged` = 6. Scope statement explicitly excludes other channels, iris, cornea, eyelashes, grooms and garments. No CharacterDocument — the Skin Scene supplies that. |
| **Persona-Native-Starter (top level)** | `receipt.json`; `LICENSE-MHR.txt` | `MHR Full Body Starter.glb` 9.16 MB (1 mesh, 126-joint skin, 1 animation, 117 morph targets); `MHR Full Body Starter - Studio Shorts.glb` 9.65 MB (2 meshes, same 126-joint skin, 1 animation, 468 primitive morph slots) | Original MHR LOD1 starter plus separate shorts variant. Receipt proves source/pose/expression counts above; it does not provide a CharacterDocument for either base GLB (only the MHR Motion Study has one). |
| **Persona-Recipe-Study** | `Recipe receipt.json`, `Upstream geometry receipt.json` | `.humanoit` archive 10,965,386 bytes; no GLB; character_revision 1; recipe: body shoulder -6 / waist 12, face jawWidth 18 / noseWidth -12, hair density 8,100 length 118 preset `waves`, neck_fit 6 / -3 | Upstream geometry changed 42,307 body vertices (max 14.255 mm), 273 joints and 6,676 head vertices; 326,460 root triangles; 480 fixed roots and 480 changed tips; 8,100 fitted waves. This is recipe/upstream evidence, not a saved Foreplay character or scene. |
| **Persona-Blink-Study** | `Source preservation.json`, `Control capability.json`, `Aperture occlusion.json` | `Pregnant Woman - Eyelid Blink Study.glb`, 8,526,552 bytes: 3 meshes, one 88-joint skin, 6 morphs (`blink left/right` + four gaze directions), no animation | Source preservation changes 538 right / 472 left lid vertices, leaves globe vertices at 0 and source skins restored; neutral and opposing-half render pixels identical. Aperture samples show closed eyes hide the core iris (0 visible samples), while gaze and blink remain. No CharacterDocument or scene; primitive study only. |
| **Persona-Tripo-Cast — cast exports outside Athletic Cast Motion Studies** | No JSON manifest/receipt; 16 GLBs and 7 PNGs | 16 GLBs, 437.2 MB; 9 skinned / 7 unskinned; two animations total; 3 meshes typical; 8 morph targets on most; `Body Preset Study/Persona Body Preset Study.glb` has one mesh, no skin, 11 primitive targets | Authored cast variations (Lean Athletic, Bodybuilder, Pregnant, Freckled, Muscular, Fat Man, Old Fat Lady, Runway, punk face) and body-preset study. No provenance receipt, control state, CharacterDocument or scene; unskinned intermediates and different joint counts mean not all variants are ready for the same scene. The two new motion-study characters are the project-backed exception above. |
| **tribo** | `bald-female-persona/rig-receipt.json`, `refined/rig-receipt.json`, `restored-torso/torso-material-receipt.json`; authoring READMEs/scripts | 18 GLBs, ~1.89 GB (raw Tripo downloads plus derived studies); no `.persona.json`/scene | `bald-female` receipt: 2,531,687 body vertices, 4,983,820 original faces, 65 body + 2 eye joints, rest positions unchanged, blink vertices [3,693, 3,556]; refined 1,719 orbital faces removed and blink [2,224, 2,179]. `restored-torso` keeps 5,699,159 core color texels. Experiments are reproducible via Python scripts, but are not Persona projects. |
| **mhr-muscular-study** | `fit-receipt.json`, `README.md`, `LICENSE-MHR.txt` | `persona-muscular-male.glb` 9.2 MB: 1 mesh, 126-joint skin, 117 source + 6 fit morphs; editable `.blend` | 18,439 vertices / 36,874 triangles / 126 joints matches the raw MHR LOD1; six regional fit layers sampled from the user-supplied muscular source. Clay `.blend` exists; no CharacterDocument or scene and no baked animation. |
| **humanoit** | No manifest/receipt; raw `.glb`, `.dna`, `.humanoit` and images | 10 GLBs / 164.1 MB, including Petite-01 (9 meshes, 3 skins, 342 joints), face study, body-study exports | Source pool only: no CharacterDocument, scene, or revision receipt. Do not count these as authored Persona outputs. |
| **preview** (and root `.app` bundles) | — | Packaged `.app` / `.dmg` artifacts | Preview builds, not character documents or studies. No `.persona.json` found inside them by the recursive scan. |

The scan also confirms the classification warning: **many GLBs are not a
project**. If an output is not referenced by a `CharacterDocument`, it has no
revision state, controls, receipt linkage or scene ownership in this suite.
Conversely, a `.persona.json` is real authoring state: source hash/size are
verified on open, revisions resolve, and the scene pins the exact revision.

## Reference diversity audit — do not generalize from MC Tina

**Answer: No.** The current references prove a working pipeline on a narrow
slice, not that Persona can make every MetaHuman body type or hairstyle. The
tool can edit controls and shape directions present in a source asset; it
cannot yet synthesize an arbitrary realistic identity, a new body topology or
a new hairstyle from parameters. The coverage below is what the fixtures
actually contain, not a MetaHuman-wide claim.

| Reference family | Identity / body type | Shape/topology evidence | Hair / groom and outfit coverage | What it can validate |
| --- | --- | --- | --- | --- |
| **MC Tina `.mhpkg`** | Adult **Female / Medium / NormalWeight** (the character's own skeleton dependency; `fixed_body_type=false`, not a tested range) | Face: 8 LODs, 870 joints, 263 raw / 174 GUI controls, 545 PSD / 18 RBF, 82 animated maps, 50 meshes. Body: 4 LODs, 342 joints, 176 raw controls, 215 RBF. Geometry: 68,744 + 42,390 positions. Authored export: DNA 2.5 head + 2.8 body, 782 source face blend-shape channels, six baked controls. | **3 groom bundles:** Long High Ponytail, Updo Dutch Braid, MessyWavy Ponytail — all long/tied styles. **3 outfit bundles:** `OA_ARCJ_SHORTS`, `Top_-_101` (`vivi_tt101`), and a male casual-outfit dependency. Look selections name `vivi_tt101` and `OA_ARCJ_SHORTS`; Hair is unselected and there are 6 unresolved Hair items (9 unresolved items total), so 3 bundles = inventory, not 3 proven selected styles. 97 textures total (33 skin / 22 groom / 32 outfit / 10 placeholder). | One female average build: end-to-end rig/eval/skin/material and a small set of long tied hairstyles plus two selected outfit items. Not body-type breadth. |
| **Halloween DCC** | Normal adult full body per the fixture/user description; **no explicit gender/body-type field** in the DCC report | DNA 2.5 head/body, 8/4 LODs, 870/342 joints, 782 source face blend-shape channels, six baked face controls, 63,327 LOD0 positions / 120,818 triangles across six meshes. | **No groom or outfit content.** The DCC folder is only `head.dna` + `body.dna` (+ no material manifest); four shader meshes are omitted. `halloween.mhpkg` is one `MetaHumanCharacter` UAsset with 0 class DNA/groom/outfit. Its round 3 look JSON adds authored settings and a 51-item palette, but only the `Character` slot resolves (1 of 51 items; 50 unresolved) and it adds no groom/outfit asset. Its companion `Halloween.glb` is a static 10-mesh, 0-skin, 0-morph GLB. | A second adult full-body rig and the 2.5 DCC path; authored look settings for the character. It cannot validate hair or wardrobe range, and no hair/outfit selection resolves. |
| **MHC_NR / skotukeda `.mhpkg`** | Not described by the package data; no demographic field (names only) | `MHC_NR`: 1 character UAsset + 2 `Texture2D` (`Ref/Base4K`, `Ref/Normal4K`, both role unknown). `skotukeda`: 1 character UAsset. **Both: 0 class DNA, 0 grooms, 0 outfits, no geometry/LOD/joint summary.** | No groom or outfit assets. Round 3 look JSONs exist, but each resolves only the `Character` slot (1 live each; unchanged 28 / 47 unresolved collection items); all hair/eyebrow/beard style entries are unresolved null references. | Authored skin/eye/makeup settings and palette inventory only; still unusable for body-shape, face-shape or hairstyle comparison. |
| **Persona MHR starter** | Generic MHR v1.2.2 LOD1; no gender/age metadata; one neutral body | 18,439 source verts → 19,455 UV-split, 36,874 tris, 126 joints, 117 directions = 20 body / 20 head / 5 hand / 72 expression; neutral error 1.09e-6 m, pose error 4.77e-6 m; pose correctives false. | One studio-shorts garment only; no grooms, no outfit variants, zero embedded image textures in GLB metadata. | The parametric MHR basis and one neutral starter; not that its 20 body directions span broad human variation. |
| **Andreas head / body + Recipe** | Named Andreas (humanoit-derived); no explicit gender field | Head: 3 meshes, 342 joints, 4 morphs. Body: 56,742 verts, 342 joints, six fit morphs (waist/forearm/thigh), one clip. Receipts show 56,742 source verts, 3 poses × 8 shape samples, and 0.01/0.5 mm tolerances. Recipe has `body shoulder -6 / waist 12`, face jaw 18 / nose −12. | No groom mesh in the GLBs. Recipe names one `waves` hair preset (density 8,100, length 118, colour `#713b20`); no outfit variants. | One named identity, one full-body native-topology family and six local fit controls; not representative of age/gender/ethnicity or hairstyle range. |
| **Persona cast studies** (`Persona Rigged Cast Scene`, `Persona-Tripo-Cast`, Athletic Cast Motion Studies) | Fixture labels include Lean Athletic, Bodybuilder, Pregnant, Freckled, Muscular, Fat Man, Old Fat Lady, Runway/punk variants. These are **names, not measured demographic labels**. | Cast has 16 non-project GLBs: 9 skinned / 7 unskinned. Rigged Cast: 3 docs, 23/23/88 joints. Athletic Cast: 2 docs, 23 joints each, 8 morphs, two motions. Topology, joint counts and skinning therefore differ between variants. | No groom assets in manifests. Athletic Cast says clothing is **baked into the body primitive**, so separate garment clearance is not proven. No consistent outfit across body types. | Several visually distinct labelled bodies exist, but the missing/common rig and garment setup prevents a controlled body-type range result. |
| **Persona-Blink-Study** | Pregnant Woman source (label) | 1 GLB, 3 meshes, one 88-joint skin, 6 morphs (blink left/right + four gaze); 538/472 lid verts change, globe verts 0. | No groom or outfit data; only eyelid/aperture measurements. | One eyelid-rig/aperture study, not body or hair diversity. |
| **`tribo` / `humanoit` raw pool** | Mostly UUID-named raw Tripo downloads plus Petite 01 and Andreas; one derived bald-female family | 18 tribo GLBs (~1.89 GB), 10 humanoit GLBs (164 MB); bald-female 2,531,687 body verts, 65 body + 2 eye joints. Most raw body files have no skin. | Bald and one Petite-01 hair variant; no systematic style set; no CharacterDocuments or curated outfit matrix. | Source material for experiments, not a validated diversity corpus. |
| **`mhr-muscular-study`** | Muscular male by study name, MHR LOD1 base | 18,439 verts / 36,874 tris / 126 joints; 117 source + 6 regional fit morphs (chest/abs, back/lats, upper arms, forearms, lower thighs, calves). | No groom; one clay body/no outfit variants. | One additional male/muscular shape family; still one labelled target. |

**Coarse shape-bound check (GLB `POSITION` accessor AABBs, metres).** These are
mesh extents, not anthropometric measurements, and arm pose affects width:

| Asset | Overall W × H × D | Head-mesh width | Height note |
| --- | --- | ---: | --- |
| Halloween DCC preview | 1.008 × 1.686 × 0.369 | 0.316 | Full body; head Y 1.309–1.684 |
| MC Tina authored-skin GLB | 0.882 × 1.690 × 0.343 | 0.275 | Full body; head Y 1.344–1.687 |
| MHR Full Body Starter | 1.306 × 1.727 × 0.395 | — | Single mesh; includes arms |
| Andreas editable body | 1.117 × 1.781 × 0.413 | — | 56,742-vertex main mesh plus two smaller eye-position meshes |

The four measurable full-body heights span only **~9.5 cm** (1.686–1.781 m),
and no fixture has a verified broad weight/age/gender body-size ladder.
Halloween's head mesh is ~15% wider than MC Tina's in this crude comparison;
that is a useful difference, not a range study. MHC_NR and skotukeda give no
geometry summary to compare.

### What the current tool can and cannot make

**Can now:** inspect a MetaHuman package; decode DNA 2.8 (and DCC DNA 2.5 via
`metahuman_dcc`); evaluate/skin the supplied rigs; open 13 real
CharacterDocuments with revisioned overrides; edit the named controls/morph
targets that a source carries; save GLB weights; preview/render those assets.

**Cannot yet:** generate arbitrary MetaHuman-level identities or body shapes
from parameters; synthesize new topology or a full identity/brow/age basis;
create a new hairstyle, groom graph, scalp binding or layered outfit from
scratch; or charge a dataset as diverse using these filenames. The existing
`Andreas` six-fit controls, MHR 20 body directions and cast morphs are
**supplied-source controls**, not a validated population model.

### What is missing for a broad body-type + hair-style claim

- No paired comparison across **age, height, adiposity, musculature and
  gender/facial structure** on the same evaluator, camera, clothing and groom.
- Few full-body reference identities: MC Tina (female medium normal), Halloween
  (normal adult), MHR starter, Andreas and the labelled cast.
- Groom coverage is strongest only for MC Tina's long/tied styles. There is
  no verified short/cropped, curly/coily, afro, loose straight or beard/brow
  matrix; almost all other assets have no groom at all.
- Most cast GLBs lack a CharacterDocument/receipt, have different rigs or are
  unskinned, and some clothes are baked into the body; cross-body garment fit
  is not tested.
- MHC_NR and skotukeda cannot support any body or hair claim until a full DCC
  export with dependencies is acquired. Their round 3 look JSONs give authored
  skin/eye/makeup settings and palette inventory only (one resolved
   `Character` slot each).

**Local reference added 2026-12-20 — City Sample Crowds.** The older
Epic/Fab **City Sample Crowds** pack (not the newer MetaHuman Crowd Sample) is
now available as a local-only reference at
`/Users/xmacbookm5/Projects/persona/city-crowd-reference/CitySampleCrowd`
(6.1 GB, 1,434 loose UAssets; reference-only, not redistributable, no AI
training). A read-only package-header inventory found 12 face identities,
2 sexes × 3 body-weight tiers with 20 male / 17 female garment variants per
tier, 12 hair styles plus 7 facial-hair styles, 21 `GroomAsset` / 120
`GroomBindingAsset` packages and 521 textures; it has **no
`MetaHumanCharacter`**, no body DNA and no CharacterDocument. Only the 12 face
`SkeletalMesh` packages embed legacy-signature DNA (two streams each), not
the editable 2.5/2.8 DNA the suite's other references use. Count this as
broad baked body/hair/outfit reference coverage and negative-test material,
not as new editable character documents; see
[`city-crowd-reference.md`](city-crowd-reference.md). It closes some of the
hair-class gap (short, coily/afro, tied/updo and beard/mustache styles) but
not the editable-DNA, measured-body, or same-identity crossed-look gaps above.

### Small next acquisition set

1. **Two full `.mhpkg` packages with all dependencies** (not another bare
   `MetaHumanCharacter`-only package, and not DCC-only): one adult male of a
   clearly different build, and one adult female/older body with a different
   build than MC Tina. Require >0 DNA streams, grooms, outfits and textures,
   plus a look JSON. This is the minimum for joint body × hair × outfit tests.
2. **Three to five DCC DNA pairs** spanning short/tall, low/high BMI and two
   face structures/ages (no grooms needed). The current `import_dcc` path makes
   these cheap shape/rig sweeps; they cannot validate hair or wardrobes.
3. **One hair-style set on the same identity**: at least four distinct classes
   — short/cropped, curly/coily, loose long, braided/updo — packaged with their
   bindings/textures. MC Tina's three tied-long bundles do not cover the range;
   acquire groom content rather than another neutral face.
4. **One crossed garment/body pair**: the same outfit and groom on two bodies
   (and ideally a layered outfit with a separate cloth mesh), to separate body
   shape from grooming and check fit/penetration. No current fixture does this.
5. Record source-provided labels (not inferred demographics) for age/gender/
   body type/style and verify the selected look resolves each slot. A package
   that reports only a class count is not enough to claim that style is used.

## Reproduce and acceptance tests

From the repository root:

```sh
# Literal command currently exits 101 before package parsing because the crate
# has three binaries and no default-run. This is a CLI-manifest issue, not a
# package failure. Use --bin super-persona for the same command:
cargo run --locked -q -p super-persona --bin super-persona -- \
  inspect /Users/xmacbookm5/Projects/rustgames/fab/halloween.mhpkg --json

# All four packages now have a look JSON
# (three new ones: metahuman-look-extraction.md):
cargo run --locked -q -p super-persona --bin super-persona -- \
  inspect /Users/xmacbookm5/Projects/rustgames/fab/mc_tina.mhpkg \
  --look port_mounts/persona-mc-tina-look.json --json
cargo run --locked -q -p super-persona --bin super-persona -- \
  inspect /Users/xmacbookm5/Projects/rustgames/fab/halloween.mhpkg \
  --look port_mounts/persona-halloween-look.json --json
cargo run --locked -q -p super-persona --bin super-persona -- \
  inspect /Users/xmacbookm5/Projects/rustgames/fab/mhc_nr.mhpkg \
  --look port_mounts/persona-mhc-nr-look.json --json
cargo run --locked -q -p super-persona --bin super-persona -- \
  inspect /Users/xmacbookm5/Projects/rustgames/fab/skotukeda6.mhpkg \
  --look port_mounts/persona-skotukeda-look.json --json

# Targeted example suite (4 passed at this snapshot; --nocapture prints the suite):
cargo test --locked -q -p super-persona --test metahuman_examples -- --nocapture

# Full Super Persona suite (currently blocked by one stale test; see below):
cargo test --locked -q -p super-persona

# Halloween DCC import; stdout is the DccReport JSON:
cargo run --locked -q -p foreplay-persona --example import_metahuman_dcc -- \
  /Users/xmacbookm5/Projects/persona/metahuman/Halloween/DCC \
  /tmp/halloween-dcc-preview.glb
```

Without `--bin super-persona`, the attempted command currently reports:

```text
error: `cargo run` could not determine which binary to run. Use the `--bin` option to specify a binary, or the `default-run` manifest key.
available binaries: persona-humanoit, persona-wizard, super-persona
```

The test defaults to the local reference paths shown above. Override the
package directory with `FOREPLAY_METAHUMAN_FAB_DIR`, the Halloween DNA pair
directory with `FOREPLAY_METAHUMAN_HALLOWEEN_DCC`, and the study tree with
`FOREPLAY_PERSONA_STUDIES_DIR`. If a directory or package is absent, it prints
a skip diagnostic and returns successfully; a present package that fails to
parse panics with its path and error. The suite asserts the exact counts above,
so replacing a local package requires a deliberate test/table update rather
than silently stale evidence.

At final validation the targeted `metahuman_examples` run passed **4/4**, and
`cargo test --locked -q -p super-persona` passed **27 tests with 1 ignored**
(0 failed). The earlier stale assertion in `mc_tina_project.rs` (which expected
`blend_shapes=false`) has been updated to the new evaluator semantics:
`blend_shapes=true` denotes implemented blend-shape channel copy, while both
MC Tina streams still have zero channels and return empty output vectors.
`cargo test --locked -q -p super-persona --test mc_tina_project` passes 2/2,
and the foreplay-persona `mhpkg_mc_tina_reference` integration gate passes
1/1.

The checked suite covers:

- all four package inventories, warnings, plan totals, and missing DNA
  summaries;
- MC Tina's face/body DNA summary, control layouts, geometry counts and the
  full 8/4-LOD table;
- Halloween DCC 2.5 header/layer checks, exact strict-decoder rejection of
  both files, DCC import topology, controls, bind count and omitted meshes;
- all 13 CharacterDocuments (source hashes, revisions, Andreas head/body
  controls and the performance/scene/rigged-cast/MHR/Athletic Cast links), all
  9 scenes and 12 resolved references, the 63-GLB / 18-GLB Tripo-Cast / 18-GLB tribo
  counts, and the receipt values for native starter, motion, Andreas, recipe,
  blink, groom attachment, authored skin, takes, athletic cast, MHR muscular
  fit and bald-female rigs.

Related audit: [super-persona-gap-audit.md](super-persona-gap-audit.md). This
document adds evidence only; it does not claim a new Super Persona capability.
