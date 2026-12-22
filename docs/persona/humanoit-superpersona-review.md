# Humanoit → Super Persona: full-body anatomy review

Reviewed 2026-12-20, then extended after the user-requested pass over the
older Persona study folders (§1.3–§1.4). This is an evidence review and a
proposed first slice for Super Persona; it does not add runtime code or claim
feature parity.

The question is practical: what can the local Humanoit/Tripo cast contribute
to a clothed or bathing-suit-capable, anatomically complete full-body base,
what is only a reference, and what must be authored or licensed separately?

## Evidence and method

- Read the local asset folders:
  - `/Users/xmacbookm5/Projects/persona/humanoit` — 10 GLBs, 10 JPGs, 6
    reference PNGs, two `.humanoit` archives, and three standalone DNA files
    (two Tripo body studies plus the bald-female body study).
  - `/Users/xmacbookm5/Projects/persona/Persona-Tripo-Cast` — 16 GLBs, a
    `Body Preset Study` folder, and seven viewport/comparison PNGs.
  - The same-day extended pass read the older Persona studies named by the
    user: `humanoit/Petite-Face-Study`, `humanoit/Tripo-Body-Studies`,
    `tribo/Andreas-Humanoit`, `tribo/bald-female-persona`,
    `tribo/Fuller-Figure-Rig-Comparison`, `tribo/persona-study.8kVUgb`,
    `Persona-Recipe-Study`, `Persona-Native-Starter`, `Persona-Blink-Study`,
    `Persona Rigged Cast Scene`, `Andreas Native Head Study`, and the five
    `metahuman/MC Tina - Persona ...` folders (Authored Import, Groom
    Attachment, Performance Scene, Skin Preview, Skin Scene). Eighteen more
    GLBs (including duplicate/refined variants) were parsed for that pass.
- Inspected each GLB's JSON chunk and relevant accessors: sum of
  `POSITION.count` (render vertices, including attribute splits),
  `indices.count / 3` (GPU triangles; this is still the triangle-list count for
  files that carry `FB_ngon_encoding`), `skins[].joints.length`,
  `primitive.targets.length`, material/image counts, animation names, and
  `extensionsUsed`. Counts are primitive-entry totals, not welded unique
  vertices.
- Read the `.humanoit` ZIP `project.json` and embedded attachment sizes; ran the
  existing `inspect_dna` example on extracted attachment bytes (read-only; the
  extracted copies were under `/tmp`).
- Read the Humanoit source at the revision the repo already cites,
  `29ef3b4d429ff6211194d36fe369158e784d0e1c` (fetched read-only as a sparse
  checkout because no full Humanoit checkout was present locally). Paths below
  are relative to that revision:
  [Humanoit source tree](https://github.com/azakhary/humanoit/tree/29ef3b4d429ff6211194d36fe369158e784d0e1c).
  `main` was at `2ac95a331b637d087ebb3eff5f1566af7ac002f3` at review time; the
  findings here are pinned to `29ef3b4d`.
- Read the local [overhaul](overhaul.md),
  [Humanoit intake](humanoit-project-intake.md),
  [integration megawave](integration-megawave.md),
  [body rig/GNM notes](cast-body-rig-and-gnm.md),
  [appearance adoption notes](super-persona-adoption.md), the receipts,
  READMEs and scene files in the study folders, and the existing importer
  code. No files in `crates/super-persona` were edited for this review.

Local reference baselines used for measurement:

- `port_mounts/persona-mc-tina-inspection.json` plus the MC Tina DNA project
  summary produced by `super-persona` (the v2.8 DNA baseline).
- `/Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Authored
  Import/MC Tina - Authored Body and Face.glb` (a current MetaHuman preview
  with an actual body mesh and rig, for GLB-to-GLB counts).
- The native `MHR Full Body Starter.glb` is included where it changes the
  recommended implementation order.

## Short version

1. **Humanoit's source has valuable, specific body-shape controls** that
   Super Persona does not yet expose: 40 proportion fields, 9 breast controls
   per side, 15 glute/hip controls per side, a generic 29-control MHR body
   layer, local cross-section contours, optional soft-body physics, and rich
   facial anatomy and clothing/skin/hair authoring modules.
2. **The three untouched baseline `.humanoit` archives do not contain those
   authored settings.** They are v3/`engine:"epic"` DNA-backed recipes with
   empty `detail`, empty `targets`, zero head edits/strokes, empty expression
   maps, no layers, no wardrobe sidecars, and only body + face DNA attachments.
   A fourth archive in `Persona-Recipe-Study` is the exception: it carries an
   edited body/face/neck/hair recipe and an upstream evaluation receipt. The
   separate baked GLBs contain the result, not the editable parameter set.
3. **Existing Persona studies already exercise a native full-body project.**
   The MHR Full Body Starter has 19,455 vertices / 36,874 triangles / 126 joints
   / 117 named shape directions; the Studio Shorts and MHR Motion Study prove
   shared body-garment skinning and two 2.5 s motion clips with zero shorts
   penetration. `Persona-Recipe-Study` proves an edited Humanoit recipe can be
   serialized, reopened upstream, and re-evaluated. The Blink Study adds
   independent eyelid targets; the Andreas Native Head Study adds jaw/nose
   width controls with measured error; the MetaHuman skin/groom/performance
   studies bind textures, groom roots, and an authored jaw/blink take. These
   are actual measured results, not roadmap claims.
4. **The near-nude bodies are useful surface references, not a complete
   anatomical detail library.** The pinned source contains no nipple, areola,
   genital, perineal, or scrotal authoring module/control naming; its `anatomy`
   modules are facial and foot anatomy. The study renders show smooth breast,
   hip and glute volume, but no separate anatomical-detail mesh nodes or
   material slots. Treat “no detailed anatomy” as the working conclusion for
   the sampled assets, not as proof that no subtle geometry exists at every
   vertex.
5. **The first implementable payoff is a typed body-shape layer plus a
   rest-space breast/glute/proportion evaluator on the owned MHR base**, not a
   wholesale import of Humanoit's web stack. The formulas and ranges are
   available in the pinned source; the topology anchors and garment clearance
   still have to be adapted and tested on our base. The successful native
   head-morph and blink studies give a second evidence-backed option: sample a
   bounded set of control endpoints through the upstream evaluator and bake
   them as sparse morph directions with held-out error tests.
6. **Nipple/areola and external-genital detail cannot be ported from the
   evidence in these Humanoit sources or assets.** That needs a separately
   authored/licensed anatomical detail asset and a distinct optional layer.
   Do not hide that gap behind generic “breast” sliders.
7. **The measurable MetaHuman gaps are production gaps**: Humanoit's Petite
   body is single-LOD, 1.75× the current authored MetaHuman body's GLB
   vertices and 1.79× its triangles, has no separate facial rig, and the local
   Humanoit assets have no LODs or motion library. The retained recipe is the
   valuable part; the Petite GLB should not become the default native body
   without a LOD/rig plan. The owned MHR starter is smaller and parametric
   but currently has only 20 coarse body directions and no detailed anatomy.

## 1. What is in the local assets

### 1.1 Representative GLB metadata

All 26 GLBs in the two requested folders were parsed. Selected rows follow.
Vertices/triangles are primitive-entry totals; materials/images are
`len(materials)` / `len(images)` in the GLB.

| Asset (under `persona/humanoit` or `persona/Persona-Tripo-Cast`) | Bytes | Verts | Tris | Meshes / prims | Skin joints | Morph targets | Mats / imgs | Animations |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- | --- |
| `humanoit/Petite-01.glb` | 59.9 MB | 668,518 | 488,674 | 9 / 18 | 3 skins × 342 | 0 | 18 / 28 | 0 |
| `humanoit/Petite-Face-Study/Petite - face study.glb` | 63.4 MB | 668,518 | 488,674 | 9 / 18 | 3 × 342 | 10 | 18 / 28 | 0 |
| `…/Body Preset Study/Persona Body Preset Study.glb` | 9.1 MB | 54,412 | 108,820 | 1 / 1 | none | 11 | 1 / 0 | 0 |
| `…/Pregnant Woman - Humanoit skin, gaze and body rig.glb` | 8.2 MB | 15,670 | 27,346 | 3 / 3 | 88 | 8 | 3 / 8 | 0 |
| `…/Pregnant Woman - Humanoit skin and eyes.glb` | 7.7 MB | 12,420 | 21,202 | 1 / 1 | 88 | 0 | 1 / 6 | 0 |
| `…/Lean Athletic Woman - …, gaze and body rig.glb` | 34.0 MB | 16,135 | 28,320 | 3 / 3 | 23 | 8 | 3 / 8 | 1 |
| `…/Bodybuilder Woman - …, gaze and body rig.glb` | 28.6 MB | 16,103 | 28,469 | 3 / 3 | 23 | 8 | 3 / 8 | 1 |
| `…/Freckled Woman - Rigged - Humanoit skin and eyes.glb` | 37.0 MB | 21,192 | 23,993 | 2 / 3 | 90 | 8 | 3 / 8 | 0 |
| `…/Fat Man - Humanoit skin and eyes.glb` | 31.5 MB | 18,854 | 28,148 | 2 / 3 | 89 | 8 | 3 / 7 | 0 |
| `…/Muscular Woman - Humanoit skin and eyes.glb` | 30.2 MB | 41,155 | 58,301 | 2 / 3 | 89 | 8 | 3 / 7 | 0 |
| `…/Old Fat Lady - Humanoit skin and eyes.glb` | 30.0 MB | 16,846 | 26,121 | 2 / 3 | 89 | 8 | 3 / 7 | 0 |
| `…/Runway Woman - Humanoit skin.glb` | 33.1 MB | 17,458 | 20,046 | 1 / 1 | 66 | 0 | 1 / 6 | 0 |

Reading across the whole local inventory:

- **GLB coverage:** `humanoit` has 10 GLBs / 164 MB; `Persona-Tripo-Cast` has
  16 GLBs / 435 MB. Of the 10 in `humanoit`, 7 are skinned, only 1 has any
  morph targets, and none has an animation. Of the 16 Tripo-cast GLBs, 9 are
  skinned, 12 have morph targets, and only 2 have one animation each.
- **No LOD declarations were found:** none of the 26 files uses `MSFT_lod`, and
  no LOD groups were present in node/mesh naming. Every body is single-LOD.
- **No single cast rig:** joint counts are 23, 66, 87, 88, 89, 90, and 342;
  three `humanoit` files and seven Tripo-cast files have no skin at all. The
  two 23-joint rigs are locally added A-pose body rigs, not the 342-joint
  MetaHuman body rig.
- **Morphs are sparse:** the common Tripo-cast morph set is 8 gaze targets
  (4 per eye, e.g. `Gaze left/right/up/down`), plus optional single `Face -
  Punk contours` on one variant. Only the face-study GLB in `humanoit` adds
  facial-shape targets. None of the regular cast GLBs has a body-shape morph
  set.
- **Hair/clothing are baked mesh sections.** For example Petite contains
  `Baked hair cards` (29,999 vertices / 30,794 triangles, 1 mesh, `Fitted
  cards` material), `Individual brow hairs` (17,472 / 14,976), `Articulated
  lashes` (9,504 / 8,640), `Teeth` (83,691 / 166,908), and separate skinned
  `Sand track shorts` (27,590 verts, 5 material sections) and `Sand crop top`
  (55,270 verts, 6 material sections). The top and shorts each carry their own
  342-joint skin. Petite has 18 materials, 28 images and 28 textures; body,
  eyes, lashes, hair, teeth, and each garment are separate mesh nodes.
- **Petite GLB extras identify garments as posed snapshots:** the scene root
  has `ultrahumanGarments: {mode:"posed", included:[…]}` and each garment node
  has `ultrahumanGarment: {snapshot:true, type:"sandShorts"/"sandTop"}`. These
  are not editable pattern/collision settings.
- **Petite-01 has no `.humanoit` source project in the inspected folders.**
  It is a `THREE.GLTFExporter r181` export with Epic copyright text in
  `asset.copyright`; its base has no morphs. The separate `Petite - face
  study.glb` is a derivative with the same geometry/material/skin totals plus
  10 morph targets (2 targets per eye, `Blink both` on lashes and body, and
  four facial shape targets on the body:
  `Face - Cheekbone and cheek volume`, `Face - Jaw and chin`,
  `Face - Bridge and nose`, `Face - Mouth and lips`).
- **The one body-shape morph study is not a usable character.** `Persona Body
  Preset Study.glb` has 11 morph targets on a 54,412-vertex / 108,820-triangle
  body and a `Neutral clay` material; it has no skin, no textures, no
  animation, and no head. The cooker script confirms it is a local research
  asset built from registered body surfaces; its morph names are
  `Body preset - {Muscular, Heavyset, Fuller figure, Older full figure,
  Andreas build, Freckled build, Runway build, Muscular woman, Lean Athletic
  Woman, Bodybuilder Woman, Pregnant Woman}`. It is evidence that a shared
  preset-morph direction set is practical, not evidence that the cast has
  those controls.
- **The 342-joint Petite body is not automatically a face rig.** Its three
  skins are the same 342-joint body skeleton repeated for body, shorts and
  top; the face-study export adds only 10 morph target entries. There is no
  separate 870-joint facial skeleton in the `humanoit` GLBs.

### 1.2 Editable `.humanoit` archives

Local files found: `humanoit/Tripo-Body-Studies/Fuller-Cast/Fat Man.humanoit`,
`Old Fat Lady.humanoit`, and (outside the two named folders, checked as an
extra local example) `tribo/Andreas-Humanoit/Andreas.humanoit`. Each is a ZIP
with exactly three entries: `project.json` plus two `assets/<sha256>` bodies.

| Archive | Project JSON | Attachments | Notes |
| --- | --- | --- | --- |
| `Fat Man.humanoit` | 61,663 B; version 3; engine `epic`; name `Fat Man`; pose `a`; amount 100; correctives true | body 6,776,168 B; face 11,205,547 B | `detail:{}`; `targets:{}`; head edits 0, strokes 0, expression/rawExpression empty; look 116 keys; digits empty; layers `[]`; prior 288 / sourceRaw 429; scale 1.14313 |
| `Old Fat Lady.humanoit` | 61,705 B; same v3/`epic` shape | body 6,779,177 B; face 11,205,552 B | same empty detail/head/layers; look 116 keys; scale 1.04839 |
| `Andreas.humanoit` (extra) | 62,123 B; same v3/`epic` shape | body 6,804,569 B; face 11,205,547 B | same empty detail/head/layers; look 116 keys; scale 1.06117 |

The embedded DNA signatures report **DNA 2.5** (for example, `Fat Man Body.dna`
is 6,776,168 indexed bytes: `desc/defn/bhvr/geom/mlbh/rbfb/rbfe/jbmd/twsw`).
Those are separate from the current clean-room DNA 2.8 evaluator.

These three baseline archives show what a handoff input looks like in
practice: they preserve DNA attachments, the raw recipe/buffers, and appearance
values, but do **not** exercise Humanoit's rich body-detail controls. (The
edited `Persona-Recipe-Study` archive is the exception, detailed in §1.3.) The
tested handoff documents that these values are preserved-only; only matching
GLB facial morphs are mapped today.

### 1.3 Older Persona studies: what is already built and proven

The second pass added the Persona-native and MetaHuman-Persona study outputs.
They are more useful than raw reference bodies in several places because they
include reproducible receipts and measured checks. They are **not** all the
same kind of artifact: some are GLBs with morph/rig data, some are scene or
material studies, and two folders are image-only studies.

| Study artifact | Bytes | Verts / tris | Meshes / prims | Skin joints | Morph entries | Mats / imgs | Clips |
| --- | ---: | ---: | --- | ---: | --- | --- | --- |
| `Persona-Native-Starter/MHR Full Body Starter.glb` | 9.16 MB | 19,455 / 36,874 | 1 / 1 | 126 | 117 names | 1 / 0 | `Forearm flex` |
| `Persona-Native-Starter/MHR Full Body Starter - Studio Shorts.glb` | 9.65 MB | 24,033 / 39,550 | 2 / 4 | 126 | 117 names / 468 entries | 4 / 0 | `Forearm flex` |
| `Persona-Native-Starter/MHR Motion Study/characters/MHR Starter - Planted Squat and Reach.glb` | 9.67 MB | 24,033 / 39,550 | 2 / 4 | 126 | 117 names / 468 entries | 4 / 0 | 3 (adds `Planted squat`, `Right reach`) |
| `Persona-Blink-Study/Pregnant Woman - Eyelid Blink Study.glb` | 8.53 MB | 15,670 / 27,346 | 3 / 3 | 88 | 10 entries / 6 names | 3 / 8 | 0 |
| `Andreas Native Head Study/Andreas native rest.glb` | 4.67 MB | 58,282 / 111,892 | 3 / 3 | 342 | 0 | 2 / 0 | 0 |
| `Andreas Native Head Study/Andreas editable head.glb` | 7.39 MB | 58,282 / 111,892 | 3 / 3 | 342 | 4 names | 2 / 0 | 0 |
| `metahuman/MC Tina - Persona Skin Preview/…Authored Skin GLB.glb` | 11.23 MB | 63,327 / 120,818 | 2 / 6 | 870 + 342 | 30 entries / 6 names | 2 / 2 | 2 |
| `tribo/bald-female-persona/persona-bald-female.glb` | 173.7 MB | 2,533,227 / 4,983,052 | 2 / 3 | 67 | 10 entries / 6 names | 3 / 5 | 0 |
| `tribo/bald-female-persona/refined/persona-bald-female.glb` | 185.5 MB | 2,533,227 / 4,985,173 | 2 / 3 | 67 | 10 entries / 6 names | 3 / 5 | 0 |
| `tribo/bald-female-persona/refined/persona-humanoit-hair.glb` | 188.3 MB | 2,563,226 / 5,015,967 | 3 / 4 | 67 | 10 entries / 6 names | 4 / 6 | 0 |
| `tribo/Andreas-Humanoit/Andreas - Humanoit skin and eyes.glb` | 24.9 MB | 16,780 / 25,931 | 2 / 3 | 89 | 8 entries / 4 names | 3 / 7 | 0 |

`Morph entries` is the sum of `primitive.targets.length`; names such as
`Gaze left/right/up/down` repeat across two eye primitives. The separate
`Control capability.json` for the blink study therefore reports six unique
controls (two blink + four gaze) even though the GLB has ten primitive target
entries. `Persona-Native-Starter - Studio Shorts` repeats the 117 body/head
shape directions on the shorts' four primitives, explaining 468 entries.

#### Native MHR starter and motion study

- `MHR Full Body Starter.glb` is the clean native base. `receipt.json` records
  MHR v1.2.2 source archive hash `e4f4…`, 18,439 source vertices, 19,455 after
  UV splits, 36,874 triangles, 126 joints, 20 body + 20 head + 5 hand + 72
  expression controls (117 names), 1 material and 1 `Forearm flex` clip. The
  neutral/posed source comparison errors are 1.09 µm / 4.77 µm; body, blink
  and jaw morph maxima are 32.8 mm, 9.63 mm and 39.71 mm; pose correctives are
  explicitly false. It carries a `Study clay` material and no texture maps.
- `MHR Full Body Starter - Studio Shorts.glb` adds `Original studio training
  shorts` (three material primitives: 1,526 vertices each, 226 + 2,080 + 370
  triangles) bound to the same 126-joint skin and shape controls. It is a
  concrete proof that one body+garment document can carry shared morphs and
  weights. It is **not** cloth simulation or proof of swimwear fit.
- `MHR Motion Study` adds `Planted squat` and `Right reach` (2.5 s clips,
  121 sampled poses each) while retaining `Forearm flex`. `Motion
  verification.json` reports, for squat, minimum shorts clearance 2.57 mm and
  0 penetrating samples/vertices, max below-rest floor 0.115 mm, return body
  and shorts drift 0, and max knee bend 58.44°. For reach it reports minimum
  shorts clearance 4.93 mm, max forearm vertex motion 0.768 m, and return
  drift 0. Four pose stills are present. This is measured skinning/clothing
  clearance on the MHR base, not a claim of anatomical detail.

#### Recipe study: edited recipe and upstream proof

`Persona-Recipe-Study/Andreas - Body Face and Waves.humanoit` is 10,965,386
bytes (project JSON 61,575 bytes; body/face attachments equal the original
Andreas DNA, 6,804,569 / 11,205,547 bytes). It is a real edited v3 recipe,
unlike the three baseline archives:

- `detail.proportionVersion = 2`; `detail.proportions = {shoulder: -6, waist:
  12}`; head `values = {jawWidth: 18, noseWidth: -12}`; `neckFit = {length: 6,
  width: -3}`; look gains `groom` (`cut: waves`, `density: 8100`, `length:
  118`), `hair: studio`, `hairColor: #713b20` (source archive had `hair:
  none`, `hairColor: #4f392c`), and 117 look keys instead of 116.
- `Recipe receipt.json` pins character revision 1 and the new archive SHA-256
  `a42b45f6…`.
- `Upstream geometry receipt.json` reports the actual upstream evaluation:
  42,307 body vertices moved (max 14.255 mm), 273 joints moved (max 10.634 mm),
  6,676 head vertices moved (max 1.346 mm), root triangles 326,460, 8,100
  fitted Waves fibers, 480 fixed roots / 480 changed guide tips with max tip
  difference 59.13 mm. `Original fit` and `Edited fit` Persona front/profile
  PNGs accompany it.

This proves recipe checkout/save, unknown-field preservation, and an upstream
round-trip through the real body/face/hair normalizer. It does **not** add a
new exported GLB, and those body/face/head/hair deformations were evaluated
upstream, not by a native Rust evaluator.

#### Blink study: independent lid morphs on the Pregnant Woman source

`Persona-Blink-Study/Pregnant Woman - Eyelid Blink Study.glb` is 15,670
vertices / 27,346 triangles, 3 meshes, 88-joint skin, 10 primitive target
entries (6 unique names: `Blink left`, `Blink right`, four gaze directions),
3 materials, 8 images, no clips. `Source preservation.json` reports: original
BIN prefix 8,196,884 bytes unchanged; changed rest vertices 538 right / 472
left; zero globe vertices changed; source skins restored; gaze targets,
materials and neutral rendered pixels unchanged; opposing-half wink pixels
unchanged. `Aperture occlusion.json` gives open > closed visible eye/iris
texels per side (right 2,495/373 → 21/0; left 2,661/373 → 30/0), and halfway
states. `Control capability.json` records the two blink and four gaze
controls and the eye-morph mesh names.

This is a validated **additive morph preparation** example (only eyelid
vertices moved; rest, UVs/materials/skinning preserved). It is not a complete
facial rig, no blink animation/clip is included, and the docs note other cast
members (Lean, Bodybuilder) lack separable lid/eyeball topology; their next
step is retopology, not copying this study.

#### Andreas Native Head Study: measured morph basis

- `Andreas native rest.glb`: 58,282 vertices / 111,892 triangles, 3 meshes,
  342-joint skin, 0 morphs, 2 materials, no images/clips. `Andreas editable
  head.glb`: same counts plus four morph names on the one skinned
  `Andreas fitted surface` mesh: `Jaw width wider`, `Jaw width narrower`,
  `Nose width wider`, `Nose width narrower`.
- `Upstream sampling receipt.json`: source body 54,412 vertices, head 24,049,
  UV-split total 56,742, 326,460 triangle indices, 342 joints; endpoints use
  source slider coordinates ±64 on jaw and nose axes and four held-out
  combinations.
- `Editable head receipt.json`: all endpoint reconstruction error 0; held-out
  vertex error ≤ 0.000240 mm (threshold 0.01 mm). `Native render comparison.json`:
  neutral Persona vs derivative rest = 0 differing pixels; native edit vs
  neutral = 14,804 differing pixels; native edit vs exact upstream through the
  same morph path differs in 192 pixels, only 2 above 2 RGB levels (max 5).
  `Character.persona.json` is revision 1 with weights
  `face/jaw_width_wider=0.578125` and `face/nose_width_narrower=0.640625`.

This proves a little more than a screenshot: two Humanoit head axes can be
baked as source-preserving sparse GLB morphs with held-out error under
0.25 µm. It proves only those **four signed directions**; the 870-joint facial
rig, expressions, teeth/eyes, and all body controls remain separate. The
source Tripo skin/wardrobe are not on this Humanoit topology.

#### Persona Rigged Cast Scene

The folder contains three `.persona.json` documents (revision 0, controls `{}`)
and their GLBs. The GLB SHA-256 values are identical to the source
`Persona-Tripo-Cast` files: Lean Athletic Woman `091ce8f0…` (16,135 vertices,
23 joints, 8 gaze targets, one forearm check), Bodybuilder Woman
`cb1e49bd…` (16,103 vertices, 23 joints, 8 gaze targets, one check), and
Pregnant Woman `121e54e7…` (15,670 vertices, 88 joints, 8 gaze targets, no
clip). `Scene.fscn` places the three labels in one scene
(`position.x = 0, -1.2, +1.2`; scale 1.78) and pins their document revisions.
It proves portable multi-character scene references and reuse of existing
rigged cast exports. It does not supply a common rig (23 vs 88 joints), new
anatomy, or runnable animation for Pregnant Woman's file in that scene.

#### Dense bald-female studies

`tribo/bald-female-persona` is a different, very dense research branch built
from the original Tripo body plus a rig donor and Humanoit Petite eye/skin
detail. `authoring/README.md` describes Python 3.12 + NumPy/SciPy/Pillow
scripts; these are authoring studies, not runtime code.

- Base GLB: 2,533,227 vertices / 4,983,052 triangles, 2 meshes, 67-joint skin,
  10 target entries / 6 unique names: two blink names on the `Original Tripo
  Surface` and four gaze names on the `Humanoit eyes`; 3 materials, 5 images. `rig-receipt.json` records 2,531,687 body vertices,
  65 body + 2 eye joints, rest positions unchanged, alignment P95 1.5898 mm,
  donor triangle P95 1.2321 mm, and blink displacement on 3,693/3,556
  vertices. `base_color` is original Tripo, roughness is transferred Humanoit
  skin distribution, eyes are Humanoit Petite 01 eye meshes/iris maps.
- `refined/persona-bald-female.glb` is 185.5 MB, 4,985,173 triangles, same
  2,533,227 vertices/67 joints, with revised eye openings (orbital faces
  removed 1,719 instead of 3,840, blink displacement 2,224/2,179). The
  `refined/rig-receipt.json` records eyelid opening targets and that original
  rest positions remain unchanged.
- `refined/persona-humanoit-hair.glb` adds Petite hair cards: 3 meshes,
  2,563,226 vertices / 5,015,967 triangles (+29,999 vertices, +30,794
  triangles), 4 materials, 6 images. `restored-torso/` has further material
  fixes: the receipt reports 5,699,159 core texels exact original Tripo color
  and 8,546,589 outside texels exact previous values, with changed counts for
  color/normal/roughness.
- It proves donor-rig transfer, Humanoit eye/iris transfer and optional hair
  cards can be combined on a 2.5M-vertex Tripo surface. It is roughly 130× the
  MHR starter's vertex count (2.53M vs 19,455) with only 67 joints, no clips,
  and no LODs; it is not a performance-ready full-body base.

#### Image-only or source-only studies

- `tribo/Fuller-Figure-Rig-Comparison/persona-rig-comparison.png` (1,420×723
  only) is a label-and-pose comparison of Mixamo 65-joint vs UE5 preset
  87-joint rigs at bind, 58° arm raise, 75° knee bend and 75° forearm twist.
  There is no GLB, character document or numeric receipt in that folder; treat
  it as visual evidence, not a verified runtime asset.
- `tribo/persona-study.8kVUgb` has four clay PNGs only (`clay-front/back/profile`,
  `muscular-male-clay.png`), with no source model, settings or receipt. It is a
  visual body study.
- `humanoit/Petite-Face-Study` is the derivative 10-morph study in §1.1; it has
  a review PNG but no separate numeric receipt. `humanoit/Tripo-Body-Studies`
  contains the two DNA 2.5 body studies, `female-front-profile.png` and
  `male-front-profile.png` showing Tripo source → fit in source pose → reopened
  Humanoit DNA, plus the Fuller-Cast archives/images. The renders are visual
  cross-checks; the .dna files are 4.2–4.3 MB DNA 2.5 assets with nine layers,
  not the native v2.8 path.
- `Persona-Tripo-Cast/Body Preset Study` is the 11-target, unskinned clay
  shape study described in §1.1. It has no attachment or rig, so it proves
  shape-direction cooking on its own topology, not a full character.

#### MetaHuman-Persona studies: skin, groom and performance

- **Authored import baseline:** `MC Tina - Authored Body and Face.glb` is
  63,327 vertices / 120,818 triangles, two meshes (six primitives), skins 870
  (Head) + 342 (Body), 30 morph entries (six names on each head primitive),
  no materials/images, two check clips (`Persona forearm check`, `Persona
  neck check`).
- **Skin Preview / Skin Scene:** both use the exact same `1b50a430…` GLB
  (11,230,744 bytes; 63,327/120,818; 2 materials, 2 images) as the performance
  scene. `Material Binding Receipt.json` records authored DNA:
  head v2.5 55,034,085 bytes, body v2.8 4,590,097 bytes; DCC bindings
  `head_lod0_mesh ← Head.png`, `body_lod0_mesh ← Body.png`; six position
  buffers unchanged. The six LOD0 geometry pieces are head 24,408/48,004,
  teeth 4,595/8,350, eyes 802/1,536 each, cartilage 386/576, body
  32,334/60,816 triangles; 8 head LODs, 4 body LODs, 870/342 joints, 27 shared
  bind joints, six face controls and two clips. The receipt's scope is **base
  color only**: other channels, iris/cornea, eyelashes, grooms and garments
  are outside this GLB; four shader meshes (saliva, eyeshell, eyelashes,
  eyeEdge) are explicitly omitted. `Skin Scene` pins revision 0 of the
  document to that skin GLB.
- **Performance Scene:** `MC Tina.glb` has the identical `1b50a430…` hash.
  Its document is revision 1 (`provenance.label = Authored MC Tina`,
  `controls.face/gaze_right = 0.0`); the scene loops `Persona forearm check`,
  assigns a 72-sample / 24 fps take (2.958 s) and can show the original
  3-sample GNM take in a separate scene. The take has only
  `face/jaw_open` and `face/blink_both` (range ~0.006–0.760 and
  ~0.002–0.569); the README records Player renders of Neutral/Jaw/Blink on
  Metal and states iris/mouth shading remain separate work. It proves an
  authored jaw/blink take can drive the skin-bound face with a body clip; it
  is not a full performance-animation library.
- **Groom Attachment:** two `PGBIND01` sidecars, 2,448,228 bytes each, bind
  68,005 total roots (67,290 render + 715 guides) to 24,408 authored-head
  vertices: `MessyWavy Clay.pgbind` targets the `770367de…` authored import GLB;
  `MessyWavy Skin.pgbind` targets the `1b50a430…` skin GLB. Their first
  48 bytes contain the matching source SHA-256 and root count. Receipts report
  2,226 mapped target vertices, maximum position error 9.55e-05 mm, UV error 0,
  root reconstruction max 0.000228 mm, root-offset mean 0.0648 mm / max 0.3609
  mm; render/guide triangle shifts from the source groom head are ~65–72 mm
  mean/max, so this is a real cross-head transfer, not an identical bind
  surface. The files are attachment data only; no strand-render scene is in the
  folder. Docs say ordinary Persona displays imported hair as textured
  triangles and Editor/Player still need a portable groom input and verified
  scalp transfer.

### 1.4 What the second pass changes in the assessment

- The **owned MHR starter is now a stronger first target than the first pass
  implied**: it already has 117 working shape directions, 126 joints, a
  forearm clip, a working studio-shorts variant and verified squat/reach
  clearance. The near-term task is to extend that body's control basis toward
  Humanoit's 40 proportion fields and per-side breast/glute controls, not to
  start a new unrigged mesh or adopt Petite's 56,742-vertex single LOD.
- **Baked morph directions are a proven local technique.** The native Andreas
  head study baked four signed controls with held-out vertex error ≤0.000240 mm;
  the blink study added two eyelid controls with rest-preserving source checks.
  This supports adding a bounded set of Humanoit shape axes as morph targets
  on the chosen base, provided each axis is sampled/validated and its topology
  cost is accounted for.
- **The recipe edit path is proven upstream but not native.** Body/face/neck/hair
  recipe edits round-trip and evaluate in Humanoit (42,307 body vertices moved,
  8,100 Wave fibers), yet the Rust stack still lacks a native evaluator for
  body/face/hair and has no updated paired GLB in the Recipe Study folder.
- **Texture and groom attachments are partial, not complete.** Skin Preview
  adds only two base-color maps (2 textures/materials); Groom Attachment proves
  68,005 root bindings but no standalone hair visual/scene artifact; the
  current docs explicitly list iris, cornea, lashes, grooms and garments as
  outside the skin GLB. These are integration wins, not proof of a full
  appearance stack.
- **None of the additional study artifacts proves detailed body anatomy.** The
  new native studies mostly reinforce rig, shape-direction, blink, skin and
  groom transfer. No new file provides nipple/areola or external-genital
  geometry/materials; that remains the separate licensed-authoring item in
  P2 of §5.

## 2. What the pinned Humanoit source actually provides

The pinned source is a large implementation, not a specification-only sketch.
The body/anatomy-relevant pieces are concrete:

| Area | Present upstream | Evidence / useful content |
| --- | --- | --- |
| Generic MHR body controls | 29 controls in five groups | `src/body/parameters.js`: Body 4 (height 145–210, frame, fullness, muscle); Torso 8 (shoulders, chest, bust, waist, hips, seat, depth, torso length); Legs 9; Arms 5; Head 3. Others are -100..100. Expands through MHR identity/parameter arrays. |
| Proportions | 32 primary + 8 foot = 40 controls | `src/epic/proportions.js` (`primaryProportions` at line 7) — e.g. head/shoulder/arm/leg/waist/hip widths in %, rib/waist/hip/seating depth, head/chest/waist/hip/knee/ankle forward shifts in mm. `footProportions` adds foot reach, foot forward, ankle cuff, toe line, heel contour, Achilles, outer slope, arch slope. |
| Local contours | Per-section curve controls | `src/epic/contour.js` (line 17): torso trunk 18 stations × outer/front/back, leg 16 stations × outer/inner/front/back, arm 11 stations × outer/inner/depth; plus back/shoulder and joint-placement fields. Millimetre-scale local offsets. |
| Breast surface controls | 9 per side + optional physics | `src/epic/breasts.js` line 4: `size` -30..45%, `projection` -12..20 mm, `width` -25..25%, `roundness`, `upper`, `lower` -100..100%, `lift` -15..20 mm, `spacing` -22..22 mm, `gravity` -100..100%. Optional soft-body physics: firmness 0..100 (50), damping 0..100 (35), support 0..100 (10). It uses patch masks over the neutral breast surface and displaces them; it is not a texture-only control. |
| Glute/hip/upper-thigh controls | 15 per side + optional physics | `src/epic/glutes.js` line 6: size -30..40%, projection -16..25 mm, roundness, spread, turn, upper, lower, fold, gravity -100..100%, width -14..14 mm, high -12..12 mm, dip -12..12 mm, transition (inner thigh) 0..12 mm, adductor 0..16 mm, lift -15..18 mm. Shares `src/epic/soft-body.js` cage solve with breast controls. |
| Body region masks | 17 named surface masks | `src/body/regions.js`: shirt, shorts, torso, arms, legs, head, hands, feet, eyes, mouth, neck, toes, fingers, knees, ankles, shoulders, elbows. They are used for sculpt/skin/dynamics/garment fitting, not only for rendering. |
| Posing | Seven body poses plus manual pose deltas | `src/body/parameters.js`: A, T, relaxed, contrapposto, stride, squat, reach; `src/body/rig.js` and `pose-data.js` provide joint edits. |
| Face / facial anatomy | Large separate face stack | `src/head/anatomy.js` (12.5 KB) has named regional controls (Brows, Outline, upper/lower jaw, Cheeks, Chin, Nose, Lips, Eyes, Skeleton, dental/teeth/tongue modules). `LICENSES.md` identifies locally converted facial anatomy from BodyParts3D (CC BY 4.0). This is a head feature, not a body/genital feature. |
| Skin / look | 116 scalar look keys in local projects | Keys cover `skinTexture`, `skinRoughness`, `skinFlush`, `skinFreckles`, pigment (melanin/pheo/warmth/olive/saturation/blood/oxygen/etc.), subsurface parameters, oil/sweat/fuzz/pore/grain/lines/cavity, eye iris/pupil/wetness/veins, brow/lip/nail, body texture and tone, hair color, clothing/skirt/stockings/outer/bottom/head fitting and lighting. `src/skin/parameters.js` groups them; `src/skin/body-detail.js` reads optional 2048×2048 body normal/cavity tiles; `src/skin/body-variation.js` adds bind-space pigmentation/flush. |
| Hair | Large editable hair stack | `src/hair-studio/` has 132 files including curves, locks/cards, flow, silhouette, contact, dynamics, root pigment, wig fit, headwear and portrait/game export. The repo docs describe an editable 20,000-strand Shadow Blonde example and strand-to-card work. Local GLBs contain only baked hair-card geometry. No `.hair` sidecar is present in the inspected local folders. |
| Clothing / wardrobe | Large procedural tailoring stack | `src/clothing/` has 170 files: patterns, gathers, pleats, tucks, welding, drape, contact/clearance, fitted shells, knit/shader, layer order and wardrobe export. Local Petite garments are posed snapshot meshes, not those recipes. The three `.humanoit` archives have no wardrobe sidecar and empty layers. |
| Gender | No gender setting found | Full-text search over pinned `src`, docs, scripts, skills, services, tests and README returned no `gender` occurrence; no `gender` key exists in the local v3 project JSON. Male/female variation comes from selected body assets/presets/DNA, not a sex/gender switch. |
| Explicit body-detail anatomy | Not present in the pinned source or local assets | Search for `nipple`, `areola`, `vulva`, `vagina`, `penis`, `scrotum`, `clitoris`, `perineum`, `anus` found zero occurrences (the three `labia` hits are dental `labial` comments). No source file or module name covers these areas. `head/anatomy.js` and `src/extremities/foot-anatomy*.js` do not cover them. The only separate body-detail maps are skin relief/cavity textures, not anatomical areola/genital geometry. |

### 2.1 What “anatomical” does and does not mean here

The evidence supports saying Humanoit has **anatomical body-shape modelling**
in the soft-tissue and silhouette sense: breast volume, glute/hip and upper
thigh transitions, bust/hip/waist proportions, shoulder/back contour relief,
muscle definition, local cross-sections, and head/neck/jaw anatomy. It does
**not** support saying the pinned source or these local files provide a
detailed nipple/areola or external-genital surface layer.

The clay reference renders (`Tripo-Body-Studies/female-front-profile.png`,
`male-front-profile.png`, and the Fuller-Cast front/profile PNGs) show those
smooth volumes and the intended neutral/clothed placement. They are useful
art direction for a clinical anatomy pass. They are not a substitute for a
vertex/mask/normal-map source, and an absence of visible detail in an
untextured render is not a mesh-level proof of absence. The source search plus
the absence of a dedicated mesh/material node or look key is the stronger
evidence for the current “no detailed anatomy” conclusion.

## 3. What Super Persona can import now

There is already a source-preserving intake path; it is intentionally not the
same thing as fully re-evaluating a Humanoit character.

- `foreplay_persona::humanoit_project::HumanoitProject::read` opens ZIP or
  legacy JSON with bounded sizes, checks the archive structure and attachment
  digests, retains the complete project JSON as a `serde_json::Value` (unknown
  fields survive), and separates attachments, optional wardrobe/face/lips
  sidecars and thumbnail. It can rewrite only expression values and preserve
  every other archive member. See
  [humanoit_project.rs](../../crates/foreplay-persona/src/humanoit_project.rs)
  and [the intake guide](humanoit-project-intake.md).
- The paired handoff (`super_persona::humanoit_handoff` / `persona-humanoit`)
  publishes an unchanged `Source.humanoit`, unchanged `Character.glb`, a
  versioned `.persona.json` document and a receipt with both digests. It reads
  the GLB's authored morphs and maps Humanoit expression settings only when a
  matching control exists. Current mapped settings are `lookX`, `lookY`, `blink`,
  `blinkL`, `blinkR` and `jawOpen`; default behaviour keeps the exported pose,
  and `--neutral-export` enables signed gaze/blink/jaw pushing. Missing,
  ambiguous, raw-override and overlapping settings are reported rather than
  guessed. The tested real result is four gaze morphs for Andreas, Fat Man and
  Old Fat Lady; those archives have no active semantic expression.
- The handoff report's `preserved_only` list explicitly includes skin/eyes/hair/
  makeup/wardrobe appearance, body targets, scale, pose, clothing layers,
  hand/foot digits, head sculpt/fit/topology settings, raw expression overrides,
  embedded DNA/authored references and authoring libraries. These are retained
  in the source archive, not evaluated by Persona.
- `CharacterDocument` stores a portable, revisioned JSON document over an
  immutable GLB: relative source path, SHA-256, provenance, and authored
  `controls` with stable names. `authored_morph_control` turns `Body preset -`,
  `Body -`, `Face -` and `Fit -` morph names into grouped control IDs. This is
  enough to carry a morph-driven Humanoit/Tripo export and its revisions, and
  it already supports undo/optimistic concurrency through its own revision
  store. It does not itself create body anatomy.
- The recipe CLI (`persona-humanoit recipe-checkout` and `recipe-save`) now has
  a documented body/face/neck/hair edit path. The exercise in
  `Persona-Recipe-Study` proves an archive can be checked out at a character
  revision, edited and reopened with all unknown fields intact, then evaluated
  by the upstream normalizer (numbers in §1.3). This is the current way to edit
  Humanoit body proportions (`shoulder`, `waist`, etc.) without rewriting raw
  JSON; the evaluated result still requires an upstream export to become a GLB.
- `SuperPersonaProject` currently models the `.mhpkg` path (`MhpkgInspection`,
  `MhpkgCharacterPlan`, look/identity, DNA 2.8 summaries). Neither the Humanoit
  archive/recipe nor the older Persona study records are first-class project
  sources there; they are separate handoff and `CharacterDocument` paths. There
  is therefore no single Super Persona project document yet that holds a
  Humanoit recipe, its GLB edit controls, and its body-shape settings together.

In short, **what works now** is byte-preserving source intake, source pairing,
facial expression mapping where GLB morphs exist, the documented
body/face/neck/hair recipe round-trip, a portable control document over owned
GLB morphs, the native MHR starter/shorts/motion harness, measured blink and
jaw/nose-width morph studies, and partial base-color/groom-attachment studies.
**What does not work yet** is a native Rust evaluator for the full
body/hair/clothing/skin recipe, a general body-shape editor inside Persona /
Super Persona, complete material/groom playback, LOD coverage on the Humanoit
body, or the anatomical detail layer.

## 4. Measurable gaps versus the current MetaHuman baseline

The fair GLB-to-GLB comparison is against `MC Tina - Authored Body and Face.glb`:
its `body_lod0_mesh` has 32,334 render vertices and 60,816 triangles on a
342-joint skin. The DNA summary has four LODs, LOD0 30,455 vertex positions /
30,408 polygons, and 4 body mesh sections.

| Measure | Humanoit `Petite-01` body | Current MetaHuman baseline | Consequence |
| --- | ---: | ---: | --- |
| GLB render vertices / triangles | 56,742 / 108,820 | 32,334 / 60,816 (`body_lod0_mesh`) | 1.75× vertices and 1.79× triangles on its only LOD; Petite is a heavier static reference, not a LOD-ready asset |
| Body LOD count | 1 | 4 DNA LODs (LOD0–LOD3) | Humanoit body has no crowd/impostor fallback in the export |
| Body skeleton | 342 joints; repeated on 3 skins | 342-joint body **plus** separate 870-joint Head | Petite lacks a separate facial skeleton; local Tripo rigs range 23–90 joints |
| Face controls in GLB | 0 (base); 10 (face-study: gaze/blink/4 face shapes) | 30 head morph entries (6 targets over 5 head primitives) in the current authored preview | Humanoit face study is not FACS/expression parity; it is a small shape study |
| Body-shape controls in GLB | 0 morphs on Petite body; 11 presets only on unskinned clay study | No body morphs in current preview, but body DNA has 176 raw controls, 72 RBF solvers / 215 RBF poses, 8 twist + 8 swing and 342-joint evaluation | Humanoit upstream has richer named shape controls, but none are present in the interactive Petite GLB |
| Animations | 0 | 2 authored preview checks (`forearm`, `neck`) | No motion library in local Humanoit/Tripo files; only the two 23-joint rigs have `Left forearm flex check` |
| Materials / images | 18 / 28 | 0 / 0 in the geometry preview; Skin Preview adds 2 / 2 base-color-only | Humanoit has the richer baked set; the MetaHuman skin study is a deliberate base-color slice, not a full material stack |
| Editable recipe in project | none for Petite in these folders | DNA + inspector pipeline, v2.8 summary | Humanoit recipe must be retained and typed; a baked GLB alone loses body control |

Additional observations that matter for production:

- Petite's total character is 668,518 vertices / 488,674 triangles: its body is
  only ~8.5% of its vertices. The rest is dominated by hair/eyebrows/lashes,
  teeth (83,691 vertices) and garments. Total character size (59.9 MB) is
  5.75× the current MetaHuman preview file (10.4 MB); raw size is not quality.
- MHR Full Body Starter (our existing owned baseline) is 19,455 vertices /
  36,874 triangles / 126 joints with 117 morph directions and one forearm
  flex clip. Its Studio Shorts variant and MHR Motion Study add verified
  shared garment skinning and two 2.5 s squat/reach clips with zero shorts
  penetration (§1.3). Petite's single body LOD is ~2.9× both its vertices and
  triangles while dropping the MHR parametric system — evidence for adapting
  the Humanoit **control math** to an owned base rather than adopting Petite
  as the native base.
- The measured position bounds are metre-scale (Petite overall accessor extent
  `1.547 × 1.720 × 0.368 m`; the MHR starter is `1.306 × 1.727 × 0.395 m`), so
  units are not the blocker. Topology/rig/control semantics are.

## 5. Recommended first slice (prioritized, with evidence gates)

### P0 — retain and type the recipe first

**Add a first-class `HumanoitRecipe` record to the project store** (future code
change; not part of this review): archive SHA-256, schema/engine/project name,
attachment IDs and digest/size, source GLB SHA-256, look/head/detail/targets
references, and presence/absence of wardrobe/hair sidecars. The current
`HumanoitProject::read` is sufficient to source this evidence; the handoff
already reads and verifies digests. A raw JSON blob is preferable to losing
unknown fields.

**Add a versioned `BodyShapeSpec` value object** independent of evaluation:
`mhr` (29 controls), `proportions` (40), `breast` (left/right 9 + optional
physics), `glutes` (left/right 15 + optional physics), and optionally
`local_contours`/`muscle_definition` later. Copy exact source ranges, units,
per-side semantics and defaults from `src/body/parameters.js`,
`src/epic/proportions.js`, `src/epic/breasts.js`, `src/epic/glutes.js`.
Reject non-finite/out-of-range values. This is implementable now and makes
the real values round-trip even while geometry evaluation is pending.

Tests: parse the three real archives with `detail:{}` as defaults; serialize and
reload a non-default body shape without drift; invalid ranges rejected;
left/right fields independent; a source fixture that includes `detail`
round-trips through the reader/handoff without changing bytes.

### P1 — deliver a usable shaped body on an owned base

1. **Topology adapter and body masks.** Port the concept of
   `src/body/regions.js` and the breast/glute patches, not its indices. The
   upstream MHR archive guard expects 73,639 base positions, 147,274
   triangles (441,822 index entries) and 127 parents; our MHR starter has
   19,455 GLB vertices / 36,874 triangles / 126 joints. Those are not interchangeable index spaces. Derive
   or author masks/anchors for the chosen owned base and keep a golden fixture
   for each mask.
2. **Rest-space silhouette controls.** First implement the proportions field
   and the non-physics breast/glute deltas. Upstream formulas are plain
   vector math with named anatomical landmarks and smooth masks; port them only
   after masks/anchors exist. Keep neutral (all-zero) bit-identical.
3. **Typed garment-fit tests before soft-body physics.** Use the existing
   Petite shorts/crop-top sections only as reference; no swimwear fixture was
   found. Author two neutral test garments (bandeau/one-piece upper and
   low-rise bottom/trunks). For each control extreme assert: no surface
   penetration, no garment/skin crossing at midline, no masked outside vertex
   moving, and bounded edge stretch. Stress poses should include the upstream
   `src/body/parameters.js` poses (A/T/relaxed/contrapposto/stride/squat/reach),
   or a subset relevant to cloth.
4. **Then port soft-body cages.** `breast-physics.js` and `glutes.js` use
   `makeCage`/`settleCages`/`cageMotion` on `spine_04` and `pelvis`; these need
   bindings and skin matrices. Do not block static shape work on this. If
   motion ships, compare static settle against a rest baseline and test
   damping/firmness/support separately with small deterministic steps.

Evidence gate: formulas, ranges, patch masks and pose names are present in the
pinned source; **our own anchors and skin bindings are missing**. A direct
copy without remapping is not justified.

### P2 — anatomical surface detail (separate from body-shape sliders)

The evidence above says Humanoit cannot supply this layer. Plan it as a
separate optional, neutral, versioned `anatomical_detail` asset:

- separate authored clean-room geometry or local surface-detail overlays for
  **nipple/areola** and **external genitalia/perineal** regions, with explicit
  left/right region IDs, neutral clinical names (`anatomy.areola.*`,
  `anatomy.genital.*` perhaps) and no erotic naming or default reveal;
- license/provenance record (source, consent, redistribution rights) and a
  “clothing-safe/default off” policy in the project store; do not embed such
  assets in defaults without review;
- test default-off equality with the base surface, region-isolated nonzero
  deltas, seam/continuity and normal orientation, and behaviour under the same
  shaped-body and pose stress cases. If using high-resolution geometry, track
  added vertex/triangle cost against the body budget.

Do not fake this with `breast.size`/`glute.projection`: those change smooth
volume, not anatomical detail. Do not claim a licensed source exists until one
is actually obtained and recorded.

### P2/P3 — make the result production-ready

- **Rig policy:** test whether Petite's 342-joint names/hierarchy match the
  MC Tina body; if so, use a single shared skeleton and delete duplicate skin
  declarations. Otherwise retarget. The 23-joint local casts are useful only
  for preview tests, not general animation.
- **LODs:** author at least the four LODs (30k/7.6k/3.3k/1.0k-position class
  baseline) for whatever body wins. The local Humanoit GLBs have none.
  Compare silhouettes and landmark error at each LOD; the sub-1k LOD matters
  for crowd/billboard claims.
- **Face:** reuse the existing 870-joint MC Tina/MHR face path; do not treat
  the 10-target face study as parity. Extend `humanoit_handoff` expression
  mapping only where authored morphs actually exist. Current mapping covers
  gaze/blink/jaw; no claim of full expression/animation parity.
- **Skin/look:** expose the 116 Humanoit look keys through a typed read-only
  import first; map only keys whose target semantics are verified. Current
  handoff preserves them verbatim. `bodyDetailGLSL`'s optional 2048² tiles are
  a separate asset dependency, not a reason to invent values.
- **Hair and clothing:** keep Petite's baked cards/garments as appearance
  references. Editable strands or pattern garments need Humanoit's source
  authoring modules or exported `.hair`/wardrobe sidecars; none are in the
  local folders.
- **Measurement UX:** show body results in cm/mm and percent with the source's
  units; store the unit and range in the control schema; expose pair separation
  as anatomical left/right rather than an opaque single slider. Do not conflate
  a body phenotype/shape with gender identity.

## 6. Tests to require before claiming progress

1. `humanoit_recipe_roundtrip_v3`: read all real archives, keep unknown fields
   and attachment bytes identical, verify digest failure rejects.
2. `body_shape_spec_ranges`: boundary values for 29/40/9+15 controls, per-side
   independence, invalid values rejected; no geometry side effect until evaluate.
3. `breast_projection_response`: +20 mm projection moves the apex in the
   expected normal direction, near-zero outside the breast mask, mirror-symmetric
   left/right with mirrored inputs, and keeps the sternum/midline stationary.
4. `glute_hip_response`: width/high/dip/projection act on the defined regions;
   no vertex crosses the midline; inner-thigh transition/adductor bounded.
5. `proportion_controls`: height/width/forward-shift changes match expected
   landmark deltas; no vertex crosses the midline; neck/collar seam stays closed.
6. `garment_clearance`: neutral and max-range breast/glute/hip-proportion cases;
   crop top/shorts reference and the new neutral swimwear fixtures; assert no
   body/garment penetration and no extreme stretch.
7. `anatomical_detail_default_off`: absence/empty optional layer leaves every
   vertex and material hash unchanged; when present, only declared masks move
   and all licences are recorded.
8. `lod_and_rig`: each LOD has the expected joint subset, silhouette/landmark
   error budget, and no missing skin weight; keep the existing 4-LOD MC Tina
   shape as the reference budget.
9. `recipe_edit_roundtrip`: start from the Andreas v3 archive, apply the
   `shoulder -6 / waist 12 / jawWidth 18 / noseWidth -12 / neckFit / waves
   8100` edit set, reopen it and verify the receipt fields and source
   attachment IDs; the existing `Persona-Recipe-Study` receipts are the golden.
10. `source_preservation`: a non-default Humanoit `detail`, `look`, `head`, and
   `targets` fixture round-trips to an archive whose all non-expression bytes
   compare equal (the current expression rewrite already has this test shape).
11. `mhr_starter_guard`: pin 19,455 render vertices / 36,874 triangles / 126
   joints / 117 named controls and the one Forearm flex clip; then require
   the squat/reach checks (0 shorts penetration, 2.57/4.93 mm minimum clearance,
   zero return drift) after any body-shape port.
12. `blink_aperture_guard`: keep the blink study's rest/closed aperture counts
   and changed-vertex counts; reject a blink implementation that moves globe
   vertices or alters neutral pixels or the opposite side.
13. `authored_attachment_guard`: `PGBIND01` count 68,005, source digest binding,
   24,408 head vertices and the published attachment error metrics must be
   checked before using the groom study as a regression asset.

## 7. Bottom line

Humanoit is a good **design and formula donor** for full-body shape: its
regional proportions, contour curves, bilateral breast/glute controls and soft
tissue cages are concrete, implemented, and more expressive than the current
Super Persona body surface. The local export/cast set is a useful reference
for varied silhouettes, but is not yet a native LOD/rig/body-control asset.
The three baseline `.humanoit` files do not contain the rich detail recipes;
only the edited `Persona-Recipe-Study` archive exercises them (and that was
evaluated upstream). The handoff must keep an archive recipe, not flatten it
into a GLB.

The second pass changes the starting point: the owned MHR starter already has
117 shape directions, a 126-joint skin, a studio-shorts garment and measured
squat/reach clearance; the head, blink, skin and groom studies also show
repeatable source-preserving ways to add narrow capabilities. The immediate
work should therefore be to extend those owned baselines with the
recipe/`BodyShapeSpec` contract, a topology-mask adapter for the first MHR
rest-space breast/glute/proportion slice, and endpoint-baked shape axes with
held-out error tests. Explicit nipple/areola and external-genital detail is a
separate licensed anatomical-authoring task, not a Humanoit port. No claim of
full replacement, anatomical completeness, or a swimwear-ready final asset
follows from this review alone.
