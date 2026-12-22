# Full-body anatomy review: Humanoit, current Persona studies, Rosebud, and reference tools

Reviewed 2026-12-20. Evidence-based geometry/visual review; no runtime code
was changed. The new files are one rendering/review example, this report, the
standalone [anatomy reference-tool audit](anatomy-reference-tools.md), and
ignored captures under `port_mounts/`. The earlier
[Humanoit → Super Persona review](humanoit-superpersona-review.md) covers the
inventory, feature matrix, and authored body controls; this report answers a
narrower question: **what full-body surface and anatomical geometry actually
exists, is it renderable, and what can wear a real bathing suit next?**

## Short version

1. **No local candidate is an anatomically complete, garment-ready native
   base yet.** The owned MHR starter is the best topology/rig baseline, but
   its untextured clay is smooth and featureless in the breast/genital detail
   that an anatomy requirement calls for. The other useful references are
   either high-density but static (Petite) or detailed but damaged/has baked
   underwear geometry (Lean Athletic).
2. **Petite-01 is the strongest full-body shape reference.** Its separately
   named `Fitted body` is one closed shell after a positional weld: 56,742
   raw glTF vertices (54,412 unique), 108,820 triangles, boundary edges 0,
   non-manifold edges 0. It is a T-pose and its external anatomy is smooth /
   simplified (no detailed genital or nipple surface visible in the clay).
3. **Lean Athletic Woman has more visible surface anatomy but is not a clean
   nude base.** The `skin and eyes` GLB has a 12,885-vertex body-only mesh but
   also has **modeled thong/bikini-string geometry inside that same body
   mesh** — it survives a constant-albedo clay render, so it is geometry, not
   paint. Topology is also open: 264 welded boundary edges and 132
   non-manifold edges.
4. **MetaHuman remains a composite reference.** MC Tina's 30,455-position /
   60,816-triangle body LOD0 is a separate unwelded torso base plus independent
   face/eyes; it reaches full character only when the face subset is added.
   Halloween DCC is accessible through the existing DCC importer (DNA 2.5),
   but the direct 2.8-only reader rejects it. A Halloween import report is
   present below; no Halloween render was made in this pass.
5. **Rosebud gives concrete low-resolution male anatomy examples** — separate
   `nudeonly_*` meshes with short shaft/testicle chains for Mario/Wario,
   a separate naked lower-body piece for Luigi, a 29-joint Felix layer, and a
   donor/reshape system (`anatomyDonor`, `anatomyShape`, `nudeBones`). They
   are design references only: licensing/provenance is not independently
   established and several anatomy surfaces are low-resolution or donor-fit.
6. **Standalone anatomy tools are real, richly rigged references, but not
   product-ready assets.** The vulva/anus tool is 804 verts with a 165-bone
   rig, 38 boundary edges, 6 named non-Basis shape keys and 95 pose
   constraints; the penis tool is 1,808 verts / 24 bones / 9 shape-key blocks
   with foreskin and urethra controls. See the separate [tool audit](anatomy-reference-tools.md).

## What was measured and rendered

### New example

`crates/foreplay-render/examples/persona_humanoit_anatomy.rs` is a new,
dependency-free GLB accessor reader plus a caller of the existing public
`WgpuRenderDevice::render_persona_character_view_rgba`. It reads the body
surface by material name (`Character surface` for Petite) or first primitive
(Lean/MHR), reports counts/bounds/UV ranges and a welded topology audit, then
renders flat body-only clay at the MetaHuman baseline camera.

```sh
cargo run --locked -p foreplay-render --example persona_humanoit_anatomy -- \
  port_mounts/persona-humanoit-anatomy \
  "/Users/xmacbookm5/Projects/persona/Persona-Tripo-Cast/Lean Athletic Woman - Humanoit skin and eyes.glb" \
  /Users/xmacbookm5/Projects/persona/humanoit/Petite-01.glb \
  port_mounts/persona-mc-tina-visual-board/mc-tina-full-body-body-face.png \
  "/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Full Body Starter.glb"
```

No Cargo manifest change and no modification to any existing example, library
file, user folder, or other agent's document was made. The example's accessor
decode is linear-float POSITION/NORMAL/TEXCOORD_0 plus indices; it applies no
skinned pose and no morph targets (this is the rest-pose shape comparison).

### Matched setup

- The existing MC Tina body+face baseline tile is
  `port_mounts/persona-mc-tina-visual-board/mc-tina-full-body-body-face.png`
  (224,010 B, sha256 `5f35d9f6…c6a42e3`, 640×960). Its recorded bounds are
  `(-0.4769,0.1301,-0.1421)..(0.4770,1.7284,0.2628)`; these include the
  unclothed scene's residual cloth extents, so they are the exact camera
  bounds used by that existing baseline, not a new fit.
- Humanoit Lean and MHR Starter were **uniformly scaled and translated to the
  same 1.5983 m vertical extent** and centered at the same scene center. No
  non-uniform stretching. The camera is the same `render_persona_character_view_rgba`
  call at 640×960, yaw 7°, pitch 2°, same clay material and `SkinComplexionParams`
  used by the full-body baseline (`melanin .24`, zero flush/oil/pore/freckle,
  `CLAY_SRMF`, body albedo `[184,148,124,255]`). Thus body widths are a fair
  height-normalized shape comparison; scale is deliberately removed.
- Petite is a T-pose while MC Tina/Lean/MHR are A-like. It was normalized to
  the same height but framed to its own AABB in a 1024×1024 tile; **do not
  compare its arm span/torso widths to the A-pose board without retargeting**.
- MHR and Lean share a union-bounds camera in their two-panel board
  (`mhr-starter-vs-humanoit-body-board.png`) because MHR's normalized arm span
  is wider than the MC baseline bounds. It is the same yaw/pitch, light,
  material and vertical scale; the two panels share exactly the same camera.

### Result files (all ignored captures)

| file | dimensions | bytes | sha256 |
| --- | --- | ---: | --- |
| `port_mounts/persona-humanoit-anatomy/humanoit-vs-metahuman-body-board.png` | 1280×960 | 456,645 | `505438be0630e261ef422a7073cba176d2e43a84b55092cf72c90075023b5eac` |
| `port_mounts/persona-humanoit-anatomy/humanoit-lean-body-clay.png` | 640×960 | 235,689 | `02f8bca029620282a2a17be0f521129a93f3ac7fb258d903cb261c9554a89d73` |
| `port_mounts/persona-humanoit-anatomy/humanoit-petite-body-clay.png` | 1024×1024 | 292,179 | `1e5ff992978a7ea8c929f436dbef543e1d3318c38bceaf09766b5fb27e616cd1` |
| `port_mounts/persona-humanoit-anatomy/humanoit-lean-clay-hip-detail.png` | 780×660 | 51,890 | `34630ad749f4305b466376b774826a227a18bb3fdb04a47aed7fa417643cbe8e` |
| `port_mounts/persona-humanoit-anatomy/mhr-starter-vs-humanoit-body-board.png` | 1280×960 | 428,010 | `5e1d6ec4fb3979981a41e0c02ddb75baa54e320c0c3a4d122d1dd6e5e1bc39b0` |
| `port_mounts/persona-humanoit-anatomy/mhr-full-body-starter-clay.png` | 640×960 | 216,341 | `8969b7fd5dc4fcd155658c6ffb72de6474f3c097d30645f50e8bf3728fb206c3` |

Directory total **1,680,754 B / 6 files**. The two board images are left/right
pairs with no labels: the MC board is left = existing MC Tina body+face clay
baseline, right = Humanoit Lean; the MHR board is left = MHR Full Body Starter,
right = Humanoit Lean. The hip-detail crop is the flat-clay evidence for the
embedded cord/strap geometry. All are small enough for the 30 MB allowance.
The two local anatomy-tool renders are in
`port_mounts/persona-anatomy-review/` (872,804 B total).

## Matched-camera findings

### Humanoit Lean vs MC Tina

- Humanoit Lean is visibly **slimmer**: thresholded silhouette area is 82,098
  vs 87,366 pixels for the same-height MC baseline (−6.0%, luma-sum > 350/765
  on these two tiles; use as an illustrative screen-space check, not a body
  measurement). At matched-frame fractions the widest hip/upper-leg band is
  about 119 px vs 146 px and chest/shoulder bands are proportionally narrower.
  Humanoit's head is also narrower in the mask (56 vs 70 px at 10% height).
- The MC baseline's **grey head** is a separate unwelded face overlay above a
  beige body; the Humanoit body is one continuous tone and one closed surface.
  That visual seam on the left is not a lighting difference — it is the
  composite reference construction. Humanoit does not need a separate face
  patch to read as a full-body silhouette (its actual face quality is a
  separate matter).
- Lean shows more adult anatomical surface detail in clay: breasts/areolae,
  abdominal and navel relief, limb musculature, gluteal volumes and external
  genital surface. MC Tina's neutral body is smoother at the equivalent clay
  view. Petite's clay is smoother again (mannequin-like) — no detailed
  genital or nipple surface is visible.
- **The Lean body has a modeled thong/string loop around both hips and the
  crotch that is part of the single body mesh.** It is visible at constant
  clay albedo with no texture and no normal map; the source base-color atlas
  is otherwise a skin-only atlas. This is exactly the "painted-on clothing"
  failure mode the user identified, except it is stronger than paint: the
  geometry is baked into the body. The detail crop records it. It is not
  separable as another node/material and `nudeBones` was not used on this
  Humanoit export. A clean body must remove/repair those faces first.

### Petite body-only

- Head (hairless scalp, face, ears), torso, arms, hands, legs and feet with
  digits are all visible. The geometry is continuous and one closed welded
  surface: no cracks at UV seams. This makes it the **better topo/shape
  reference**, not a finished character: no detailed genital/nip surface
  relief in the untextured clay, and its T-pose prevents direct silhouette
  scoring against the A-pose MC baseline.
- It is also not a cheap production base: 108,820 triangles at its sole LOD,
  alongside hair/eyebrows/lashes/teeth/garments totaling 668k vertices. The
  high body-only density (56,742 vertices) is larger than the current
  MetaHuman body triangulation (60,816 tri) yet has no rig-bound morphology
  suite like MHR's 117 controls.

### MHR Starter vs Humanoit Lean (owned native vs detailed reference)

- Left MHR is a broad, male-presenting A-pose body with a smooth chest and
  groin, facial features, ears, hands and feet. The top-level clay render has
  no visible nipple/genital surface detail and no clothing. It reads as a
  clean full-body mannequin, not an anatomically detailed adult body.
- Right Humanoit Lean is female-presenting and much narrower (normalized arm
  span 0.8425 m vs MHR 1.2092 m at the same height; both include arms). It
  has the more detailed anatomical surface but also the baked strings and open
  topology. The MHR starter is a closed, clean, riggable owned baseline; it
  is not by itself the final anatomy layer.
- These two are different body types/identities, so the board is a shape and
  completeness comparison, not a gender-matched parity claim. No MHR body
  identity/head slider was applied; rest mesh only.

## Geometry and topology audit

Method: read glTF POSITION/NORMAL/TEXCOORD_0 and index accessors; weld by
rounding POSITION to 1e-6 m; count undirected triangle edges (boundary = one
adjacent face; non-manifold = more than two). A weld is not a game topology
validator, but it separates true holes from glTF's UV/normal vertex splits.
The full numeric log came from the new example and is reproducible with the
command above.

| body surface | source raw verts | triangles | welded positions | split copies | welded components | boundary edges | non-manifold edges | size (X×Y×Z, m) | pose |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Humanoit Petite `Fitted body` | 56,742 | 108,820 | 54,412 | 2,330 | 1 | **0** | **0** | 1.5470×1.6885×0.2787 | T |
| Humanoit Lean `skin and eyes` body | 12,885 | 22,176 | 11,078 | 1,807 | 1 | **264** | **132** | 0.5271×1.0000×0.1685 native | A-like |
| Humanoit Lean normalized | — | — | — | — | — | — | — | 0.8425×1.5983×0.2694 | A-like |
| MHR Full Body Starter | 19,455 | 36,874 | 18,439 | 1,016 | 1 | **0** | **0** | 1.3064×1.7268×0.3951 native | A-like |
| MHR Starter normalized | — | — | — | — | — | — | — | 1.2092×1.5983×0.3657 | A-like |
| MC Tina body LOD0 (DnaV28 dump) | 30,455 positions / 32,334 layout | 60,816 | not welded in this pass | layout split | — | — | — | reference bounds, body alone + face separate | A-like |

Notes:

- Petite's `glTF` index connectivity gives 19 UV/normal chart islands, but
  after positional welding it is **one closed 2-manifold-like shell**: 0
  boundary edges. UV seams therefore do not create physical cracks. UV range
  is valid (0.0014..0.9952, 0.0063..0.9927); one `Character surface` material
  with a 4096×2048 base-color/MR and a normal map, separate hair/teeth/eyes.
- Lean's raw index connectivity has 106 chart-like islands; after welding it
  is still one component, but 264 boundary edges and 132 non-manifold edges
  survive the weld. The boundary vertices cluster near the head (y≈0.90) and
  torso (y≈0.60) in source coordinates. That is a real cleanup requirement,
  not a seam-rounding artifact. The one-piece surface includes the hip cord.
- MHR is the cleanest *owned* surface in this table: 19,455 GLTF vertices
  (18,439 welded, 1,016 UV splits), one component, 0 boundary/0 non-manifold.
  Its 117 morph targets are named: 20 body, 20 head, 5 hand + 72 expression
  controls; 126-joint skin; one `Forearm flex` clip. The raw source receipt
  says 18,439 source vertices → 19,455 after UV split, 36,874 triangles.
- MetaHuman MC Tina is not directly comparable as one watertight mesh: its
  `body.dna` decoded to 30,455 positions / 32,334 layout vertices, 30,408
  quad faces → 60,816 triangles; the face/eyes are a separate skin/submesh
  overlaid at the neck. In the supplied baseline the face is grey clay on a
  beige body, showing that no welded neck exists in this assembly.
- UV/material seam result: both Humanoit bodies have one body material and
  UVs cover ~0..1; Petite's seam splits are benign and no holed seam remains.
  Lean's seams coincide with genuinely open/defective topology. Material
  names on Petite include separate `Cornea and iris`, `Eyebrows`, `Lashes`,
  `Enamel and gums`, `Fitted cards`, `Character surface`, plus jersey/
  waistband/binding/snaps/seams/sleeves/cuffs/hem for garments. The clothing
  and hair are independently named nodes, so Petite's body-only extraction is
  unambiguous. Lean's `skin and eyes` file has **one** mesh/material (the
  body and the embedded straps share one material).

## Current native/owned and reference assets (including new studies)

The following were read from their GLB JSON/accessors and receipts. Counts are
glTF primitive-entry vertices (attribute splits included) unless noted.

| asset | what exists | key numbers | implication |
| --- | --- | --- | --- |
| `Persona-Native-Starter/MHR Full Body Starter.glb` | owned full-body skinned mannequin, 1 mesh, 1 material, no textures in GLB; 126-joint skin, 117 named morphs, 1 clip `Forearm flex` | 19,455 verts / 36,874 tris; bounds 1.3064×1.7268×0.3951 m; closed topology above; source is MHR v1.2.2 (Apache-2.0, LICENSE-MHR present; receipt 18,439→19,455) | **best owned full-body topology/rig baseline**; not detailed adult anatomy; body/head/hand controls exist but no sex-specific anatomical layer |
| `Persona-Native-Starter/MHR Full Body Starter - Studio Shorts.glb` | MHR body + separate `Original studio training shorts` mesh, 3 primitives, 4,578 verts / 2,676 tris; shares same 126-joint skin and 117 morph names | body identical; shorts bounds 0.4233×0.3740×0.3265 m-ish source; one lower garment only | real separate garment workflow exists; no top/swimwear; `mhr-motion-studies.md` reports min sampled clearance 2.567 mm in squat and 4.926 mm in reach over 121 poses. Its document says shorts authorship/license needs a separate written receipt before shipping |
| `Persona-Tripo-Cast/Body Preset Study/Persona Body Preset Study.glb` | body-only static clay dataset, 1 mesh, 54,412 verts / 108,820 tris, no skin, no UV/normal attributes (POSITION only plus targets); **11** named body-preset morphs: Muscular, Heavyset, Fuller figure, Older full figure, Andreas build, Freckled build, Runway build, Muscular woman, Lean Athletic Woman, Bodybuilder Woman, Pregnant Woman | vertex count equals Petite's welded positions; 1 material, no images | body-shape blend study / reference for controls; **not** a dressed or riggable native base |
| `Persona-Blink-Study/Pregnant Woman - Eyelid Blink Study.glb` | 3 meshes: body 12,420/21,202; 2 eye meshes 1,625/3,072 each; 1 skin 88 joints; 6 morph names: body `Blink right`,`Blink left`; each eye four gaze; no clips | derived from Pregnant Woman; receipt says zero changed globe verts, restored source skins, different neutral render pixels =0, changed right/left lids 538/472 vertices; iris visible samples 373 open → 0 closed, visible eye texels 2495/2661→21/30 | real eyelid deformation proof, not new body anatomy; eyes stay on source lids; no explicit body anatomy layer |
| `Persona Rigged Cast Scene/characters/character-1-1.glb` | Lean Athletic: body12,885/22,176 + two eyes1,625/3,072; one 23-joint skin; 1 clip `Left forearm flex check`; 8 gaze morph entries total | byte-identical to one cast GLB per release-clearance ledger | usable local pose/cast fixture but **no body anatomy controls**; 23-joint rig is not the 342-joint MHR/MetaHuman body rig |
| `.../character-2-1.glb` | Bodybuilder: body12,853/22,325 + two eyes1,625/3,072; 23-joint skin; same one clip; 8 gaze morph entries | local reference | same limitation |
| `.../character-3-1.glb` | Pregnant: body12,420/21,202 + two eyes1,625/3,072; 88-joint skin; no animation | local reference | same limitation |
| `Andreas Native Head Study/Andreas editable head.glb` | despite the name, **3 meshes include full body `Andreas fitted surface` 56,742/108,820, 342-joint skin, plus two 770-vertex eye studies**; 4 morph names: Jaw width wider/narrower, Nose width wider/narrower | bounds up to 1.7806 m; endpoints max jaw delta 4.687 mm, nose 2.737 mm; held-out max error 0.000239 mm; no images/UV maps (2 materials, 0 images) | full-body topology reference close to Petite; editable face shape proof; not anatomically detailed surface and not a new rigged production character beyond that |
| `.../Andreas native rest.glb` | same geometry, 0 morphs | rest snapshot | no new capability |
| `Persona-Recipe-Study/Andreas - Body Face and Waves.humanoit` | editable recipe archive; recipe body shoulder −6, waist +12; face jawWidth 18, noseWidth −12; neck fit; hair length118/density8100/waves; no updated GLB in this folder | upstream geometry receipt: 42,307 body vertices moved, max 14.255 mm; 273 joints moved, 10.634 mm; 6,676 head moved, 1.346 mm; 480 fixed roots / 480 tips | proves editable body/face controller changes are possible in an archive, but is not a new native anatomical base; no new full-body output GLB delivered |
| `metahuman/MC Tina - Persona Authored Import/MC Tina - Authored Body and Face.glb` | 2 meshes: body 32,334 verts/60,816 tris; Head (5 prim tiers) 30,993/60,002; 2 skins 342 body /870 head; 2 animations `Persona forearm check`,`Persona neck check`; 30 primitive morph slots under 6 head target names; no material/image slots | output from authored DCC import | reference assembly; still separate Head and body; no garment/anatomy completeness; not one welded surface |
| other MC Tina projects: Skin Preview / Skin Scene / Performance Scene / Groom Attachment | additional project/scene/material/groom binding receipts and a skin GLB; not new body topology | skin preview GLB 11,230,744 B (2 meshes,2 skins,870 max joints,2 clips,30 target entries); material receipt binds only base color for head/body; performance takes are 3-sample and 72-sample GDM replays | document/scene/material evidence, **not** new anatomical geometry; no need to count them again as separate body bases |

### Halloween DCC body geometry is accessible — via the DCC importer, not the v2.8-only reader

The strict `foreplay-persona::dna_v28::DnaV28Document::parse` helper rejected
`/Users/xmacbookm5/Projects/persona/metahuman/Halloween/DCC/body.dna` with
“unsupported DNA file version 2.5; expected 2.8.” The **existing public DCC
importer path does decode it**: run `import_metahuman_dcc` on the `DCC` folder
wrote a temporary 10,415,240 B GLB and reported:

- 8 head LODs, 4 body LODs; 870 head joints, 342 body joints; two body-pose
  clips (`Persona forearm check`, `Persona neck check`); six face-control
  names; `assembly_warning:null`.
- LOD0 meshes: head 24,408 verts / 48,004 tris; teeth 4,595 / 8,350; eyeLeft
  and eyeRight 802 / 1,536 each; cartilage 386 / 576; **body 32,334 / 60,816**.
  Omitted shader-only meshes: saliva, eyeshell, eyelashes, eyeEdge.
- From the temporary GLB's accessors: body bounds about
  `(-0.5042,-0.0019,-0.1031)..(0.5041,1.3830,0.2657)` and Head bounds
  `(-0.1582,1.3088,-0.0880)..(0.1582,1.6841,0.1391)`; overall top ≈1.684 m,
  i.e. the normal adult build is shorter than the MC Tina body+face union
  used for the clay baseline. No Halloween clay board was rendered here.

The temp GLB and importer output were under `/tmp` and are not deliverables.
This establishes that a second MetaHuman reference is geometrically
accessible; rendering it at the matched camera is a straightforward next
image check, and is not a licence to distribute the DCC export.

Other body-study references in the source folders include fuller, muscular,
pregnant and male cast GLBs; the `humanoit-superpersona-review.md` table
lists all 26. For this pass the body-specific conclusions above rest on the
asset-files named in the table, not on thumbnails.

### "Anatomically complete" checklist

| feature | Petite | Lean Athletic | MHR Starter | MC Tina reference |
| --- | --- | --- | --- | --- |
| head + face surface in same body mesh | yes | yes | yes | no — separate face overlay |
| torso, arms, hands/digits | yes | yes | yes | yes |
| legs, feet/toes | yes | yes | yes | yes |
| breast form | yes | yes + more surface detail | yes broad form (male) | yes |
| nipple/areola* | no relief visible | yes | no relief visible | smooth in clay |
| external genital surface* | no detail visible | yes, plus attached string geometry | no detail visible | smooth in clay |
| body hair/groom | separate grayscale hair cards | absent | absent | separate groom assets |
| deform rig / controls | 342-joint skin; no body morphs | 23 joints / 8 gaze morphs in rigged variant (not anatomical controls) | 126 joints / 117 morphs | 342 body /870 head; separate; DCC etc. |
| closed, clean topology | yes | no (boundary/nonmanifold) | yes | not one welded mesh; open neck overlay |

\* Based on untextured constant-albedo clay because the review focuses on
geometry. The textures also show adult anatomical detail; geometry, not painted
texture alone, is what counts for the outfit requirements.

**What is missing for our native target:** an owned body that combines (a)
closed topology, (b) robust rig and meaningful body-shape/control suite, (c)
anatomical detail layer or sculpt with usable deformation, (d) no embedded
garment geometry, and (e) a real garment/outfit pipeline. Current pieces are
spread across MHR (a,b, no c/d/e), Humanoit Petite (shape reference but static
T-pose, high poly), Lean (c partly but defective a and baked clothing), and
separate tools (rich local anatomy patches with unclear licensing and no
integration). This is a **Partial / Missing**, not "anatomy complete".

## Rosebud anatomy geometry study (reference only)

Read the recipe catalogue
`/Users/xmacbookm5/Projects/j3games/rosebud/scripts/new-characters.json`
(214 cast entries; counts below were computed from it), the three named scripts
(`character-donor-attachment.py`, `character-anatomy-shape.py`,
`autorig-character.py`), and the actual published GLBs under
`/Users/xmacbookm5/Projects/_publish/rosebud-optimized/staging/chars/`.
`rosebud-private` did not contain another per-character GLB tree in this
snapshot (only animation GLBs/encrypted backup); all numbers here are from the
public optimized staging cast. No files were copied.

### Recipe coverage

- `anatomyDonor`: **5** entries — `regenerator`, `katakan`, `darth_vader`,
  `jarjar`, `darth_jarjar` (four use `troll`; Vader uses `eliot`).
- `anatomyShape`: **2** entries — `darth_vader` and `darth_jarjar`, both
  pointing at `DIOs-ZA_HORSE_WRYYYYYper_v1.0.blend`, object
  `DIO’s-ZA_HORSE_WRYYYYYper`, lengths 0.42 m and 0.40 m.
- `nudeBones`: **7** entries — `mario`, `luigi`, `wario`, `rick`, `yoshi`,
  `selena`, `felix`. Their regexes differ: Mario/Luigi/Wario use
  `DEF-(Penis|Balls)|shaftRoot|shaftN`; Felix uses a 29-name glans/foreskin/
  urethra/anus chain; `selena` is separate; etc.
- `nudePieces`: 5 entries (`mario`, `luigi`, `wario`, `yoshi`, `mother_ultra`).
  The converter uses `nudeBones` to split faces dominated by those anatomy
  groups into `nudeonly_<mesh>` objects so they can be hidden when clothed.

### Representative actual GLBs

| cast | file / total | body-related actual geometry | skin joints / anatomy chain | anatomy weighting / controls |
| --- | --- | --- | --- | --- |
| `troll` (donor) | 1,372,060 B; 2 meshes, 167 nodes | `TrollM` 17,672 vertices / 32,368 tris across 3 primitives + `TrollM_Geo_Hair02` 1,671/2,872. Main primitive vertices are 11,336 / 5,887 / 450 across materials. **Genitals are embedded in `TrollM`, not a separate `nudeonly_` object.** | 164-joint skin; 9 anatomy joints: `TrollMale_Bn_TesticleL/R`, `TrollMale_Bn_Shaft1..7` | 1,621 vertices in one 5,886-vertex `TrollM` primitive have anatomy weight >0.05 (max1.0); names integrated with body. No separate low-res patch count. |
| `mario` | 3,206,132 B; 7 meshes, 159 nodes | `Body` 19,451 / 37,034 (contains 1,021 anatomy-weighted verts); **`nudeonly_penis` 5,301 / 10,236**; outfit gloves/overalls/shoes, hair, hat | 151-joint skin; 9 anatomy joints `DEF-Balls{,L,R}`, `shaftRoot`, `shaft1..5` | 5,207 of 5,301 penis verts weighted >0.05 (max1.0), max weight to `shaft5`; body also has 1,021 weighted verts. `shaftSkinned:0` in report means the converter added zero **new** weights, not unrigged: weights are present. |
| `wario` | 2,993,032 B; 7 meshes, 161 nodes | `Body` 19,178 / 36,682 (2,243 anatomy-weighted verts); **`nudeonly_penis` 5,301 / 10,236** | 152-joint skin; same 9 names | 5,207/5,301 penis verts weighted; same shared generator mesh and chains as Mario |
| `luigi` | 3,394,320 B; 8 meshes, 136 nodes | **`nudeonly_luigi` 4,805 / 9,155** (separate nude patch, 3 morphs); `nudeonly_pubes` 546/1,040; `nudeonly_pubes2` 209/334; main `Luigi` 18,958 /34,886 | 127-joint skin; 8 anatomy joints `DEF-Balls{,L,R}`, `shaftRoot`, `shaft1..4` | 4,792/4,805 `nudeonly_luigi` verts weighted >0.05 (max1.0), top joints `shaft4`, `shaftRoot`, `shaft3`, `DEF-Balls.L/R`; also 74/120 anatomy-weighted in one material sub-primitive of main `Luigi` |
| `darth_vader` | 4,636,784 B; 10 meshes, 212 nodes | after donor/shape: **`identity_darth_vader_donor_attachment` 8,439 / 13,400** (one primitive) plus armored body components (largest `Object_301`16,417 /28,642; other armor segments) | 200-joint skin; 8 anatomy joints `shaftRoot`, `shaft1..7` | all 8,439 attachment verts weighted >0.05 (max1.0). Report: donor source crop1,261 verts, scale129.347; shaped source6,735 verts, scale51.451, length0.42 m. This is a reshaped adult-toy sculpt, not standard anatomy. |
| `felix` | 6,317,300 B; 12 meshes,179 nodes | full body 21,707/39,930; **`nudeonly_felix_richter_body` 7,888 /14,208 across 3 prims**; plus hair/brows/eyes/tear/teeth/outfits | 166-joint skin; **29 anatomy joints** `anus_01/02`, `scrotum`, `l_testicle`,`r_testicle`, `testicleCrease`, `shaftFold`, `shaft_01..10`, `foreskin_01..09`, `glans`, `glans_tip`, `urethra` | 4,753+2,308+827=7,888 anatomy-weighted verts in the three primitives (max1.0); body mesh also 518 anatomy-weighted verts in an anus/rectum region, 5 low-weight (max.084). Richest local chain. |

All six are **rigidly bound via skin weights to the same GLB's skeleton**
(JOINTS_0/WEIGHTS_0 present on anatomy objects; >0 threshold counts above).
No body-shape anatomy `anatomyShape` was authored for Mario/Luigi/Wario:
they use the donor/rigify chains. The report field `shaftSkinned:0` on these
characters is from `rig_shaft()` (`convert-character.py`), which returns the
number of vertices it had to auto-weight; zero means it skipped them because
existing weights already covered the chain, **not** that they are unbound.

### What the donor and shape scripts do

- `anatomyDonor`: imports the donor GLB, finds mesh vertices with >5% weight
  to donor anatomy bones, deletes the rest, copies that surface alone under
  `identity_<character>_donor_attachment`, fits it by a hip/neck-based
  rotation+uniform scale, adds the donor chain to the target armature, remaps
  donor weights to `shaftRoot/shaftN/…` and `hip`, and attaches an Armature
  modifier. It explicitly does not replace the target body, clothes or UVs.
- `anatomyShape`: loads a separate sculpt (toy) from another blend, keeps
  Subsurf, deletes the base below `baseCut`, rescales it along the longest
  axis to the requested `length`, lays it along the donor shaft chain, rewrites
  the chain bone head/tail positions, and assigns weights by longitudinal
  position: base/sheath → root, then linear blending along `shaft1..N`.
  There is no physics simulation; `anatomyShape.length`, `baseCut`, `sheath`,
  `sink` are static parameters used when re-cooking. `autorig-character.py`
  is the generic humanoid rig builder (not anatomy-specific).
- `nudeBones`: splits faces whose highest-weight bone >0.3 matches the regex
  into `nudeonly_*`; that is a clothing-overlap control, not anatomical
  deformation. This is directly relevant to our “no painted-on/baked anatomy
  must not poke through clothing” problem.

### Could Rosebud inform the anatomical layer design?

**Yes as design evidence, not as a licensed source.** Useful patterns:
- a separate semantic anatomy object per body, hidden when clothed;
- a short local chain (Mario/Wario 9 joints, Felix 29) with explicit semantic
  names rather than one whole-body skeleton;
- donor attachment fitted uniformly with pelvis-neck scale, plus a radical
  `anatomyShape` parameterization (length/sheath) along a re-spaced chain;
- explicit toggling of anatomy geometry from `nudeBones` to avoid garments
  clipping.

Caution: the representative surfaces are mostly 4.8k–8.4k vertices (not
sub-vertex micro detail); the chains/weights vary by cast, some anatomy is
baked into the body mesh (troll), and some reuse the same generator patch
(Mario/Wario). There is no shared normal/UV/deformation contract and no female
representative inspected here with a comparable patch. **License/provenance
is not independently established:** Rosebud's own `ASSETS.md` says source
creator/licence paperwork was not independently verified, says `CREDITS.md`
does not exist and is required before distribution, and lists many loose/no-
licence assets. The top-level README says private-use only. Do not ship or
import these assets as cleared; use the numbers and architecture as reference
for an independently authored layer.

## SmutBase reference listings and access limits (research only)

Public search-index results for the two named references:

- **“Rigged Vulva and Anus”** — listing
  <https://smutba.se/project/a3f502c0-9faa-4a1d-b71d-fd6c2f5c2558/>.
  Snippet: simple model, “fairly complex rig”, avoided shapekeys in favour of
  a rig, two main driver bones for simple open/close; file `V_and_A_V1.blend`,
  7.11 MB, created 2025-09-29; the creator writes: “Feel free to reference,
  retopo, re-rig, and use whatever parts are helpful for your own models, I
  don't mind if it's used for monetized models. Just credit me for the base”.
  This is an informal creator statement, not an SPDX license or an audited
  consent record; page metadata/author is not visible in the snippet.
- **“Auto-Dick Penis Cock Rigging Tool”** — listing
  <https://smutba.se/project/f7c22e2a-06bb-410f-9bc2-93e7fb073b8c/>.
  Search-index snippet: easy penis auto-rigger, append `penis_rig_v2.py` and
  the `shapes` collection, select the penis bone chain, run; “Number of bones
  is unlimited”; v2.2, file `penis_simple_v2.2.blend`, 55.07 MB, created
  2025-04-10; “Please give credit if you are going to use the included dick
  model!” No explicit redistribution/SPDX license is shown in the returned
  snippet.
- **Access barrier:** direct `web_fetch` of both project URLs returned HTTP
  200 **Anubis proof-of-work bot challenge** (Anubis v1.28.2), not the listing:
  “Making sure you're not a bot! / Loading… / Proof of Work”. A normal browser
  would have to run JavaScript and solve the challenge. We did not bypass,
  download, or create an account. Listing metadata above therefore comes from
  indexed snippets, not from loaded pages; dates/availability may drift (some
  collection snippets even say “Deleted by uploader”).
- **Use decision:** both are reference-only for us. The vulva listing’s
  credit+money-use sentence is useful evidence of intent, but there is no
  shipping-grade, signed permission or complete terms; the Auto-Dick listing
  lacks an explicit license in the snippet, and the scripts/asset include
  third-party work (“Alyx_penis” material). Treat as all-rights-reserved /
  unclear. No download or import; do not redistribute. Our clean-room layer
  can use the general ideas (small semantic control sets, local rig, separate
  visibility, staged shape states) without copying their topology, weights,
  scripts, names, or meshes.

## What to test next: clothing coverage and silhouette

These are concrete next gates; none is claimed passed.

1. **Body sanitization before any outfit test.**
   - On Lean: remove the modeled hip/crotch string loop, repair open boundary
     edges and non-manifold edges to boundary 0 / non-manifold 0, then
     re-audit at 1e-6 m weld. Do not just hide it by texture or normal mask.
   - On Petite: use `Fitted body` only for body geometry tests; add a pose
     retarget/rig test before comparing it to A-pose baselines. MHR Starter
     is already clean but must remain deformable through its 117 controls
     after our anatomical layer is added.
2. **Bathing-suit top and bottom as separate mesh shells.**
   - Author both as separate skinned/cloth objects, never as an albedo or
     normal-map print. Require explicit front and back panels, shoulder
     straps/top band, side seams, leg/brief openings and a hem; no caped or
     floating single front panel.
   - Tests: neutral + shoulder flexion/abduction, torso bend/twist, squat,
     seated pose; at least front/back/side/3/4 views. Check body penetration
     (signed distance >0 at sampled garment vertices; report minimum
     clearance, not just visual overlap), cloth self-intersection, and that
     the body never shows through the intended cover regions.
   - Treat MHR's separate shorts/125-pose clearance workflow and Lean's
     bakes as inputs to the design, not finished swimwear.
3. **No painted-on clothing gate.**
   - Render the candidate body with **flat constant albedo and no texture/
     normal map** at the same height/camera. If a strap, hem or garment shape
     is still visible, it is baked geometry → fail for a nude body base
     (Lean currently fails on its hip/crotch strings).
   - Separately classify the base-color atlas: skin-only texels are allowed;
     opaque swimsuit color blocks are not. Check separate wardrobe objects and
     `nudeonly`/visibility toggles hidden under clothes.
   - Test the fitted outfit under arm raise/squat to catch body poking through
     an overlay — no paint-only fallback.
4. **Body silhouette / proportions gate.**
   - Use fixed-camera, height-normalized tiles like the board here at front,
     profile, back and 3/4; record silhouette mask IoU, area, head width,
     shoulder/chest, waist, hip and thigh widths, and arm-span ratio.
   - Current proof values: same-height Lean vs MC Tina silhouette area
     82,098 vs 87,366 pixels (−6.0%) and chest/hip bands ~15–20% narrower;
     normalized arm-span Lean 0.8425 m vs MHR 1.2092 m (different builds);
     Petite is T-pose so only qualitative until retargeted. These are flags
     to investigate, not pass thresholds. Do not mix different scales.
   - Add a topology identifier gate: raw vertices, welded vertices, triangle
     count, boundary/non-manifold counts, UV ranges, and body material names
     must be recorded per candidate.
5. **Material/UV seam gate.**
   - Use the body material atlas (no garment paint) with a numbered checker
     at 4K and 2K; inspect UV seams at head/neck, crotch/hip, hand/foot for
     stretching/bleed. Petite at least has intact topology across its seams;
     Lean needs repair before seam painting. Keep material channels separate
     and record whether only the body material uses the area.
6. **Anatomy layer acceptance.**
   - If using standalone tools as reference, require our clean-room layer to
     have its own concise control interface (open/retract/pucker or
     foreskin/urethra/hardness), explicit visibility toggle and safe
     attachment to body/clothing; verify deformation at rest/neutral and
     extreme states, before any intimate/closeup claim. Do not borrow the
     165-bone helper rig wholesale; see [the tool audit](anatomy-reference-tools.md).

## Bottom line for acceptance

The review leaves the programme **Partial/Missing**, not closed: we can now
show what is present in clay and measure the topology, but there is no owned
anatomically complete full-body native base and no actual bathing-suit top/
bottom test yet. MHR is the best base to extend; Petite is the best reference
for body-shape topology; Lean supplies detail but must lose its baked strings
and fix open topology first; Rosebud and the local anatomy tools are design
evidence only until licensing is recorded. None of those assets is approved
for shipping.
