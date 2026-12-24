# MC Tina `.mhpkg` matched-camera clay visual board

Use the [assembled native preview handoff](tina-full-body-preview-handoff.md) for Tina's fitted wardrobe, authored eye bakes, and bound scalp groom. The boards here isolate individual inputs from the package. The Round 9 garment-material diagnostic writes a separate set of filenames so the Round 8 comparisons stay available.

Matched-camera clay, pose, textured clay-shaded, neutral full-character
assembly, textured full-character diagnostic, heuristic garment-seating
v1/v2, MessyWavy follower-hair boards (portrait plus all-68,005 full-body) and
a UE-default-light/camera parity comparison built directly from the decoded MC
Tina DNA 2.8 geometry. The Rust example parses the DNA
with `DnaV28Document::parse`, reads the decoded `geom` mesh arrays, and renders
through the same fixed portrait camera path as the Persona face-library board.
No external OpenRigLogic C++ exporter or OBJ intermediate is involved.

> **Round 8 correction (current; supersedes the hair heuristics below).** The
> `-0.1382 m` MessyWavy seat shift, radial root normals, synthetic
> `0.9 -> 0.3 mm` width taper and `tint = Vec3::ONE` / default hair colour are
> **retracted** historical results. The source-driven corrected hair boards
> are in [round8-corrected/](../../port_mounts/persona-mc-tina-visual-board/round8-corrected/)
> (details at the end of this document); old files were preserved untouched.

> **Round 9 correction (current; supersedes all full-body cloth placement, cloth
> UV and garment-colour claims below).** The Round 8 textured full-body board
> (`round8-corrected/mc-tina-full-body-textured-board.png`, SHA-256
> `50f0455fcfa1ca25b6e3338d06f9a77388950578224e1ad03616afff44783702`) and every
> earlier full-body board are **retracted as a statement of garment placement
> and look**: the standalone ChaosClothAsset garments were converted with the
> groom-guide basis, which yaws both garments 90 degrees around the body, their
> UVs were filled with zero, and the garment albedo was a flat diagnostic tint
> rather than the authored material slot. Round 9 corrects the cloth basis to
> `(-x, z, y) * 0.01 m`, loads the source UV0 set and binds the Creator GLB
> garment slots. Re-rendered boards, manifest and run log are in
> [round9-garment-material/](../../port_mounts/persona-mc-tina-visual-board/round9-garment-material/);
> see the Round 9 section at the end of this document. The round 8 board files
> were not overwritten.

## Board

![MC Tina matched-camera clay board](../../port_mounts/persona-mc-tina-visual-board/mc-tina-clay-board.png)

The ignored board directory is `port_mounts/persona-mc-tina-visual-board/`.
Before the Round 8 correction its PNG suite was 28,436,185 bytes total (largest
PNG 1,401,601 bytes); the source-driven corrected selection is now in the
`round8-corrected/` subdirectory (about 18 MB including comparison composites)
and the old files remain at the original paths. The 1280x1280 neutral/library
board is a 2x2 grid of 640x640 RGBA tiles:

| | left | right |
| --- | --- | --- |
| top | MC Tina DNA 2.8 LOD0 head | MC Tina DNA 2.8 LOD0 head + teeth + eyeLeft + eyeRight |
| bottom | Persona library Dario neutral clay | Persona library Ellis neutral clay |

Also saved in that directory:

- `mc-tina-lod0-head.png`
- `mc-tina-lod0-head-teeth-eyes.png` (reference-comparable subset)
- `mc-tina-lod0-all-parts.png` (all nine LOD0 face meshes; diagnostic only)
- `library-dario-neutral.png`
- `library-ellis-neutral.png`

Board SHA-256:
`1f848e5c1b45b852fadd6aac91e84398d8d7042619be42adc9837035d506318d`.

Input: `port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna`, SHA-256
`a57db121564c8d7b2739f664b8dd77ddc22c87ed98b3ee964a309e521eea2fed` (the
independently extracted face stream from the first study). The body stream was
not used in this face board.

## Posed clay board

![MC Tina posed clay board](../../port_mounts/persona-mc-tina-visual-board/mc-tina-posed-clay-board.png)

The same example also renders a 1280x1280 2x2 **posed** board of the same
640x640 camera/lights/clay, using the clean-room DNA evaluator and LBS bridge
(`DnaV28Evaluator::new` -> `evaluate_lod(&raw, 0)` -> `skin_dna_v28(&document,
Some(&evaluation), 0)`):

| | left | right |
| --- | --- | --- |
| top | neutral | blink |
| bottom | smile | jaw-open |

Per-pose tiles saved beside it: `mc-tina-pose-neutral.png`,
`mc-tina-pose-blink.png`, `mc-tina-pose-smile.png`, and
`mc-tina-pose-jaw-open.png`. Board SHA-256:
`0492736e9401b3009a6702a3b82ae9ca47b755861c9cfc4c3a39491ddba2bc83` (824,862
bytes).

Every pose uses the exact raw-control suffix logic from
`scripts/persona_riglogic_mesh.cpp` and
`foreplay-persona/examples/skin_dna_v28.rs` (not an approximation):

| pose | raw controls set (suffix match) | control values |
| --- | --- | --- |
| neutral | none | all 0 |
| blink | `.eyeBlinkL`, `.eyeBlinkR` | 1.0, 1.0 |
| smile | `.mouthCornerPullL`, `.mouthCornerPullR`, `.jawOpen` | 0.82, 0.76, 0.16 |
| jaw-open | `.jawOpen` | 0.77 |

The evaluator runs on all 9 LOD0 meshes; the rendered subset remains
head + teeth + eyeLeft + eyeRight (30,607 layout vertices, 59,426 triangles per
pose). The skinning output is in native DNA centimetres, so the same
`(-0.01*x, 0.01*y+0.131, 0.01*z+0.024)` conversion and reversed winding are
applied. The existing neutral geometry/library board and its files are
preserved unchanged.

Pose geometry counts (all 9 LOD0 meshes; 33,845 positions in every pose; moved
means displacement from the raw DNA positions above 1e-4 cm):

| pose | active raw controls | joint_outputs nonzero | moved / 33,845 | max displacement | moved head / teeth / eyes / other |
| --- | ---: | ---: | ---: | ---: | --- |
| neutral | 0 | 0 | 0 | 0.0000 cm | 0 / 0 / 0 / 0 |
| blink | 2 | 1,142 | 12,519 | 1.5303 cm | 7,629 / 0 / 1,540 / 3,350 |
| smile | 3 | 3,505 | 22,788 | 1.3918 cm | 19,969 / 2,417 / 0 / 402 |
| jaw-open | 1 | 3,120 | 23,307 | 2.4564 cm | 20,499 / 2,417 / 0 / 391 |

Group totals are head 24,049, teeth 4,246, eyes 1,540 (both globes) and other
4,010 (saliva, eyeshell, eyelashes, eyeEdge, cartilage). Neutral evaluator
output moves zero vertices, so the skinned neutral equals the bind geometry.
Blink moves all eye vertices and closes the lids; smile moves the mouth corners
plus 0.16 jaw-open and exposes the upper teeth; jaw-open moves the lower head
and 2,417 teeth vertices (upper arch stays put), with the mouth interior
showing a dark cavity and both clay tooth surfaces inside the opening. No
detached mesh or teeth clipping through the lips/face is visible in the
640-pixel tiles. The clay has one opaque material, so dental occlusion and
saliva/eye refraction are not represented.

## Textured clay-shaded preview

![MC Tina textured clay-shaded board](../../port_mounts/persona-mc-tina-visual-board/mc-tina-textured-board.png)

The same example also renders a 1280x1280 textured/clay board at 640x640 per
tile: top-left neutral clay, top-right neutral textured, bottom-left jaw-open
clay, bottom-right jaw-open textured. The textured tiles are also saved
individually as `mc-tina-textured-neutral.png` (309,158 bytes) and
`mc-tina-textured-jaw-open.png` (311,182 bytes). Board SHA-256:
`4da1af08882a5d292ac37047ed8cda55d13004f88efedf878061e6c51cf8b061`
(1,034,255 bytes).

The two authored face-override texture PNGs are loaded with the `image` crate
and used at their source 4096x4096 RGBA8 size:

| role | input | SHA-256 |
| --- | --- | --- |
| base color (sRGB) | `port_mounts/persona-mc-tina-texture-pixels/persona-mc-tina-source-Head.png` | `cd75245f590a7d7c1849de563fc36f7fbaca5547a15c7fb2a1a1f5542304d2e9` |
| normal (linear) | `port_mounts/persona-mc-tina-texture-pixels/persona-mc-tina-source-2__5a7ff111.png` | `8615be1fa246c77acce0d69b42d75c193b60ef8ce62bc46b18533bc7a9cb4ae0` |

Sampling and material choices:

- **UVs:** the real per-layout `texture_coordinates[layout.texture_coordinate_index]`.
  DNA UVs are bottom-left-origin, so the example passes
  `(u, 1 - raw_v)` to match the top-left-origin UVs `PersonaMeshInput` expects
  (the same conversion the OBJ/GLB exporter uses). The rendered face texture
  aligns (lips, brow, nostrils and eye regions land correctly); a raw V would
  map it vertically inverted.
- **Normals:** neutral uses the authored `normals[layout.normal_index]`; the
  jaw-open tile uses the LBS re-skinned `DnaV28SkinnedMesh.normals` in
  layout order. Both are X-reflected to match the mirrored mesh and
  normalized before upload.
- **Green convention:** `PersonaMeshInput::normal_rgba` is documented as a
  linear OpenGL (+Y up) tangent-space normal map; the shader compensates for
  the top-left V by negating map Y. The source is an Unreal `TC_NORMALMAP`
  with `flip_green_channel: false` (DirectX green-down). The example renders
  both conventions for the neutral tile into
  `mc-tina-textured-green-check.png` (left = source green, right = inverted
  green; 618,206 bytes). The inverted-green tile is selected
  (`FLIP_HEAD_NORMAL_GREEN = true`, `g' = 255 - g`, alpha unchanged): the
  source-green tile reads with inverted fine relief around the nose, eyelids
  and cheeks relative to the clay geometry lighting, while the inverted tile
  continues the key-light direction. The two tiles differ subtly (mean
  0.60/255 per channel, max 22.7 on the 640px tile).
- **Albedo/lighting:** the PNG's sRGB RGBA8 bytes go to the renderer's
  `Rgba8UnormSrgb` albedo texture. The `SkinComplexionParams` and fixed camera
  are the same as `render_comparison_clay` (melanin 0.24, scatter radius
  0.06, no oil/freckles); with an albedo texture the shader treats 0.24 as
  the neutral baseline, so the texture is not melanin-tinted.
- **SRMF:** no verified MC Tina face SRMF exists. The textured head and the
  rest submesh use the constant clay SRMF `[112, 184, 255, 0]` (R specular
  0.439, G roughness 0.722, B cavity 1.0, A flush 0). This is a placeholder,
  not an authored mask.
- **Teeth/eyes:** still simple clay — constant clay albedo
  `[156, 158, 162, 255]`, computed geometry normals, no normal map, the same
  constant SRMF. There are no iris/sclera or tooth textures.
- **Pipeline:** the textured head submesh carries `albedo_rgba`,
  `normal_rgba` (4096x4096) and the constant SRMF through `PersonaMeshInput`;
  the teeth/eyes submesh is the plain clay one. Both go through
  `render_persona_comparison_rgba` with the same fixed bounds/FOV/yaw/pitch
  and lights as the clay boards.

Rendered tile results: neutral textured 640x640 RGBA, 99.9% lit pixels, mean
RGB 66.2; jaw-open textured 640x640 RGBA, 99.9% lit, mean RGB 65.9. The tiles
are non-empty and non-black, and show the authored warm skin albedo, lip
colour and normal-mapped pore/crease detail; the jaw-open tile preserves that
mapping through the LBS deformation while the cavity stays dark and the
untextured teeth/eye globes remain grey clay. The jaw-open lips texture is
stretched naturally by the pose; no detached geometry or visible UV seam is
apparent at 640 px.

What is faithful and what is not in this textured preview:

- Faithful: decoded DNA geometry, topology, layout UVs and normals; the two
  authored 4K texture byte contents; same fixed camera, lights and 640px tile;
  LBS pose for jaw-open; empirically checked inverted-green convention.
- Not faithful / not claimed: constant placeholder SRMF (no authored spec,
  roughness, cavity, flush or scatter map); albedo/normal only on the head —
  no eye, teeth, eyelash, tongue/saliva, eye-shell or cartilage textures;
  no material separation between skin, eyes and teeth beyond the clay
  constants; no iris/sclera, cornea refraction, subsurface scattering map,
  groom/hair, eyebrows or other appearance; no body; only LOD0 and the
  four-mesh subset above. This is a textured clay-shaded preview, not MC
  Tina's final Unreal Engine appearance or a `.mhpkg` direct-render claim.

## Groom-guide hair preview

> **Superseded by Round 8 correction.** The hair settings and images in this section are historical (see the correction notice at the top and the Round 8 section at the end). The files remain as records; use `round8-corrected/` for current source-driven hair.

![MC Tina groom-guide board](../../port_mounts/persona-mc-tina-visual-board/mc-tina-groom-board.png)

The same example renders a 1280x1280 2x2 clay-vs-hair board at 640x640 per
tile: top-left neutral clay, top-right neutral clay + all 3,380 guide strands,
bottom-left jaw-open clay, bottom-right jaw-open clay + the same guide strands.
Board SHA-256:
`29cd2dbea7aec4f58d89089ff47fd998630744eed540d110eaead353c49ab685`
(1,371,541 bytes). Per-tile hair images are `mc-tina-groom-neutral.png`
(480,919 bytes, mean RGB 80.2, 94.6% lit) and `mc-tina-groom-jaw-open.png`
(480,405 bytes, mean RGB 79.8, 94.6% lit). The prior boards and tiles keep
their earlier hashes.

### Guide input and HairStrand construction

- Inputs: `port_mounts/persona-mc-tina-groom-cpp-strand-manifest.json`, the
  strand metadata `persona-mc-tina-groom-cpp-strand-meta.bin`, and the
  guide-only bundle `persona-mc-tina-groom-cpp-guides.bin` (99,181 float32
  xyz points, 1,190,172 bytes). The full 137,704,536-byte strand-vertices
  file was not needed because the manifest documents the guide-only subset as
  exactly the `guide_flag == 1` vertices in the same order.
- The loader filters metadata records with `guide_flag == 1`, takes
  `vertex_count` vertices per guide, and verifies per-groom counts against the
  manifest: Updo 1,087 guides / 54,911 vertices; HighPonytail 1,578 / 34,991;
  MessyWavy 715 / 9,279. Totals: **3,380 guide strands / 99,181 guide
  vertices** (within the `HeroLod0 max_hair_strands = 32,768` budget).
- Each `HairStrand` has `root_pos = points[0]`, `control_points =
  points[1..]` in root-to-tip order, `root_normal` as the outward direction
  from the head mesh AABB center to the root, and `tint = Vec3::ONE`.
  Per-point widths taper linearly from radius 0.00090 m at the root to
  0.00030 m at the tip; the hero pass clamps to `hero_strand_radii_m =
  [0.00020, 0.00120]`. The renderer receives them through
  `dispatch.with_hero_strands(strands, None)` (it generates its default hair
  voxel volume) and Catmull-Rom-subdivides twice per segment.
- Hair appearance uses the Persona default because the look JSON contains no
  hair color field: `with_hair_appearance([0.38, 0.25, 0.18], 0.83, 0.24)`
  (warm dark brown, melanin 0.83, redness 0.24). The lookup's selected hair
  item is `WI_Hair_F_Ponytail_MessyWavy_01` (recorded under the `Peachfuzz`
  slot), but no authored color was found.

### UE -> DNA -> Persona coordinate mapping and root alignment

The face conversion already in the example is

```text
persona = (-0.01 * dna.x, 0.01 * dna.y + 0.131, 0.01 * dna.z + 0.024)
```

with DNA axes `left, up, front`. UE is `X forward, Y right, Z up`, so the
axis-consistent substitution is UE `x -> dna.z`, UE `y -> -dna.x` (right is
negative DNA-left), UE `z -> dna.y` (up). That produces the candidate mapping

```text
persona = (0.01 * ue.y, 0.01 * ue.z + 0.131, 0.01 * ue.x + 0.024)
```

and it is what the example uses. It was checked against the decoded head top
(Y = 1.7284 m) and the actual root bounds, not accepted blind:

| groom | guide strands | root Y range (Persona m) | roots above head top |
| --- | ---: | --- | ---: |
| `Hair_M_UpdoDutchBraid` | 1,087 | 1.5078 .. 1.7279 | 0 / 1,087 |
| `Hair_L_HighPonytail` | 1,578 | 1.5476 .. 1.7284 | 0 / 1,578 |
| `G_Hair_F_Ponytail_MessyWavy_01` | 715 | 1.6843 .. 1.8666 | 564 / 715 |

Updo and HighPonytail root envelopes land exactly on the head-top height and
sit inside the head's X/Z envelope (root X about -0.090..0.097 m, Z about
-0.053..0.099 m vs head X +/-0.149 m, Z -0.059..0.151 m); the candidate axis
order and offsets are accepted. **MessyWavy is the exception:** its whole
guide set sits vertically high by 13.82 cm at the root top (max Y 1.8666 m vs
head top 1.7284 m; 564 of 715 roots are above the head top). Its X/Z envelope
otherwise matches the scalp.

For the **aligned hair board** the example applies a heuristic vertical shift
of -0.1382 m (1.7284 - 1.8666) to MessyWavy roots and control points so the
topmost root lands at the decoded head top; Updo and HighPonytail get no
shift. This correction is not present in the source data and is reported
plainly; the source positions are left unchanged. Per-groom diagnostics are
rendered *before* this shift. `mc-tina-groom-messy-wavy-only.png` shows the
raw result: its guides float above the bald head, confirming the offset.

### What the guide render shows, and its limits

- All 3,380 guide strands render through the `HeroStrandPass`
  (`with_hero_strands`) in warm brown. The aligned combined board shows a
  dense top/left hair mass with a long ponytail hanging on the viewer's left
  and sparse visible scalp on the right (guides only). The three captured
  grooms are alternative wardrobe hairstyles, so the combined board is an
  overlay of three styles, not one selected look. Per-groom raw-mapping
  diagnostics isolate them: `mc-tina-groom-updo-dutch-braid-only.png`
  (288,250 bytes), `mc-tina-groom-high-ponytail-only.png` (400,318 bytes),
  `mc-tina-groom-messy-wavy-only.png` (306,665 bytes). Those use the neutral
  head + teeth + eyes only.
- Observed artifacts: the unshifted MessyWavy diagnostic floats 13.8 cm above
  the head; the aligned combined board has a few stray guide curves crossing
  the right cheek/face, and the right scalp shows through because only guide
  strands (not the 281,867 follower strands) were drawn. No attempt was made
  to hide these. No detached or invisible guide pass occurred; all rendered
  tiles are non-empty (`mc-tina-groom-neutral.png` mean RGB 80.2, 94.6% lit).
- Not included: all follower/interpolated strands, hair cards, strand
  textures, clumping/collision/physics, dynamic hair deformation (the
  jaw-open hair tile uses the unchanged guide set), authored hair color
  (default used), and eyebrow/eyelash grooms. Guide width is an explicit
  visibility choice (0.9 mm root / 0.3 mm tip); it is not an authored MC Tina
  strand radius. This is a guide-level hair preview, not the final groom
  appearance. The output directory including these hair files is 9,098,065
  bytes; the full-character, textured-full-character and seating-diagnostic
  files bring the directory to 28,436,185 bytes (68 files; under the 30 MB
  cap for the round-4 full-body followers work).

## Neutral full-character assembly

![MC Tina neutral full-body assembly board](../../port_mounts/persona-mc-tina-visual-board/mc-tina-full-body-board.png)

`mc-tina-full-body-board.png` is 1280x1920 (2x2 at 640x960 per tile), 912,656
bytes, SHA-256
`84a8506481d13ee7b43cd8922565248a90f98b63f202ded8fd319ceef5b1d80a`.
Top-left: body DNA LOD0 only; top-right: body + face LOD0 (head + teeth +
eyeLeft + eyeRight); bottom-left: that + the two selected authored cloth
render meshes; bottom-right: full neutral assembly + the look-selected
MessyWavy guide strands. All four tiles are rendered through the full-body
camera (yaw 7°, pitch 2°); the assembly tile uses the public auto-bounds
`render_persona_lineup_offscreen_rgba`, and the three stage diagnostics use
`render_persona_character_view_rgba` with the same computed scene bounds so
the framing is identical. Tiles: `mc-tina-full-body-body-only.png` (209,870
bytes, mean RGB 54.7), `mc-tina-full-body-body-face.png` (224,010, 56.0),
`mc-tina-full-body-clothed.png` (224,528, 54.2),
`mc-tina-full-body-assembly.png` (256,288, 54.7), and
`mc-tina-full-body-unshifted-hair.png` (259,426, 54.3). All are 640x960 RGBA,
99.8–100% lit.

Exact assembled counts (LOD0, all submeshes in one scene):

| layer | vertices in submitted buffers | triangles | source |
| --- | ---: | ---: | --- |
| body | 32,334 layout vertices (30,455 positions) | 60,816 | `SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna`, `skin_dna_v28(&body, None, 0)` |
| face subset | 30,607 layout vertices | 59,426 | head + teeth + eyeLeft + eyeRight raw DNA LOD0 (same subset as the portrait boards) |
| `CA_ARCJ_SHORTS` | 6,032 | 10,648 | selected authored cloth render mesh, LOD0 |
| `CA_tt101` | 5,184 | 6,656 | selected authored cloth render mesh, LOD0 |
| **submesh total** | **74,157** | **137,546** | body + face + selection cloth. |
| hair (not triangles) | 715 guide strands / 9,279 guide vertices | — | selected `G_Hair_F_Ponytail_MessyWavy_01` via `with_hero_strands` |

Body DNA reports 4 LODs, `coordinate_system=left,up,front`,
`translation_unit=0 (cm)`, one LOD0 mesh. Its Persona bounds are
`min=(-0.4769, 0.1301, -0.1110)` to `max=(0.4770, 1.5692, 0.2628)` — arm-span
wide and cut at the neck, so it is not a full character until the face
submesh is added. Face bounds are `(-0.1494, 1.3736, -0.0592)` to
`(0.1494, 1.7284, 0.1509)`. `CA_Casual_M_Outfit` LODs were not loaded because
they are not selected. The 3.38k groom guides are not used here; only the
look-selected MessyWavy 715-guide set is.

### Cloth input and coordinate check

> **Round 9 supersedes this block.** The Round 8 text below used the
> groom-guide basis `(ue.y, ue.z, ue.x)` for the cloth, which yaws both
> garments 90 degrees around the body, and filled cloth UVs with zero. The
> measured Round 8 figure "asymmetric in X ... while the body torso is
> symmetric" was the footprint of that basis error. Round 9 uses the DCC
> outfit basis `persona = (-0.01*ue.x, 0.01*ue.z + 0.131, 0.01*ue.y + 0.024)`
> and the source UV0 set; exact new bounds and UV numbers are in the Round 9
> section at the end. The old text is kept only as a historical trace.

Cloth arrays come from `persona-mc-tina-cloth-cpp-manifest.json` +
`persona-mc-tina-cloth-cpp-data.bin` (the manifest `render_positions`,
`render_normals`, `render_indices` blocks; counts 6,032/10,648 and
5,184/6,656 match the manifest). The raw index winding agreed with the
authored normals on **0.0%** of vertices for both garments after the axis
permutation; reversing each triangle gave **100.0%** agreement, so the
example reverses cloth triangle order (same handedness reason as the face
mirror).

- Round 9 `CA_ARCJ_SHORTS` Persona bounds `(-0.1663, 0.9280, -0.1137)` to
  `(0.1661, 1.1979, 0.1211)`; body torso cross-sections span this Y band.
- Round 9 `CA_tt101` Persona bounds `(-0.1477, 1.2560, -0.0826)` to
  `(0.1474, 1.6203, 0.1600)`; it sits in the torso/shoulder Y band. Both new
  AABBs are left/right symmetric around the body centreline in X. (Round 8
  values, retracted: shorts `-0.1377..0.0971`; top `-0.1066..0.1360`.)
- Cloth UV0 is loaded from `render_uvs` + `render_uv_channel_counts`: CA_tt101
  has 3 UV sets, CA_ARCJ_SHORTS 1 set, and the values equal the Creator GLB
  `TEXCOORD_0/1/2` exactly (no v flip). The GLB material samples UV0.

The important anomaly is **interpenetration, not mapping**: with body + cloth
in the same scene, the raw cloth render meshes are visibly pierced by the
body. `CA_tt101` reads as a partial top with the viewer-right chest protruding
through it and only a diagonal/left section visible; `CA_ARCJ_SHORTS` reads as
a single blue front/left panel with a diagonal hem and the viewer-right hip
and thigh exposed. To separate "mesh is incomplete" from "body hides it", the
example also saves the same-framed isolated cloth diagnostics
`mc-tina-full-body-cloth-only.png` (209,069 bytes),
`mc-tina-full-body-shorts-only.png` (171,571 bytes) and
`mc-tina-full-body-top-only.png` (236,983 bytes), all rendered with the
lineup auto-bounds over the cloth-only submeshes. `top-only` is a complete
fitted top with both shoulder straps and bust shaping; `shorts-only` is a
complete short/skirt-shaped garment. The full meshes are present — they clip
through or are buried by this body, so this raw rest-layout overlay is not a
fitted/current-garment result. No collision solve, cloth simulation, fit
deform, scale or vertex edit was applied. A coarse nearest-body-vertex check
on a 150-vertex sample of each cloth mesh had median ~26 mm (shorts) / ~29 mm
(top) and p90 ~60 / ~54 mm, consistent with an unseated rest arrangement
rather than a flush fitted layer; the body/top mismatches are the main visible
limitation of this first whole-character check.

### Full-body render details and other observed anomalies

- Body is the neutral `skin_dna_v28(&body, None, 0)` layout (one mesh,
  32,334 layout vertices, 60,816 triangles) rendered with a flat diagnostic
  beige albedo `[184,148,124,255]`; face stays the prior clay
  `[156,158,162,255]`, shorts flat denim blue `[48,64,92,255]`, top flat
  cream `[196,184,160,255]`. All use 1x1 albedo and the constant clay SRMF
  with the same `SkinComplexionParams` as the other boards; these are
  diagnostic colors, not authored materials/maps. No head albedo/normal
  textures are applied in this full-body scene.
- Face/body is an overlay, not a welded character: the face subset (with its
  neck/base) is placed above the body's open-neck top (body max Y 1.5692,
  head top 1.7284); there is no seamless neck weld or normal blending, and
  the flat head is visually much greyer than the beige body. This is expected
  at this integration level.
- Hair in the full assembly is only the selected MessyWavy guides (715
  strands) with the documented heuristic -0.1382 m Y shift to seat the roots
  at the head top; the aligned hair is sparse guide-level hair. The separate
  `mc-tina-full-body-unshifted-hair.png` uses the raw candidate mapping and
  shows the same ~13.8 cm high float seen in the groom round. One or two
  guide curves still cross the cheek/face; no follower strands, cards,
  grooming physics or authored hair color are included.
- A dark hand-shaped patch on the viewer-right hip in every body tile appears
  to be the cast shadow of the A-pose hand, not missing geometry; the dark
  underarm region is shading/occlusion. All tiles are non-empty; the render is the
  same hardware WGPU pipeline that produced the earlier boards. The body
  has a flat open neck and no head until face is added.
- Not claimed for this untextured board: final realism, cloth solve/fit,
  skinning of cloth to changing poses, body textures/masks/normals,
  eye/teeth/hair materials, facial expression (this is the neutral bind
  only), footwear, body accessories, or any `.mhpkg` direct-render
  equivalence. This is the first assembled neutral count/visibility check
  using the decoded real arrays. The next section adds a textured diagnostic
  over the same geometry.

## Textured full-character diagnostic

> **Retracted in Round 9 (cloth placement, cloth UV and garment colour).** The
> board named in this section was rendered before the Round 9 cloth
> correction: both garments were rotated 90 degrees around the body by the
> groom-guide basis, cloth UV data was zeroed, and garments used flat
> diagnostic colours (cream top, flat navy shorts) instead of the authored
> slots. Its "no gross UV scramble" statement is true only for the DNA
> body/head skin UVs; the garment half of the claim is wrong. The body/head
> `Tex/Body/Body` + `Tex/Body/2` override choice was correct and is unchanged.
> Use [round9-garment-material/](../../port_mounts/persona-mc-tina-visual-board/round9-garment-material/)
> and the Round 9 section at the end for the corrected board and numbers.
> The old file names and hashes below refer to the pre-Round-9 directory.

![MC Tina textured full-body diagnostic board](../../port_mounts/persona-mc-tina-visual-board/mc-tina-full-body-textured-board.png)

`mc-tina-full-body-textured-board.png` is 1280x1920 (2x2 at 640x960), 1,073,632
bytes, SHA-256
`6b2318738a725b3a66b3837f5432465179796a14899fcab84d4bdbb872e65ef3`.
Layout: top-left the unchanged untextured full assembly; top-right textured
head only (body clay, cloth diagnostic colors, aligned MessyWavy guides);
bottom-left `T_Body_BC` + `T_Body_N` baked body set (diagnostic); bottom-right
the chosen full assembly using the character override body albedo
`Tex/Body/Body` + flat override normal `Tex/Body/2`. Every tile uses the same
full-body camera/bounds as the neutral full-body board (yaw 7°, pitch 2°,
640x960) and the same face/cloth/hair scene.

Per-tile files (all 640x960 RGBA):
`mc-tina-full-body-textured-head-only.png` 248,191 B sha
`03e09f771bae70161a2fcae27f12a40d4f8f26ce9ab8d36d0ecc56075ffa877f`;
`mc-tina-full-body-textured-baked-body.png` 324,606 B sha
`a7149690a7d90787558e219e6715bdc26ac9c9b5af2e84ef78be7070252443e5`;
`mc-tina-full-body-textured-override-body.png` 314,080 B sha
`3b43fae72077fcbd82442c5501d52a8bc0bcc63835aef650d3e2a5ba7a29ce41`
(override albedo + green-inverted `T_Body_N`, diagnostic);
`mc-tina-full-body-textured.png` 246,200 B sha
`422cf4d6a2a1637e8d42e076bc32cdf3d2a211dbacda50ba0209d6b520120455`
(chosen final: override albedo + flat override normal);
`mc-tina-full-body-textured-green-kept.png` 312,306 B sha
`8ba915d6323dec875b76b0868f18751a944dde3867ededa846b9a6b11caf85d0`
(override albedo + unflipped `T_Body_N`, diagnostic).

Note: the four individual candidate tile files named above (`…-head-only.png`,
`…-baked-body.png`, `…-override-body.png`, `…-green-kept.png`) were removed
during the round-3 space trim to stay below the 20 MB cap; their pixels
remain inside the textured board and candidate board, which were not removed.

A second 2x2, `mc-tina-full-body-textured-candidates-board.png`
(1,194,960 B, sha `7614171cd0eea2a913a1dd32b4266f23371cfe49d0f6953d6fea3407569440a3`)
isolates the body-map choice: top-left baked `T_Body_BC`+`T_Body_N`;
top-right override body+T_Body_N green-inverted; bottom-left override
body+flat `Tex/Body/2` (the chosen final); bottom-right override body +
T_Body_N green-kept. All five textured tile diagnostics are non-empty
(99.6–99.8% lit; mean RGB 54.7 head-only, 51.1 baked, 50.1 for the override
and normal candidates).

### Maps used and rejected

- Face head: the existing decoded head override pair — albedo
  `Tex/head/Head` (`persona-mc-tina-source-Head.png`, 4096², sha
  `cd75245f...d2e9`) and normal `Tex/head/2`
  (`persona-mc-tina-source-2__5a7ff111.png`, 4096², sha
  `8615be1fa246...cb4ae0`) with the same inverted-green channel chosen by
  the earlier head normal diagnostic. Real face/skinned UVs are used.
  Teeth+eyes stay clay; the head remains a separate submesh. Head partition
  is 24,408 layout vertices / 48,004 triangles and rest (teeth+eyes) 6,199 /
  11,422, matching the earlier face subset total 30,607 / 59,426.
- Body (chosen final): character override albedo `Tex/Body/Body` =
  `persona-mc-tina-source-Body.png` (4096², 448,397 B, sha
  `f4d6c77525791777b3a6cf2ae1ffa47847f6e1e98a5af592d24751ddb0b8e85d`)
  plus character override normal `Tex/Body/2` =
  `persona-mc-tina-source-2__7db508b9.png` (4096², 72,592 B, sha
  `ba294f5c93b41f7b779564eedf906aa2524292d2a010623fe254bdc71f7da7ab`,
  constant flat 128,128,255). The look JSON's texture-override assignment
  records body `Body_Basecolor` -> `/Game/Tina/Tex/Body/Body.Body` and
  `Chest_Normal` -> `/Game/Tina/Tex/Body/2.2`, so this pair is the look
  override set. `Tex/Body/Body` is the plain skin albedo with the grey
  underwear patches removed.
- Body diagnostic candidates: `T_Body_BC` (`persona-mc-tina-source-T_Body_BC.png`,
  4096², sha `2856f68305e264e4cfac3504855e61b15456044aa93df3654ba83f5aec530bd4`)
  is the baked material albedo and visibly contains grey bra/brief/sock
  patches; `T_Body_N` (`persona-mc-tina-source-T_Body_N.png`, 4096², sha
  `da8248c5a14a614356b0febf0937f18e9e7cd1f5ea7fdc653dc767c71ae88e15`) is
  the baked normal with green inverted like the head. Applied with the
  underwear-free override albedo, `T_Body_N` leaves faint baked underwear
  seam/indentation lines (under-bust, waist, hip) — visible in the
  override-body diagnostic tile. Using the flat `Tex/Body/2` override normal
  removes those seam lines and matches the look override set, so it is the
  chosen final. A green-kept `T_Body_N` candidate is also saved; its
  difference from the inverted-green candidate is subtle at this 640x960
  scale (mean absolute pixel difference ~0.4/255), so the green inversion
  rests on the same UE `TC_NORMALMAP` → Persona GL +Y convention already
  validated for the head, not on an independent body-side normal diagnostic.
- The original boards used the constant clay SRMF `[112,184,255,0]`. The
  updated example uses the [verified packed channel contract](mhpkg-material-contract.md#21-mf_skin_bakedinputs-the-pbrdata-decode)
  to read `T_Body_SRMF` on the baked diagnostic body. The renderer samples the
  authored specular and roughness as linear data. The preview adds neutral AO
  and zero flush because the other source channels carry metallic and fuzz.
  The comparison board `mc-tina-body-srmf-ab.png` pairs the original constant
  map on the left with the authored response on the right, at the same camera
  and with the same geometry, lighting, head, outfit and hair. In the
  [1280×960 local verification board](../../port_mounts/persona-mc-tina-srmf-wave-direct/mc-tina-body-srmf-ab.png),
  the two panels differ at 59,715 RGB pixels. The effect on the visible skin is
  subtle. The existing guide-hair placement and cloth clipping remain visible.
- The character-override body and head keep their previous SRMF input.
  Authored fuzz, `T_Body_Scatter`, and a material compiler for the full package
  remain open. The preview still uses a scalar scatter radius of 0.06.

With the existing extracted reference maps and DNA in `port_mounts/`, run the
example into a separate directory to preserve historical comparison boards.

```sh
cargo run --offline -p foreplay-render --example persona_mc_tina_clay -- port_mounts/persona-mc-tina-srmf-wave
```

### UV, color and visibility findings

- Body UVs come from the decoded body DNA `texture_coordinates` through the
  same `build_surface` path (`v_persona = 1 - v_dna`; top-left-origin
  Persona sampling). The v-flip was sanity-checked with the baked
  `T_Body_BC` diagnostic: the grey bra/brief islands land on the chest and
  hips instead of scrambled/upside-down. The chosen override
  `Tex/Body/Body` then paints a continuous non-underwear warm tan skin tone;
  no gross UV scramble or upside-down atlas is visible.
- Colors are from the authored sRGB albedo PNGs uploaded as
  `Rgba8UnormSrgb`; normal maps upload linear. The switch from clay to real
  textures lowers the full-body mean RGB from 54.7 to 50.1 (warm tanned body
  vs grey clay) and restores visible face albedo/brow/lip detail. The face
  lighting/SSS still uses the same constant SRMF and `SkinComplexionParams`;
  this is a diagnostic composite, not an authored material match.
- **Unchanged geometry anomalies:** the selected cloth still interpenetrates
  the body exactly as in the untextured full-body round (the cream top is
  pierced at the viewer-right chest; the shorts read as a front/left panel).
  Textures do not fix cloth fit. The textured body also still has the
  dark hand-shaped cast shadow on the viewer-right hip, and the aligned
  MessyWavy guide curves still include a few strands crossing the face.
- Not included/claimed in this raw textured diagnostic: cloth solver/fit,
  clothing textures, clothing normals, body SRMF/scatter, eye/teeth textures,
  hair cards/followers/physics, facial expression, skin microdetail maps,
  authored SSS maps, or final realism. The body/face textures make the
  composite visibly richer but the cloth interpenetration and guide-only
  hair remain the dominant limitations. This raw textured board keeps its
  hash; the next section records a separate heuristic seating diagnostic.
  The output directory after v2, all-followers and round-4 full-body followers
  diagnostics is 28,436,185 bytes (68 files), under the 30 MB allowance.

## Heuristic garment seating diagnostic (not authored fit)

![MC Tina full-body fitted board](../../port_mounts/persona-mc-tina-visual-board/mc-tina-full-body-fitted-board.png)

`mc-tina-full-body-fitted-board.png` is 1280x1920 (2x2 at 640x960), 944,371
bytes, SHA-256
`9bf12a115096652922c6a74448a0b02557cce0fd4bdda70650033afabf234aaf`.
Top-left is the unchanged raw clothed tile (`mc-tina-full-body-clothed.png`);
top-right is the heuristic fitted clothed tile
(`mc-tina-full-body-fitted-clothed.png`, 227,722 B, sha
`0452bd20476231c9dcda1f032cbd0364c10f8e35ae5f893f8bdb45b4395d0178`);
bottom-left is the unchanged raw chosen textured full assembly
(`mc-tina-full-body-textured.png`); bottom-right is the heuristic fitted
textured full assembly (`mc-tina-full-body-fitted.png`, 249,446 B, sha
`349fc434e7961ace51950253f04458895c20a792ff99ba1c69c38d5ba72a03e6`).
All four use the same 640x960 full-body camera. The fitted tiles add no
hair in the plain-clothed stage and include the aligned 715-strand
MessyWavy in the textured stage, exactly matching their raw comparators.
Fitted tiles render non-empty (99.9% lit / mean RGB 53.9 and 99.5% lit /
50.2 respectively). The raw cloth `SurfaceMesh` values are never mutated:
the seating pass clones them and all previous raw boards keep their hashes.

### sim3d check: no alternate positioning

`sim_positions_3d` does not help. It is a smaller subset of the render
positions at exactly the same coordinates: CA_ARCJ_SHORTS has 5,459 sim3d
vertices vs 6,032 render vertices and 5,459/5,459 coincide with a render
vertex within the 0.1 mm lookup (max nearest 1.19e-7 m); CA_tt101 has
3,474 sim3d vs 5,184 render and 3,474/3,474 coincide (max nearest 2.38e-7
m). The array has fewer vertices and identical positions, so selecting it
cannot reduce penetration; it was not used for the seat result.

### Push-out method

- Built an AABB BVH over the neutral body's 60,816 layout triangles (leaf
  <= 8), finding the closest point on a triangle with barycentric
  interpolation and the body normal there (face-normal fallback when the
  interpolated normal disagrees). The signed offset is
  `(cloth_point - nearest_surface_point) · body_normal`; "inside" means
  signed < 0, "below clearance" means signed < 3.0 mm.
- Counts were taken over the raw submitted vertex buffers:
  **11,216 = 6,032 shorts + 5,184 top** vertices (seam/layout duplicates
  included, not welded).
- For each vertex with signed < push target, its position was replaced by
  `nearest_surface_point + body_normal * 3.5 mm`. The measured clearance
  requirement is **3.0 mm**; the extra 0.5 mm is a safety margin because
  the nearest normal changes during iteration. Up to 10 passes were allowed
  and it stopped after 2 when the 3.0 mm below-clearance count hit zero.
- No smoothing, subdivision, collision solve, cloth simulation, skinning or
  vertex edits to the saved raw meshes were applied. After displacement the
  cloth vertex normals were recomputed from the displaced triangles
  (`mesh_normals`), so authored cloth normals no longer apply to the fitted
  diagnostic. This is a local projection heuristic, not a Chaos simulation,
  garment fit, or authored result.

### Measured result

| cloth set | raw inside (<0) | raw below 3.0 mm | fitted inside | fitted below 3.0 mm | fitted signed min |
| --- | ---: | ---: | ---: | ---: | ---: |
| shorts (6,032 verts) | 2,964 (49.14%) | 3,122 (51.76%) | 0 (0.00%) | 0 (0.00%) | 3.31 mm |
| top (5,184 verts) | 1,982 (38.23%) | 2,132 (41.13%) | 0 (0.00%) | 0 (0.00%) | 3.39 mm |
| **total (11,216)** | **4,946 (44.10%)** | **5,254 (46.84%)** | **0 (0.00%)** | **0 (0.00%)** | **3.31 mm** |

Raw signed range was -77.95 mm to 107.78 mm (mean 6.23 mm); fitted signed
range is 3.31 mm to 107.78 mm (mean 19.15 mm). Pass 1 moved 5,308 vertices
and left 12 below-clearance vertices (0.11%); pass 2 moved 5,241 and left 0.
Final displacement: **5,308 vertices (47.33%) moved**, mean displacement
27.63 mm among moved vertices, **maximum total displacement 81.47 mm**. That
is a large heuristic deformation, not a plausible production fit on its own.

### Residual penetration and visual artifacts

The vertex-only criterion overstates success. Sampling all 17,304 cloth
triangle centroids after seating found **228 inside (1.32%)** and 924 below
3.0 mm (5.34%), with signed min **-50.65 mm** (mean 18.71 mm). Whole
triangles still span across concave body regions even though every vertex
is outside the 3 mm clearance; I did not subdivide the cloth or attempt
triangle-level remediation. Visually the fitted top now covers both
breasts instead of the chest protruding through it, and the shorts wrap both
hips rather than reading as one front/left panel. Residual defects remain:
a skin-colored notch/wedge is still visible at the viewer-right shorts hem/
upper thigh, there are uneven grey-lit creases and a small residual patch
on the chest cups, and the silhouette is lumpier than the authored garment.
The guide-only MessyWavy hair and its cheek-crossing strands, the hand-shaped
cast shadow, the flat diagnostic cloth colors, and the un-welded clay/textured
head are unchanged. This diagnostic reduces the visible interpenetration
substantially but is not a robust, final garment fit. This is the v1 result;
the next section records the v2 triangle-sampling refinement.

## Heuristic garment seating v2: triangle sample checks and subdivision

After v1 every submitted vertex was outside 3 mm but 228 triangle centroids
(1.32%) were still inside and 924 (5.34%) below 3 mm. v2 first measures the
stronger sample set on the **raw** cloth too: 17,304 triangle centroids had
7,627 inside (44.08%) / 8,127 below 3 mm (46.97%, min -78.13 mm), and 51,912
per-triangle edge-midpoint samples had 22,877 inside (44.07%) / 24,346 below
(46.90%, min -78.13 mm).

Two refinements were attempted:

1. **Rejected — triangle translation pass.** Every violating triangle
   translated its three vertices by the worst centroid/edge delta (Jacobi
   averaged per vertex), then re-ran the 3.5 mm vertex push for up to 20
   passes. The metric eventually approached zero (centroid 0 inside / 0 below
   after pass 19–20; edge 2 samples below 3 mm, 0.00%), but the cloth
   exploded: max total displacement **429.83 mm**, mean 29.44 mm, with long
   spike sheets at the armpits and waist. This is an ugly artifact, so this
   branch is rejected and not saved.
2. **Kept best — uniform 4-way midpoint subdivision plus the same vertex
   push.** Each cloth triangle was split into four (unique edge midpoints
   appended after the original vertices so the original indices survive),
   then every vertex was pushed to the 3.5 mm target and re-checked. Up to
   three levels were run. There are no huge spikes in this variant, but the
   residual is reduced, not eliminated:

| level | cloth verts / tris | centroid inside | centroid below 3 mm | edge inside | edge below 3 mm |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 39,572 / 69,216 | 385 (0.56%) | 1,300 (1.88%) | 850 (0.41%) | 3,075 (1.48%) |
| 2 | 148,196 / 276,864 | 513 (0.19%) | 1,930 (0.70%) | 1,231 (0.15%) | 4,377 (0.53%) |
| 3 | 573,092 / 1,107,456 | 531 (0.05%) | 3,348 (0.30%) | 1,218 (0.04%) | 7,144 (0.22%) |

At every level all **submitted vertices** were 0 inside / 0 below 3 mm (level
3 signed min 3.27 mm, mean 19.09 mm). The level-3 centroid probes still found
531 inside and 3,348 below 3 mm (signed min -48.87 mm), and edge midpoints
still found 1,218 inside and 7,144 below (signed min -74.39 mm). The
per-centage falls slowly while geometry count grows 4× per level, so another
subdivision is not a promising path to exact zero. Some triangle spans appear
to bridge narrow body concavities where no amount of refining a same-topology
triangle loop avoids the failed chord. Keeping three levels is a best-effort
tradeoff, not a solved garment fit. Max single push step was 79.38 mm and max
total displacement among the original 11,216 vertices remained **81.47 mm**
(mean 27.68 mm); original layout vertex indices were preserved.

Kept outputs (replacing the rejected spike preview files):

- `mc-tina-full-body-fitted-v2-board.png` — 1280x1920, 954,632 bytes, SHA-256
  `d390d61d44cb378fa21a1fd208d00facec93a2713e9320304f3d6c38ccb576f0`.
  2x2 at 640x960: raw clothed / fitted-v2 clothed / raw textured assembly /
  fitted-v2 textured assembly (same four-way comparator layout as the v1
  board).
- `mc-tina-full-body-fitted-v2-clothed.png` — 232,849 bytes, sha
  `c39412d3060ee68e9dcc6b0a3c7cac0de275f95ae029e14630f9aec28881711a`.
- `mc-tina-full-body-fitted-v2.png` — 254,172 bytes, sha
  `216abce919d4cf26569a463c3cd565f42db97f1b04a86a85a30aba81c75eac68`.
- The v1 board/tiles remain as the simpler less-subdivided result; all raw
  boards and raw cloth SurfaceMesh data are untouched.

Visually the v2 subdivision result stays close to v1: top covers both
breasts and shorts wrap both hips, with no new spike sheets. The same
residual hem/chest shading artifacts remain at 640 px; the modest metric
improvement is paid for by 573k vertices / 1.1M triangles. This is still a
clearly heuristic diagnostic, not authored fit, Chaos simulation, or final
realism.

## Follower-hair diagnostic: 32,768-strand MessyWavy subset

> **Superseded by Round 8 correction.** The hair settings and images in this section are historical (see the correction notice at the top and the Round 8 section at the end). The files remain as records; use `round8-corrected/` for current source-driven hair.

`mc-tina-groom-followers-board.png` — 1280x640, 774,822 bytes, SHA-256
`16e768c4ebd58b68ab8857c138e9a216537aa2cc3526383d260eb525dc141bb8` —
puts the aligned **715-guide-only** MessyWavy tile on the left
(`mc-tina-groom-guides-messy-aligned.png`, 640x640, 372,230 B, sha
`772a7bfa50e1f7daccb3e524c79ced49cf4b31968890d38c238d7da4637366c2`) and the
dense **32,768 non-guide follower** subset on the right
(`mc-tina-groom-followers.png`, 640x640, 403,965 B, sha
`0c94318d4520307851ca2b593bc2f69916caad6756d795055ab6682fe24e724c`).
Both 640x640 tiles use the same clay head+teeth+eyes portrait camera,
`with_hero_strands` hero pass, default hair appearance, and the same
0.9->0.3 mm width taper/radii as the groom board. Both tiles are non-empty
(guides 97.0% lit / mean RGB 80.5; followers 97.2% lit / 80.0).

- The full unwelded strand metadata has 281,867 records and the full vertex
  binary 11,475,378 points (137,704,536 B). The MessyWavy range is records
  213,862..281,866 (68,005 strands): 715 guide-flagged + **67,290
  non-guide** strands, matching the lead count. Its metadata non-guide mean
  is 46.16 vertices/strand; max 60 / min 8.
- The follower subset is the 32,768 unique non-guide strands selected by
  deterministic rounded-ordinal sampling
  `j_k = floor((k*n + n/2) / 32768)`, `k=0..32767`, `n=67,290` (every ~2nd
  non-guide strand in one pass, sorted; 32,768 unique). No guide-flagged
  strand is included in the follower tile. Selected total is 1,512,494
  vertices (avg 46.16 points/strand), exactly at the `HeroLod0
  max_hair_strands=32,768` budget. The 67,290 non-guide strands are not all
  shown in that 32,768 tile (the remaining 34,522 are not sampled there;
the next section renders all of them).
- Each follower uses the ordinary per-strand metadata run (`vertex_count,
  guide_flag==0`): first point = root, remaining = control_points,
  root_normal radial from the body head AABB center, tint ONE, default hair
  appearance, same heuristic MessyWavy Y shift -0.1382 m as the aligned
  guide tiles. This is still guide-style thin ribbon geometry (0.9->0.3 mm
  taper), not card atlases, groom material maps or physics.
- Compared with the sparse 715-guide tile, the 32,768 followers visibly
  fill the hair mass and ponytail much more densely while keeping the same
  overall silhouette. The same few guide-like strands still cross the right
  cheek; there is still no eyebrow/eyelash groom and no final hair shading.
  This is a follower-density diagnostic, not a complete groom result.
- The full vertex binary and metadata are read only for the MessyWavy
  extraction/selection; no raw board was changed. The output directory is
  now 28,436,185 bytes (68 files), below the 30 MB allowance (see the
  all-68,005 and round-4 full-body sections for the space trim).


## All 68,005 MessyWavy strands (round 3)

> **Superseded by Round 8 correction.** The hair settings and images in this section are historical (see the correction notice at the top and the Round 8 section at the end). The files remain as records; use `round8-corrected/` for current source-driven hair.

All 67,290 non-guide followers plus the 715 aligned guide strands were assembled
and rendered — **68,005 HairStrand objects / 3,115,191 vertices** (3,105,912
non-guide vertices + 9,279 guide vertices; 68,005 = 67,290 + 715). This closes
the 34,522-follower gap left by the 32,768 subset tile.

- `mc-tina-groom-all-followers.png` — 640x640, 420,577 B, sha
  `fa8cfb4366b06dc83470928f61d1a2ed1d642b77410ecb9c87d493c0825647fa`.
  97.0% lit, mean RGB 79.7, same 640x640 clay head camera/hair appearance.
- `mc-tina-groom-followers-all-board.png` — 1280x640, 824,417 B, sha
  `e7d368310e82f07086e74a0a86210cb2b106a16f3b1777c001d9b13a72fbd410`.
  Left = the prior 32,768 non-guide subset tile; right = all 68,005 strands
  (67,290 followers + 715 guides); identical camera. The full tile is only
  slightly denser than the 32,768 tile in this view (32,768 was already very
  dense); the same silhouette and same right-cheek strands remain. There are
  no new spikes and no missing-strand hole.

### Budget and public setup

`HeroLod0` nominally reports `max_hair_strands=32,768` from
`PersonaLodBudget::from_tier`, but **`PersonaGpuFrameDispatch.lod_budget` and
`PersonaLodBudget.max_hair_strands` are public fields**. The example's portrait
hair helper takes an explicit `max_hair_strands` argument and sets
`dispatch.lod_budget.max_hair_strands=68_005` for this tile (the per-groom,
subset and guide renders use 32,768 as before). No library file was edited.
In the renderer source the hero-strand path does not clamp `hero_strands` by
`max_hair_strands`; the field gates the hair pass and is used for card/slot
limits (hair cards are still clamped to it, unrelated here). This is a
diagnostic budget override, not a new engine LOD tier. The same per-strand
metadata/driver: full metadata 281,867 records, 11,475,378 vertices; MessyWavy
records 213,862..281,866; 715 guide-flagged + 67,290 non-guide; all selected
non-guides plus all guides were used; same -0.1382 m Y shift, radial root
normals, 0.9->0.3 mm width taper/radii, default hair appearance. Follower and
guide strands are not deduplicated or merged (68,005 as supplied).

### Measured run time and memory

- After building, two direct
  `/usr/bin/time -l ./target/debug/examples/persona_mc_tina_clay` runs (the
  full example, all boards) reported **100.70 s and 92.50 s real**
  (68.85/65.82 s user, 2.28/1.39 s sys); **1,296,908,288 / 1,314,422,784 B
  maximum resident set size** (~1.21–1.22 GiB); peak memory footprint
  2,540,488,528 / 2,490,992,464 B. The same binary's in-process timer around
  just the 68,005-strand vector assembly + upload/render helper call was
  **2.733 s / 2.224 s wall** (2.150 s on the first warmed run; excludes
  metadata extraction). A cold `cargo run` invocation including the 3m31s
  debug compile was 314.95 s real with max RSS 1,486,077,952 B.
- No memory/time block occurred at 68,005: HeroLod0 budget override is
  public/settable and the GPU render completed successfully. The old 32,768
  subset tile, guide tile, prior boards and all raw data are preserved.

### Space trim and remaining caveats

- Adding the 420,577 B all-followers tile and 824,417 B comparison board pushed
  the directory past 20 MB, so the four individual prior textured-body
  candidate tiles (`mc-tina-full-body-textured-head-only.png`,
  `...-baked-body.png`, `...-override-body.png`, `...-green-kept.png`) were
  removed. Their pixels remain in `mc-tina-full-body-textured-board.png` and
  `mc-tina-full-body-textured-candidates-board.png`; **no board was removed
  or changed**. Output directory is **28,436,185 bytes / 68 files**.
- Round 3 did not switch the full-body assembly hair from 715 guides to
  followers: that would change prior board hashes and require extra 640x960
  tiles. The round-4 section below does it with new files while keeping the
  old guide-only boards untouched. Still heuristic: guide-style ribbons, no
  groom cards, no textures/physics/authored hair color; all accepted
  limitations of the earlier follower diagnostic apply. This is not a
  complete groom result.

## Full-body assembly with all 68,005 hair strands (round 4)

> **Superseded by Round 8 correction.** The hair settings and images in this section are historical (see the correction notice at the top and the Round 8 section at the end). The files remain as records; use `round8-corrected/` for current source-driven hair.

`mc-tina-full-body-followers-board.png` — 1280x1920 (2x2 at 640x960),
997,015 B, SHA-256
`aed9bee55661ab495902219b925c184cf1f038ee66b7417cf140fa2beef565d1`.
Top-left: neutral-clay full assembly with the 715-guide-only MessyWavy
reference (`mc-tina-full-body-assembly.png`, unchanged); top-right: the same
scene with all **68,005** MessyWavy strands (67,290 followers + 715 guides);
bottom-left: the chosen textured full assembly with 715 guides
(`mc-tina-full-body-textured.png`, unchanged); bottom-right: textured full
assembly with all 68,005 strands. All four use the same 640x960 full-body
camera/bounds; old guide-only full-body boards are preserved as comparators.
New tiles (640x960): `mc-tina-full-body-followers-clay.png` 248,506 B sha
`6af0397a1934fa2930e94aa83d21deaba2f9af17a0a8ced97d48534ce0995d91`;
`mc-tina-full-body-followers.png` 248,609 B sha
`f7066e62ff92bb8f588126b6fa1e1ea2710bd361fe01812387f4c0267bb93af9`.
They render 99.8% lit / mean RGB 54.0 (clay) and 99.5% lit / 50.0 (textured).

- The all-follower full-body renders reuse the same **all_messy_strands** set
  as the round-3 portrait tile: 68,005 strands / 3,115,191 vertices, same
  heuristic -0.1382 m Y seat, radial root normals, 0.9->0.3 mm width taper,
  radii, default hair appearance, aligned guides and same body/face/cloth
  scene. Full-body scene bounds are unchanged (hair not included in auto
  framing). The full-body helper now sets the public
  `dispatch.lod_budget.max_hair_strands = max(HeroLod0 32,768, hair.len())`
  for this render (=68,005) before dispatch; no library edits. The old
  guide-only boards are unchanged.
- Timing for the final round-4 run (built binary, `/usr/bin/time -l`):
  full example **94.36 s real**, 67.38 s user, 1.77 s sys; **maximum resident
  set size 1,677,426,688 B** (~1.56 GiB); peak memory footprint
  3,896,887,912 B. The in-process timer around the two new 640x960 renders
  with all 68,005 strands was **4.876 s wall** (4.842 s on the preceding
  round-4 run; includes hair-vector clone/upload per dispatch, excludes the
  four-texture reload). The preceding round-4 run before the budget field was
  assigned measured 96.34 s real, 1,816,608,768 B max RSS / 3,411,347,712 B
  peak footprint; the pixels are identical. The previous round-3 portrait
  all-hair step was ~2.1-2.7 s. Output directory is now **28,436,185 B /
  68 files**, under the round-4 ~30 MB allowance; no further trimming was
  needed and all prior main boards remain.
- **Hair-vs-face/body overlap:** the denser all-follower hair makes the overlap
  with the head more visible than guide-only: more strands cross the forehead,
  temples and right eyebrow/eye/cheek area, and the left ponytail is heavier
  and overlaps the left shoulder/top-strap region. A few strands still descend
  across the face from the aligned root heuristics; adding the full follower
  set does not collision-solve them. No new gross penetration of the torso or
  legs is visible; cloth interpenetration, un-welded head/body seam, flat
  cloth colors and hand-shaped body cast shadow are unchanged. This is the
  first full-body appearance with all selected MessyWavy strands, still a
  heuristic guide-ribbon diagnostic, not final hairstyle realism.

## UE default-light parity comparison (round 5)

`mc-tina-parity-persona-matched-light.png` — 1280x1280, 853,315 B, sha
`88263eed3fec68602853b080cd874427c05ac59fc88079addb407164384ca323` — is the
same neutral textured head+teeth+eyes comparator as the old camera-only
`mc-tina-textured-neutral.png`, but rendered at 1280 square with the UE
`FThumbnailPreviewScene` default directional lights approximated and a black
background. It contains no hair or cloth, so the lighting difference is
isolated from the still-missing UE hair/cloth materials.

`mc-tina-parity-light-board.png` — 1280x640, 417,677 B, sha
`2e5c0436da638547ce062943898fbb7c0f368c3fb5b918487160c732e3150b37` — is the
side-by-side: left = the existing `mc-tina-ue-reference-matched.png` resized
1280→640 (`Triangle`); right = the new parity tile resized 1280→640
(`Triangle`). No labels are baked in. The prior camera-only
`mc-tina-ue-reference-matched-parity.png` board remains unchanged.

### Additive library parameterization (normal renders unchanged)

- Added public `PersonaStudioLightingOverride` and
  `WgpuRenderDevice::render_persona_comparison_with_lighting_rgba` in
  `crates/foreplay-render/src/persona_gpu.rs`, re-exported at the crate root.
  The new method uses exactly the fixed `render_persona_comparison_rgba`
  camera: bounds `(-0.125,1.431,-0.072)..(0.125,1.764,0.153)`, yaw 2°,
  pitch 0.5°, fitPadY 1.02, fitPadX 1.00, vertical FOV 35°. Existing entry
  points pass `None` to the internal offscreen renderer and keep the old
  camera-anchored studio light rig.
- The private mesh-frame uniform gained an appended
  `lighting_controls: vec4<f32>`: `x` multiplies the existing Persona
  hemisphere ambient terms (3 material/eye/hair shaders), `w` selects a black
  backdrop in `fs_persona_mesh_tonemap`. Default is `[1,0,0,0]`, so normal
  renders evaluate the same ambient ×1.0 and keep the Studio Obsidian
  backdrop. The override fields also feed the existing eye, hair-card, hero-
  strand and SSS light slots; no Rust library shader/BRDF redesign was done.
- Focused GPU test `comparison_lighting_override_changes_light_and_can_black_the_background`
  passes (baseline image differs, black corner, zero key direction rejected);
  `wgsl_entrypoints_and_wgpu_naga_validation` passes. No Cargo changes.

### Exact UE light remap and scales used

Unreal directional lights propagate along the `FRotationMatrix(Pitch,Yaw,Roll)`
forward X axis: `f = (cos p cos y, cos p sin y, sin p)` (roll 0 does not
change X). The matched camera frame maps UE `(x,y,z)` to Persona `(x,z,y)`.
Persona shading expects `L` pointing **toward** the light, so
`L_persona = normalize(-f.x, -f.z, -f.y)`:

| UE light | UE rotation (pitch,yaw,roll) | Persona direction toward light | UE intensity | Persona slot |
| --- | --- | --- | ---: | --- |
| `DirectionalLight2` | (-40, -144.678, 0) | `[0.625028, 0.642788, 0.442905]` | 5.0 | key (PCF-shadowed) |
| `DirectionalLight3` | (299.235, 144.993, 0) | `[0.400034, 0.872624, -0.280179]` | 1.0 | fill |
| base directional light | (304.736, 39.84, 0) | `[-0.437510, 0.821786, -0.365037]` | 0.2 | rim |

- All three lights use UE-default white linear RGB `[1,1,1]` (no color
  override was provided). Intensities are passed directly as **5.0 / 1.0 /
  0.2**; no 1/π or unit conversion was applied.
- `sky brightness 1.69` is applied as `ambient_scale = 1.69` multiplying the
  existing Persona hemisphere ambient (base ambient is tiny: ~0.028–0.035 to
  ~0.055–0.075). This is a heuristic approximation to UE's sky contribution,
  not a calibrated physical sky model.
- `black_background = true`. Normal Persona comparison exposure is **1.10**;
  the parity tile uses **0.28** as a final luminance-normalization scale
  (0.2545× normal). That is the only global tone adjustment beyond the UE
  light directions/intensities/colors and ambient scale.
- Measured on the 1280 capture: UE mean luma **20.47** vs Persona **20.35**;
  lit-pixel mean (luma>8 mask) UE 63.2 vs Persona 67.8; center face box
  63.7 vs 65.8; left cheek 28.3 vs 37.6; right cheek 64.8 vs 69.9; forehead
  93.8 vs 80.4. First try at exposure 1.10 produced mean luma 44.4 (2.17×
  too bright); 0.55 gave 31.4; 0.28 gives this near match. This is image-space
  luminance matching, not a photometric BRDF equivalence.
- The UE-referenced left/right balance is reproduced qualitatively: the
  Persona right side is now bright and the left side falls into shadow. No
  claim of exact UE light-unit calibration is made; BRDFs, SSS, material
  albedo and tonemap differ.

### Eyeball comparison and residuals

- This neutral comparator's "eyes" are part of the combined teeth+eyeLeft+
  eyeRight submesh and are submitted with **`is_eye:false`** and the constant
  clay albedo `CLAY_ALBEDO` (`[156,158,162,255]`), with clay SRMF. The flat
  pale sclera with no iris/pupil/corneal refraction or catchlight in the
  Persona panel is therefore expected. The UE panel has the authored brown
  iris textures and its eye shader.
- The example has no eye albedo/iris textures loaded in the **original**
  `mc-tina-parity-persona-matched-light.png` tile; that tile uses one combined
  teeth+eyeLeft+eyeRight submesh with `is_eye:false` and therefore does not
  exercise `PersonaEyeGpuPass`/`PERSONA_EYE_WGSL`. It is kept bit-identical
  (sha `88263eed…a323`) as the before-eye reference. The next section adds the
  `is_eye` variant.
- Light parity is approximate: Persona still lacks hair and the tank top in
  this tile; the face mesh/materials differ (our orange-tan diffuse vs UE's
  warmer reddish skin/SSS), and highlight/shadow shapes differ around the
  nose/cheek. No top-strap or cloth parity is claimed.
- Measured directory after the round-6 eye files below: 68 files /
  28,436,185 B. The absolute total also includes other concurrently added
  SRMF diagnostics in the shared ignored directory; our two round-5 files add
  1,270,992 B and the two round-6 files add 1,275,651 B.

## Parity eyes: `is_eye:true` for eyeLeft/eyeRight (round 6)

The neutral textured comparator now has a sibling that exercises the existing
`PersonaEyeGpuPass` / `PERSONA_EYE_WGSL` path:

- `mc-tina-parity-persona-matched-light-eyes.png` — 1280x1280, 856,936 B, sha
  `7c769f84e694ab5e299c67794d4c7930b129b3c764317f14cda107aea00ffb64`.
  Same comparison camera, same UE-default-light override (key D2 5.0, fill D3
  1.0, rim base 0.2, ambient1.69, exposure0.28, black bg), same head maps;
  only eye shading and the replacement eye submesh split changed.
- `mc-tina-parity-light-eyes-board.png` — 1280x640, 418,715 B, sha
  `c11cbcfa461c254f191267730c3377a5aee68d1f2ac162a0b76dcd608e68a1fb`.
  Left = UE matched capture; right = new eye-pass Persona tile. Existing
  `mc-tina-parity-persona-matched-light.png` / `mc-tina-parity-light-board.png`
  are unchanged (sha `88263eed…`, `2e5c0436…`).

### What changed

- The old combined teeth+eyes rest submesh was split: head (`texture_head_surface`,
  real head maps), teeth (`teeth` filter, 4,595 layout verts / 8,350 tris,
  clay) and two separate eye globes. `eyeLeft`: 802 layout verts / 1,536 tris,
  AABB center `[-0.030060,1.623882,0.107231] m`, radius ~0.0133 m;
  `eyeRight`: 802 / 1,536, center `[0.030224,1.623816,0.106986]`, radius
  ~0.0133 m. The example builds these from `neutral_skinned` with the normal
  DNA UVs.
- Both eye submeshes are submitted with **`is_eye:true`** and
  `is_hair_or_eyelash:false`. Their albedo/normal/SRMF are `None`: the eye
  pass binds its 1x1 **alpha-zero** fallback, which disables the optional
  iris-texture blend and takes the procedural iris/sclera/cornea path.
  `T_Gray_Eyes_D.png` exists in the texture pixels (1024x1024, opaque grey
  placeholder) but is not used: it is a neutral grey placeholder and would
  override the authored look color through the texture blend.
- `dispatch.eye_iris_rgb = Some([0.193020,0.064625,0.005929])` (linear).
  The real `MhpkgLookSpec` parsed from `port_mounts/persona-mc-tina-look.json`
  gives for both eyes: `Iris006`, primary_u 0.861722, primary_v 0.807813,
  secondary_u 0.985646, secondary_v 1.000000, color_blend 0.837016,
  global_saturation 4.0, global_tint (0.995590,1.0,0.366984); pupil dilation
  0.955, cornea size 0.185, limbal ring 0.775, sclera tint (0.878125,
  0.837268,0.816840), sclera use_custom_tint true.
- The look JSON has **no literal iris RGB**; its primary_u/v are UE iris
  color-picker coordinates and the Iris006 texture ramp/material is not
  shipped. We report this as an interpretation, not an official UE transfer:
  `look_iris_rgb` uses the authored global tint and primary_v on a fixed
  warm-amber diagnostic base `[0.24,0.08,0.02]` (base × tint × primary_v).
  The earlier naive bases `[0.55,0.42,0.15]` (green-yellow) and `[0.42,0.22,0.08]`
  (golden) were rejected visually; the kept tint is amber-brown. No
  `Iris006` pattern or look corolla details are decoded.
- The eye shader runs in Pass 2c on both globes; the UE-default light override
  also feeds `PersonaEyeUniforms` key direction/intensity and ambient when the
  override is present (this path does not use `preserve_eye_uvs`).
- Result: flat pale clay balls are replaced by a visible dark pupil, radial
  golden-brown iris with limbal darkening and a pale sclera. 4,729 pixels
  differ by >6 (sum) from the no-eye tile, all in the eye band
  x461–800 / y522–558; whole-tile mean luma moves 20.0→20.1 (describe_tile
  lit 26.5%). This is a real activation of the eye path, not a texture claim.

### What still differs (eyeball / eyelids)

- Sclera is still too bright/white compared with the UE panel's warm shaded
  beige/white corners; the UE eyeball has more limbal shadowing and a smaller,
  bright catchlight. Our eye path has the procedural corneal refraction and
  specular code enabled, but at this exposure/view no distinct crisp catchlight
  is obvious at board scale, and the radial iris is procedural/cleaner than
  the authored Iris006 with asymmetric fibres.
- Per-eye look settings beyond iris color are not transmitted: existing
  `dispatch.eye_iris_rgb=Some(..)` path hardcodes pupil dilation 0.22 (authored
  is 0.955), limbal darkening 0.28, sclera tint (0.71,0.68,0.63), iris fiber
  contrast 0.35. No eye albedo/normal/mask maps are loaded; no refraction
  tear-film thickness map, vascularity/transmission map, or eye-shell mesh
  (eyeshell is not included in this neutral comparator). Sclera and cornea
  are therefore procedural approximations only.
- Eyelids/eye opening still follow the same neutral head geometry/expression:
  the UE matched capture has narrower shaded lids, while the Persona tile
  shows a larger round eye opening and the same old clay brow/face shape;
  blink is 0. No eyelash/eyebrow groom, no top strap, no hair, no cloth
  material; skin tone/SSS and the wide-open look remain different.
- So the clay-eye gap is narrowed substantially (pupil/iris/sclera + eye pass
  active) and the result is now an eye-shaded comparator, but it is not
  authored iris/texture or full eyelid/cornea parity. No claims beyond this
  tile; normal Persona rigs/other boards are untouched.

## Reproduce

```sh
cargo run --locked -p foreplay-render --example persona_mc_tina_clay -- \
  port_mounts/persona-mc-tina-visual-board \
  port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna
```

The optional third and fourth arguments override the head albedo and normal
PNG paths. With no arguments the example uses the same defaults relative to
`CARGO_MANIFEST_DIR/../..`; the body DNA, cloth manifest/data, groom manifest
and guide binaries are also loaded from fixed paths under `port_mounts/`. It
creates the output directory if needed and writes the neutral, pose, textured,
groom-guide and full-character assembly boards, their stage/cloth diagnostics,
the textured full-character diagnostic boards (candidate tiles are composed
in memory; the four standalone candidate files were trimmed), the heuristic
garment-seating board plus fitted tiles, the v2 subdivision seating board
plus its two tiles, the follower-hair comparison board plus its guide/follower
tiles, the all-68,005 follower tile plus its subset-vs-all comparison board,
the full-body all-followers board plus its clay/textured tiles, the UE-default-light parity tile plus side-by-side
board, and its `is_eye:true` eye-pass sibling tile plus board (the boards
require `mc-tina-ue-reference-matched.png` to exist).

## Geometry used

The descriptor reports DNA 2.8, 8 LODs, `translation_unit=cm`,
`coordinate_system=left,up,front`, `face_winding_order=ccw`. The example takes
the LOD0 mesh indices from `definition.lod_mesh_mapping` rather than assuming
indices, and logs every LOD0 mesh:

| LOD0 index | mesh name | positions | layout vertices | faces | triangles |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | `head_lod0_mesh` | 24,049 | 24,408 | 24,002 | 48,004 |
| 1 | `teeth_lod0_mesh` | 4,246 | 4,595 | 4,288 | 8,350 |
| 2 | `saliva_lod0_mesh` | 660 | 660 | 502 | 1,004 |
| 3 | `eyeLeft_lod0_mesh` | 770 | 802 | 800 | 1,536 |
| 4 | `eyeRight_lod0_mesh` | 770 | 802 | 800 | 1,536 |
| 5 | `eyeshell_lod0_mesh` | 552 | 552 | 496 | 980 |
| 6 | `eyelashes_lod0_mesh` | 2,144 | 2,144 | 861 | 1,722 |
| 7 | `eyeEdge_lod0_mesh` | 268 | 276 | 194 | 386 |
| 8 | `cartilage_lod0_mesh` | 386 | 386 | 288 | 576 |

Each decoded `DnaV28VertexLayout` becomes one render vertex at
`positions[layout.position_index]` (normals at `normal_index`). Each decoded
face's `layout_indices` is fanned from its first index; the quad-dominant head
becomes two triangles per quad. This is the same layout-index-to-position
mapping used by the OpenRigLogic preview exporter.

The board's top-left tile is the head alone. The top-right tile uses the same
subset as the existing `persona_face_board` reference filter:
head, teeth, eyeLeft and eyeRight. The all-nine-mesh assembly (adding saliva,
eyeshell, eyelashes, eyeEdge and cartilage) is saved separately as a
diagnostic. In that single opaque clay material the overlapping cornea/eye-edge
and eyelash surfaces darken the eye area, so it is not used as the primary
comparison tile.

## Coordinate conversion and portrait alignment

The DNA's `left,up,front` axes are converted to Persona's right/up/front
portrait frame the same way as `scripts/persona_riglogic_mesh.cpp`
(`CoordinateSystemTransformPolicy::Transform` with
`coordinateSystem = {right, up, front}`): reflect X. The centimeter values
then become meters. The fixed translation matches the prior
`persona_face_board::read_reference` alignment (`y + 0.131`, `z + 0.024` in
meters):

```text
persona = (-0.01 * x, 0.01 * y + 0.131, 0.01 * z + 0.024)
```

That alignment was checked against the actual bounds rather than assumed:

| | x | y | z |
| --- | --- | --- | --- |
| MC Tina LOD0 head (and all 9 meshes), Persona meters | -0.1494 .. 0.1494 | 1.3736 .. 1.7284 | -0.0592 .. 0.1509 |
| fixed portrait camera bounds (`render_persona_comparison_rgba`) | -0.125 .. 0.125 | 1.431 .. 1.764 | -0.072 .. 0.153 |
| library Dario neutral face-mesh bounds (includes bust) | -0.2880 .. 0.2880 | 1.3571 .. 1.7307 | -0.1256 .. 0.1595 |
| library Ellis neutral face-mesh bounds (includes bust) | -0.2880 .. 0.2880 | 1.3571 .. 1.7204 | -0.1256 .. 0.1567 |

The transformed DNA AABB is wider than the fixed camera anchor bounds
(±0.1494 vs ±0.125 per side; the ±0.1494 extremes are the shoulders) and starts
57.4 mm below the anchor's bottom (lower neck/shoulder). Top and Z fit inside
the anchor. The fixed AABB is the framing anchor used by
`persona_camera_for_bounds`, not a clip rectangle: with the same 35° vertical
FOV, 2° yaw, 0.5° pitch, fit pad Y 1.02 / X 1.00 and target Y bias 0.0, the
frustum still covers the full head width (about 0.181 m visible half-width at
the target depth) and crops the lower neck/shoulder below the frame, matching
the earlier reference-row framing. No scale tweak was applied. The ±0.1494
shoulder width is 29.9 cm; the cranium/ears are about 17 cm wide (the 99th
percentile of |x| is 8.54 cm).

After the X reflection the raw triangle order points inward. The example checks
computed geometry normals against the DNA-authored normals: raw mirrored order
agrees on 0.1% of layout vertices, while reversing triangle order agrees on
99.9%. It selects the reversed order. This is an independent sanity check of
the left→right conversion and the mirror-induced winding flip.

## Matched camera and tile results

- `render_comparison_clay` (MC Tina) and `render_library_clay` (library)
  both enter `render_persona_comparison_rgba`; all tiles use the same 640x640
  size, fixed camera bounds, 35° FOV, 2° yaw, 0.5° pitch, lights, and clay
  albedo/SRMF material.
- The WGPU run printed
  `wgpu adapter: Apple M5 (Metal) - Driver:  [IntegratedGpu]` and
  `wgpu hardware accelerated: true`. All five neutral comparison tiles, four
  pose tiles, two textured tiles, the normal-green candidates, the groom
  tiles, the three per-groom diagnostics and the four earlier boards rendered
  as non-empty 640x640 RGBA tiles; the neutral board is 821,959 bytes and the
  posed board 824,862 bytes (8-bit RGBA PNG), so this is a real hardware-WGPU
  render, not a software fallback. The full-body round adds the 640x960
  stage/cloth diagnostics and the 1280x1920 assembly board; the textured
  round adds the textured full-character board, candidate board and five
  640x960 tiles through the same hardware WGPU pipeline (see the
  full-character sections above).
- The posed board uses the same `render_comparison_clay` camera/lights/material
  for all four poses; only the evaluator/skinning input changes. The textured
  board keeps the same fixed camera/lights and switches the head to
  `PersonaMeshInput` with the 4K albedo/normal maps plus constant clay SRMF.
  The groom board keeps the same camera/lights and clay head, adding 3,380
  guide strands through `with_hero_strands`; its board is 1,371,541 bytes.
- The neutral library tiles are `PersonaFacePose::Neutral` weights
  (`render_library_clay`, Dario and Ellis).

## What matched, and what did not

Matched:

- Same portrait camera, light rig, clay material, tile size, and 2° yaw framing
  for every tile; the MC Tina and library renders use the same comparison
  pipeline.
- MC Tina's head, teeth, and eye geometry comes from the fully decoded DNA
  `geom` arrays, not a count summary or the old OBJ fixture. The head tile is
  48,004 triangles from 24,408 layout vertices; adding the eye globes and
  teeth brings the primary comparison tile to 59,426 triangles.
- The transformed head top is at Y = 1.728 m, consistent with the persona
  comparison frame's documented "top of the head near Y=1.73" convention and
  the prior reference-row translation. The head sits level and centred in the
  portrait, comparable to the library tiles.

Not matched / not claimed:

- The neutral geometry/library board and the all-9 diagnostic are raw DNA
  bind-pose geometry. The posed board adds the clean-room evaluator and LBS
  (`DnaV28Evaluator` + `skin_dna_v28`) but is clay only. The textured board
  adds the authored 4K head albedo/normal maps to the head submesh, but the
  head SRMF is a constant placeholder, teeth/eyes stay clay with no
  iris/sclera/teeth textures, and there is no body, corneal/eye optics or
  dental occlusion. The groom board adds only the 3,380 guide strands (no
  follower strands, cards, physics, textures or authored color), with the
  explicit MessyWavy heuristic root shift described above. The library tiles
  are Persona's own face, eye and teeth geometry in the same clay view.
- The all-parts diagnostic darkens the eye area from overlapping opaque
  eyeball/cornea/eyelash geometry; the primary top-right tile therefore uses
  the same four-group subset as the old reference column.
- Still no `.mhpkg` direct-render claim. Mesh/texture preview from the package
  still requires Unreal DCC Export; this board proves only that the decoded
  DNA LOD0 surface can be rendered in the matched camera.
- Visible differences in the board: the MC Tina head is narrower relative to
  its shoulders, has a longer midface and more hooded/almond eye openings with
  heavier eyelid geometry than the wider, bust-framed Dario and Ellis clay
  heads. The library tiles include a full bust (57.6 cm across) while the MC
  Tina mesh is a head-and-shoulders shell.
- Missing optional grooms and other appearance content are not represented in
  these clay tiles and were not inferred.

## Round 8 corrected hair: source attributes replace all earlier hair heuristics

> **ROUND 9 RETRACTION (2026-12-20) — placement is wrong; use the pinned path.**
> The “corrected” all-followers and guide boards in `round8-corrected/` below
> placed the hair ~14 cm above the decoded DNA head. The binding source-space
> proof does not map the target groom-head triangle frame onto MC Tina's
> `head_lod0_mesh` frame; Round 8's no-Y-shift conclusion was applied to the
> wrong head. These tiles are historically preserved but **retracted as
> placement evidence**. New comparison evidence: pinned authored
> [`pinned-hair-vs-ue-face-board.png`](../../port_mounts/persona-mc-tina-hair-round9/pinned-hair-vs-ue-face-board.png)
> (left UE matched reference, right pinned node-captured `Tina.persona.json`
> face-front) and the seated diagnostic round‑9 tiles. The measured **unbound
> diagnostic** seat is `MESSY_WAVY_SEAT_M=(-0.0175,-0.1416,+0.0031) m` for
> MessyWavy only; the authoritative pinned path uses real head triangles +
> `.pgbind` rest offsets with no extra seat translation. Full measurements and
> retraction: [Round 9 seat report](tina-hair-round9.md).

**Correction notice.** Every hair construction rule above this section is
historical and **retracted**: the `-0.1382 m` MessyWavy seat shift, the radial
root-normal guess, the synthetic `0.9 -> 0.3 mm` radius taper and the
`hero_strand_radii_m = [0.00020, 0.00120]` clamp, and `tint = Vec3::ONE` /
default hair colour. The corrections come from the C++ Round 8 probe in
[mhpkg-groom-attrs-round8.md](mhpkg-groom-attrs-round8.md): source vertex
widths/colors, derived root direction `normalize(P1-P0)`, and the
`GroomBindingAsset` closest-surface check (MessyWavy render roots mean
0.0066518 cm from the bound roots, guides 0.0052423 cm; no root >10 cm).
No old board file was overwritten.

The source-driven re-render is in
[round8-corrected/](../../port_mounts/persona-mc-tina-visual-board/round8-corrected/)
with its [manifest](../../port_mounts/persona-mc-tina-visual-board/round8-corrected/round8-corrected-manifest.json)
and [render log](../../port_mounts/persona-mc-tina-groom-attrs-round8-render.txt.gz).
It contains the 23 changed PNGs plus the renamed MessyWavy guide tile
`mc-tina-groom-guides-messy.png`; the 25 PNGs that were byte-identical to the
previous directory were not duplicated. Examples:

- [corrected main groom board](../../port_mounts/persona-mc-tina-visual-board/round8-corrected/mc-tina-groom-board.png) —
  1280x1280, 1,295,026 B, SHA-256
  `40c530929ed0aac6170c9346f25f69a19a1bbd55eaadea0fbffdb2584b5f8c60`.
- [all-68,005 followers board](../../port_mounts/persona-mc-tina-visual-board/round8-corrected/mc-tina-groom-followers-all-board.png) —
  1280x640, 614,714 B, `74a2a25cd9f3c1ec3363a8ec56ed77250b6d1ef7ffb485718f31d85941080a74`.
- [full-body all-followers board](../../port_mounts/persona-mc-tina-visual-board/round8-corrected/mc-tina-full-body-followers-board.png) —
  1280x1920, 1,010,842 B, `a27cdc6567bd0b991c60ba0f62001ec11e37810f90df93d582c7eba709dadbfc`.
- Old-left / corrected-right comparisons:
  [groom board](../../port_mounts/persona-mc-tina-visual-board/round8-corrected/compare/mc-tina-groom-board-old-vs-corrected.png),
  [follower board](../../port_mounts/persona-mc-tina-visual-board/round8-corrected/compare/mc-tina-groom-followers-board-old-vs-corrected.png),
  [all-followers board](../../port_mounts/persona-mc-tina-visual-board/round8-corrected/compare/mc-tina-groom-followers-all-board-old-vs-corrected.png),
  [full-body followers board](../../port_mounts/persona-mc-tina-visual-board/round8-corrected/compare/mc-tina-full-body-followers-board-old-vs-corrected.png),
  [full-body board](../../port_mounts/persona-mc-tina-visual-board/round8-corrected/compare/mc-tina-full-body-board-old-vs-corrected.png).

### Exact source-to-renderer mapping in the example

Source arrays for all three grooms are the canonical little-endian float32
files under `port_mounts/persona-mc-tina-groom-attrs-*-f32.bin` (gzip siblings
retained); the added all-groom evidence is
[persona-mc-tina-groom-attrs-all-grooms.json](../../port_mounts/persona-mc-tina-groom-attrs-all-grooms.json)
and [all-raw TSV](../../port_mounts/persona-mc-tina-groom-attrs-all-raw.txt).

- **Width -> `HairStrand.widths`.** Each control point takes its source
  `Vertex::Width` (diameter cm) and sets
  `radius_m = effective_width_cm * 0.5 * 0.01`. Only a zero-width guide uses
  the engine fallback `0.01 cm` (`GroomBuilder.cpp:2390`). The actual guide
  radius is 0.005 mm for Updo (its guide width is 0.001 cm, not zero) and
  0.05 mm for HighPonytail/MessyWavy after their zero-width fallback.
  Non-guide radius ranges: Updo 0.000625–0.0500 mm (mean 0.03436),
  HighPonytail 0.000106–0.21912 mm (mean 0.10259), MessyWavy
  0.00186–0.0550 mm (mean 0.03277). The dispatch `hero_strand_radii_m` is
  `[0.00001, 0.00025]` m to cover those values. The existing hero-pass lower
  guard still raises 652,610 vertices (5.69% of all 11,475,378; 5.66% Updo,
  0.082% High, 10.51% Messy) to 1e-5 m (this includes every Updo guide).
  That guard is a renderer limit, not source data; no taper is synthesised.
- **Vertex color -> `HairStrand.tint`.** `Vertex::Color` is `FVector3f` linear
  RGB. A `HairStrand` has one tint, so each strand gets the arithmetic mean
  of its vertex samples (least-squares constant per-strand approximation in
  linear light twice, once per channel); there is no gamma, normalisation or
  redraw. Exact values persist to the shader; the shader clamps each channel
  to `[0.02, 1.0]`. `with_hair_appearance` now has white base fallback
  `[1,1,1]` (melanin 0.83, redness 0.24 unchanged) so an exact source-white
  tint is not replaced by the old default brown. This replaces `tint =
  Vec3::ONE` and the earlier default colour entirely.
- **Root normal -> `HairStrand.root_normal`.** `normalize(P1-P0)` in Persona
  coordinates, with the engine fallback `Vec3::Y` (UE `(0,0,1)` maps to
  Persona Y), identically for guides and followers. No radial direction from
  any head AABB center is used.
- **Roots unchanged — RETRACTED by Round 9.** The Y shift code and
  `head_center`/`head_top_y` dependency were deleted in Round 8, as were the
  duplicated shifted/unshifted diagnostic renders. That made the all-followers
  diagnostic float ~14 cm above the decoded head. Round 9 restores a measured
  per-groom `MESSY_WAVY_SEAT_M=(-0.0175,-0.1416,+0.0031) m` for MessyWavy only
  (guides + followers); use the pinned authored groom, not this clay
  diagnostic, for any comparison. The original source widths/colours/root
  normals and 68,005-strand count remain unchanged. See
  [tina-hair-round9.md](tina-hair-round9.md).
- **Selection counts verified by the run:** 1,087 Updo guides / 54,911
  vertices; 1,578 HighPonytail / 34,991; 715 MessyWavy / 9,279; 3,380 guides
  / 99,181 vertices total; 32,768 unique non-guide followers / 1,512,494
  vertices; all 68,005 strands / 3,115,191 vertices.

All `FHairDescription` guide `Vertex::Color` samples are exactly zero, and
60,025 of the 67,290 MessyWavy non-guides have a grayscale 0→1 ramp over
their vertices (strand mean 0.5), 7,265 non-guides are all zero. Therefore the
new guide-only diagnostics are near-black at the shader's 0.02 tint floor
when coloured by the actual guide data; that is a source-data observation,
not a hair-style claim. Updo non-guide per-strand tint means average
`(0.610, 0.134, 0)`, HighPonytail `(0.170, 0.163, 0)`, MessyWavy
`(0.446, 0.446, 0.446)`. Per-vertex gradients cannot be represented by the
existing one-tint `HairStrand`: the mapping is documented above; no
per-vertex shader change was made.

### Old vs new — measured visible differences

The corrected run (`cargo run --locked -p foreplay-render --example
persona_mc_tina_clay -- /tmp/persona_mc_tina_clay_r8`) exited 0 and
`cargo check` passed. Decoded-RGBA comparisons via `ffmpeg` (manifest has all
24 file SHA-256/delta records):

| Board / tile | changed pixels | mean abs Δ (changed pixels) | old → corrected illuminated-hair pixels* |
| --- | ---: | ---: | --- |
| `mc-tina-groom-board.png` | 239,597 (14.62%) | 37.73 / 255 | — |
| `mc-tina-groom-neutral.png` | 119,858 (29.26%) | 37.78 | 25.36% → 15.64% |
| `mc-tina-groom-jaw-open.png` | 119,739 (29.23%) | 37.68 | 29.45% → 19.79% |
| `mc-tina-groom-updo-dutch-braid-only.png` | 34,974 (8.54%) | 40.69 | 8.47% → 4.42% |
| `mc-tina-groom-high-ponytail-only.png` | 74,288 (18.14%) | 37.49 | 17.86% → 11.52% |
| `mc-tina-groom-messy-wavy-only.png` | 32,205 (7.86%) | 36.65 | 7.62% → 2.47% |
| `mc-tina-groom-followers.png` | 102,468 (25.02%) | 50.31 | 19.21% → 9.72% |
| `mc-tina-groom-all-followers.png` | 107,134 (26.16%) | 50.32 | 20.46% → 10.19% |
| `mc-tina-full-body-board.png` | 13,330 (0.54%) | 19.96 | — |
| `mc-tina-full-body-followers-board.png` | 65,436 (2.66%) | 27.68 | — |

\* Pixels away from the unchanged clay head baseline by more than 8/255 in
any RGB channel; coverage counts change with both width and colour, so this
is a diagnostic, not a true area measurement.

Visible interpretation: the fake thick brown hair-ribbon mass is gone. Updo
and HighPonytail guides become extremely fine (their source radii are 5 µm
and 50 µm versus the old 900→300 µm taper); MessyWavy’s guide set is
similarly thin and its old warm-brown default is replaced by its actual
zero-color nearly-black tint. Non-guide followers keep a broad silhouette
but much finer strands; MessyWavy's 32,768 subset and all-68,005 tiles show
the actual colour split (60,025 at mean 0.5, 7,265 at zero) rather than the
uniform brown. No synthetic shift is applied, so MessyWavy remains at its
source height and the old fixed portrait/full-body backgrounds clip the
top of its unshifted hair volume (that is honest source placement; the old
down-shifted board fitted it into frame). `mc-tina-full-body-unshifted-hair.png`
is now obsolete; the corrected assembly is the unshifted assembly and that
old diagnostic file is preserved only as a historical trace.

Other deliberate changes: the shifted-name output
`mc-tina-groom-guides-messy-aligned.png` is now
`mc-tina-groom-guides-messy.png`; the duplicate unshifted render was removed
from the example. `mc-tina-groom-board.png`, `mc-tina-groom-neutral.png`,
`mc-tina-groom-jaw-open.png`, all per-groom tiles, the follower boards, and
the full-character boards that contain MessyWavy/hair were re-rendered; the
25 non-hair/unchanged outputs matched byte-for-byte. Old files in the parent
directory remain, untouched, as pre-Round-8 history. Further source evidence:
[all-groom arrays manifest](../../port_mounts/persona-mc-tina-groom-attrs-all-grooms.json).

## Round 9 correction: cloth basis, UV0 and authored garment material slots

**Correction notice.** The Round 8 textured full-body board and all earlier
full-body boards placed the two standalone ChaosClothAsset garments with the
groom-guide conversion `(ue.y, ue.z, ue.x) * 0.01 + (0, 0.131, 0.024)`, filled
their UVs with zero, and rendered them with flat diagnostic colours. All three
were wrong for the garment path:

1. **Cloth basis (90-degree yaw).** The standalone cloth render arrays use the
   DCC centimetre basis; the verified mapping is
   `(-x, z, y) * 0.01 m` plus the same portrait translation as
   `convert_position` (`(0, 0.131, 0.024)` in Persona metres). The Round 8
   mapping `(y, z, x)` is a 90-degree yaw around the body. Measured: CA_tt101
   centroid x `+0.0138 -> +0.0003`, z bounds `-0.1234..0.1717 ->
   -0.0826..0.1600`; CA_ARCJ_SHORTS centroid x `-0.0123 -> -0.0010`,
   x bounds `-0.1377..0.0971 -> -0.1663..0.1661`. That is why the Round 8 top
   strap climbed the neck and the shorts read as a single front/left panel.
2. **Cloth UVs were zero.** `render_uvs` + `render_uv_channel_counts` are in
   `persona-mc-tina-cloth-cpp-manifest.json`/`data.bin`:
   CA_tt101 carries 3 UV sets (5,184 vertices x 3), CA_ARCJ_SHORTS 1 set
   (6,032). The values equal the Creator-evaluated `Character.glb`
   `TEXCOORD_0/1/2` exactly (RMS 0.0, no v flip: source UVs are already
   top-left/down like glTF). The glTF material slot samples UV0
   (`texCoord` default 0). UV0 bounds: top `u[0.033,1.000] v[0.030,0.994]`
   (17 values are 1.19e-7 above 1.0 by float rounding), UV1
   `u[-0.019,1.000] v[0.000,0.967]`, UV2 `u[-0.013,0.936] v[0.000,0.916]`;
   shorts UV0 `u[0.010,0.965] v[0.016,0.990]`. UV1/UV2 exist in the source
   graph (cotton/knit/fishnet blends) but neither the GLB material nor this
   diagnostic samples them.
3. **Garment colour/map slots.** The flat `TOP_ALBEDO [196,184,160]` cream and
   `SHORTS_ALBEDO [48,64,92]` navy were diagnostic tints, not the authored
   look. The Creator `Character.glb` wardrobe material slots are:

   | glTF material | base colour | normal | roughness / metal | UV |
   | --- | --- | --- | --- | --- |
   | 6 `Tina • vivi tt101` | `baseColorFactor [0.034421, 0.029389, 0.057292, 1]` (linear dark navy; no base texture) | `T_FabricCotton002_NRM_2K.png` 2048² | factor 1.0 / 0 | UV0 |
   | 7 `Tina • ARCJ Shorts Black Denim` | `BaseColor_Black_Denim.png` 4096² | `Shorts_Normal.png` 4096² | `Shorts_Roughness.png` 4096² / 0 | UV0 |
   | 1 `body_lod0_mesh` | `Body.png` (= `Tex/Body/Body` override) | — (override flat `Tex/Body/2`) | 0.65 / 0 | UV0 |
   | 0 `head_lod0_mesh` | `Head.png` (= `Tex/head/Head` override) | — (override `Tex/head/2`) | 0.65 / 0 | UV0 |

   Both garments are `doubleSided: true` in the GLB; the procedural Persona SSS
   pipeline already draws with `cull_mode: None`, so no winding double is
   needed. The repo texture-pixel PNGs decode to exactly the same RGBA pixels
   as the GLB-embedded images (ffmpeg raw RGBA md5: basecolor
   `2f191e3b963c599bab5c8355c28d22da`, normal
   `c0e8a5c8d658637cae1d9ec73f5f219d`, roughness
   `a679b777aef8bdaee90912e75702c851`, cotton normal
   `a98be0518fc93242a04e3c08b616ede4`); only the PNG byte encodings differ.
   Cloth normal maps are green-inverted like the skin maps (UE `TC_NORMALMAP`
   -> Persona OpenGL +Y); `Shorts_Roughness` fills SRMF `G`, specular 0.5,
   cavity 1, flush 0; the top has constant SRMF `[128,255,255,0]`.
4. **What was already right.** DNA body/head UVs are the GLB `TEXCOORD_0`
   values (`v_persona = 1 - v_dna`; rms 0.0 against the GLB). Albedo uploads as
   `Rgba8UnormSrgb`; normal and SRMF upload linear (`Rgba8Unorm`). The chosen
   body/head override pair (`Tex/Body/Body` + flat `Tex/Body/2`,
   `Tex/head/Head` + inverted-green `Tex/head/2`) is the look override set and
   is unchanged. `T_Body_BC` is the `MI_Body_Baked` "Basecolor Baked" input and
   contains baked grey bra/brief/sock patches; it is **not** the look (the
   character override replaces the body base colour). The old bottom-left
   `T_Body_BC` tile that appeared to paint clothing on the body is a rejected
   diagnostic, not a UV fault.

### What the correct look is

The authored MC Tina look is a **dark navy sleeveless vivi tt101 top** with the
cotton normal map, **Black Denim ARCJ shorts** (denim albedo + normal +
roughness map) and the **Tan `Tex/Body/Body` skin** with the Head override.
It is not a cream top with flat navy bottoms. The native assembled preview
from the local Wardrobe Fit Study (Creator-fitted outfit, Creator-exported
head/body, authored eyes/groom) is the appearance reference; the diagnostic
board here still uses the standalone unfitted cloth pattern, so its raw top
interpenetrates at the bust (below).

### Round 9 files

All in
[round9-garment-material/](../../port_mounts/persona-mc-tina-visual-board/round9-garment-material/)
with the [manifest](../../port_mounts/persona-mc-tina-visual-board/round9-garment-material/round9-garment-material-manifest.json)
and [run log](../../port_mounts/persona-mc-tina-clay-round9-garment-material.log.gz).
The example was rebuilt and run as
`target/debug/examples/persona_mc_tina_clay /tmp/persona_mc_tina_clay_r9b`
(exit 0; two consecutive runs are byte-identical; example source SHA-256
`e574db46b2f845bc2a8a3833f302b67fe8559f383c88d1ba259863a2db1ff979`).

| file | bytes | dimensions | SHA-256 |
| --- | ---: | --- | --- |
| `mc-tina-outfit-material-diagnostic-board.png` | 1,192,623 | 1280x1920 | `6613aa8119e4bf604b1be4fd686450d6c48c388c66271e5e85b07426fef1905a` |
| `mc-tina-outfit-material-diagnostic.png` | 338,347 | 640x960 | `537b07a96d0e5d9c598ead43224a15fbb76fa75bac8fbb2fb8a19280c0551b07` |
| `compare/round8-chosen-vs-round9-corrected.png` | 463,876 | 1280x960 | `a88c0ceaa423d6241e34647a9456b981daf416977e94ccf7d263bcb4053f3caf` |
| `mc-tina-full-body-board.png` | 908,580 | 1280x1920 | `afb19197f19f1c61c93f3d1cd564626425485ba4e0312c1ccd4820b5a311eefe` |
| `mc-tina-full-body-textured-board.png` | 1,068,515 | 1280x1920 | `86bff9b8c85489d2a9a036a64ff216df3c12cbc6956006d003bb27b9b1549b32` |
| `mc-tina-full-body-textured-candidates-board.png` | 1,180,511 | 1280x1920 | `47382011d4b286f80c25782f30a004f891abb9a7acc8e6f1b3674e846a602337` |
| `mc-tina-full-body-textured.png` | 249,313 | 640x960 | `d06cdedaa9868858c15f96b41817adeb54195d792da550f82abe40de5e762633` |
| `mc-tina-full-body-fitted-board.png` | 943,715 | 1280x1920 | `c41c6d14ef26a919791ac7e2641e8ef7a705c7a2c2a9e950ebef1c9067bed057` |
| `mc-tina-full-body-fitted-v2-board.png` | 946,887 | 1280x1920 | `935ef326668a27e1b9cceed14419f0b9b56f6370511e02606906f63f76b435cc` |
| `mc-tina-full-body-fitted.png` | 249,152 | 640x960 | `3a2223be91fa1807ebfb3005ef9616cb23e30ded4832ceadcdfc706db4c790d8` |
| `mc-tina-full-body-fitted-v2.png` | 250,748 | 640x960 | `0bfd8e22bf9681121790a487001bbe30f36606045613762d71666d54f06941c8` |
| `mc-tina-full-body-followers-board.png` | 1,011,550 | 1280x1920 | `55f319cedc51ebb6d58ba6be4291fb9c9ae81324bda5ad435e50b52e1c159468` |
| `mc-tina-full-body-followers.png` | 256,919 | 640x960 | `e6895c19cbbd15886c06312f306e1dd43ccdf7e36c46470cdda0b21fd6a64bc7` |
| `mc-tina-full-body-followers-clay.png` | 255,438 | 640x960 | `60a193a5afb0801e342ae354aaa8c9bb942f523f6c2b98d01a7ce4eb66c913c8` |
| `mc-tina-body-srmf-ab.png` | 633,431 | 1280x960 | `679826ff5ed5913798a8b35510e6fcf8911836760975c4240130b9aeb80e065d` |

`mc-tina-outfit-material-diagnostic-board.png` is the corrected 2x2 at
640x960 per tile (same camera, meshes and head/body maps in every tile):

| | left | right |
| --- | --- | --- |
| top | **chosen authored look**: head override + `Tex/Body/Body` skin + garment slots (ARCJ Black Denim albedo/normal/roughness; vivi tt101 `baseColorFactor` + cotton normal) | same corrected placement, legacy **flat** diagnostic garment colours (no cloth maps) |
| bottom | garment **albedo only** (no cloth normal / SRMF) | `T_Body_BC` + `T_Body_N` + SRMF baked-body diagnostic (rejected look: grey underwear on the skin) |

The other 13 tables above are the existing boards re-rendered by the same run
with the corrected cloth basis (their Round 8 counterparts remain in
`round8-corrected/`, untouched). Round 8 seating/clearance numbers measured
on the 90-degree-yawed cloth are superseded by this run.

### Measurements

- **Pixel A/B, authored slot vs flat diagnostic colour** (same tile/camera):
  38,585 of 614,400 pixels changed (>8/255: 37,754); authored slots vs
  albedo-only 37,704 changed; authored slots vs the `T_Body_BC` diagnostic
  106,361 changed. Tile stats: authored slots mean RGB 46.3 (98.9% lit),
  albedo-only 46.3 (99.1%), flat garments 50.6 (99.5%).
- **Old vs new full-body board pixels**: full-body board changed 406,417 px
  (16.54%), textured board 475,702 (19.36%), candidates board 489,630
  (19.92%), fitted board 444,199 (18.07%), fitted-v2 board 444,361 (18.08%),
  followers board 469,015 (19.08%), SRMF A/B board 251,599 (20.48%),
  textured tile 116,900 (19.03%).
- **Seating after the basis fix (raw standalone cloth)**: CA_tt101 1,577/5,184
  vertices inside the body (30.42%, signed min **-11.65 mm**, max 43.70 mm);
  shorts 60/6,032 (0.99%, min -0.64 mm). Round 8 (wrong basis) was top 38.23%
  inside, min -58.73 mm; shorts 49.14% inside, min -77.95 mm. So the mapping
  fix removed most of the apparent penetration; the remaining bust
  penetration is the **standalone unfitted pattern**, not a mapping/UV bug.
  The heuristic v1 seating push (3.5 mm target) clears every vertex (top min
  3.42 mm, shorts 3.31 mm, 0 below 3 mm); v2 clears vertices, triangle
  centroids and edge midpoints (min 3.24 mm; 0 inside of 39,572 / 69,216 /
  207,648 samples). These are local heuristic seatings, not authored fit.
  Clean-look evidence after that seating (still flat diagnostic garment
  colours): `mc-tina-full-body-fitted-clothed.png` 224,692 B SHA-256
  `e8ef9048f1c63b598ab47a66e0851e666f857e6bfe6fb1f8fb9ebad756d270e4` and
  `mc-tina-full-body-fitted-v2-clothed.png` 225,782 B SHA-256
  `0c447f1a105c4d674b2abd60e90b65356edf2c674cc095b1e4577ccdce7140f6` both show
  the top covering the bust with no holes, which is the visual confirmation
  that the remaining raw penetration is the standalone unfitted pattern.
  `sim_positions_3d` was also switched to the same cloth basis, restoring
  the same-position check: shorts 5,459/5,459 and top 3,474/3,474 coincide
  (max nearest 1.19e-7 / 2.38e-7 m); before the patch (render basis fixed,
  sim still groom-mapped) the check reported 0/5,459 and 0/3,474.
- **Regression tests** (in the example, run with
  `cargo test --offline --locked -p foreplay-render --example
  persona_mc_tina_clay -- textured_regression`): 2 passed —
  `cloth_uses_source_uv0_and_centred_dcc_outfit_basis` (3/1 UV sets, UV0
  finite and inside [0,1], non-zero, centroid x < 5 mm, left/right symmetric)
  and `garment_slots_are_textured_dark_denim_and_navy` (4096² dark denim
  albedo mean luma < 100 and std > 5, non-flat normal map, navy-dominant
  `TOP_BASE_COLOR_FACTOR`). The tests skip when the ignored local mounts are
  absent.
- **Not claimed**: authored cloth fit / Chaos simulation, coverage-mask cull,
  micro-detail maps, T_Body_Scatter, fuzz, eye/teeth textures, or final
  realism. Heuristic seating is labelled as such. The corrected garment
  diagnostic still uses the standalone cloth pattern (the Creator-fitted
  outfit lives in the Wardrobe Fit Study GLB and is the reference for the
  fitted silhouette).
