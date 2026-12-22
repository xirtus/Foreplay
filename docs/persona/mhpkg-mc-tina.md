# MC Tina `.mhpkg`: package anatomy and Persona ingestion blueprint

This is a shipped-artifact study of the local `mc_tina.mhpkg` MetaHuman package.
It separates what the package actually contains from the UE 5.8 manifest
counters, and records the parts Persona still has to implement before it can
claim visual parity.

- Package: `/Users/xmacbookm5/Projects/rustgames/fab/mc_tina.mhpkg`
- Package SHA-256: `952e30feacbebcb24a24e04bc375c99cb3cc6fd2dbec29cde64af6667d116279`
- REA artifact evidence: `ev_c17ec9f5f6d6f5cd23de47685355316fb762dce8700fd1c65f6fa57f0c23bf98`
  (inventory substep `ev_ef18491e836dff30f8ac99b49ba90b664a8eae2e06deaa8d315b59d16653f9ec`)
- Reference runtime: UE 5.9 editor, loaded read-only for the settings probe;
  OpenRigLogic 13.5.2 (commit `994deb4aca3bd455729b4719b3e2ec91d0b83401`) for
  the independent DNA reader.

## 1. Container and integrity

The file is an unencrypted ZIP64 archive, not a bespoke format. Every one of its
282 members is stored without compression (`method == 0`).

| Check | Observed |
| --- | ---: |
| Archive bytes | 1,535,073,547 |
| ZIP entries | 282 |
| UAsset entries | 280 |
| UAsset bytes | 1,534,848,356 |
| `Manifest.json` + `FileList.json` bytes | 130,887 |
| UI payload, `Manifest.json.totalSize` | 1,534,848,356 |
| `FileList.json` UAsset paths matching ZIP entries | 280 / 280 |
| `Manifest.json.totalSize` == sum of UAsset sizes | yes |

The ZIP64 end-of-central-directory record reports 282 disk entries, a 50,487-byte
central directory at offset 1,535,022,962, and one disk. Non-ZIP64 readers that
do not follow the ZIP64 locator record see the `0xffffffff` / `0xffff` sentinel
values and misreport the archive.

`Manifest.json` describes:

- `name`: `MC_Tina`
- `assetType`: `Character` (the UAsset class is `MetaHumanCharacter`)
- `assetData.objectPath`: `/Game/Tina/MC_Tina.MC_Tina`
- `details.engineVersion`: `5.8`
- `bIsEditableCharacter`: true
- 280 `dependentPackages`
- 275 `packageRedirects` entries

### The manifest counters are not an inventory

For this package the exporter emitted counters that are zero or empty while the
corresponding assets are present:

| Manifest field | Manifest value | Evidence from the package |
| --- | ---: | --- |
| `includedLods` | 0 | Face DNA has 8 LODs; body DNA has 4 |
| `lod0VertCount` | 0 | Face DNA LOD0 totals 33,845 positions across 9 meshes; body DNA LOD0 has 30,455 |
| `bHasLods` | false | Both DNA streams have LOD tables |
| `numUniqueGrooms` | 0 | 3 `GroomAsset`, 3 `GroomBindingAsset`, 3 groom head `SkeletalMesh` assets |
| `numUniqueClothingItems` | 0 | 3 `ChaosOutfitAsset` and 3 `ChaosClothAsset` assets |
| `numMaterials` | 0 | 13 `Material`, 15 `MaterialInstanceConstant`, 66 `MaterialFunction`, 1 `SubsurfaceProfile` |
| `strandsCount` / `strandsPointCount` | 0 | 3 non-empty `GroomAsset` packages |
| `cardMeshCount` / `cardMeshVertices` | 0 | Groom card LOD assets are present |
| `platformsIncluded` | [] | not a validity check |

Use the UAsset export summaries below, not these counters, to drive an importer.
The `FileList.json` `version` labels also vary per package (`0.0`, `5.8`, `1.1`,
`1.4`, ...); do not interpret them as the UE package-format version.

The archive has no `.uexp` or `.ubulk` sidecars. All serialized data is embedded
in the `.uasset` members.

## 2. Asset classes actually present

Each UAsset summary (FPackageFileSummary, name map, import map, export map) was
parsed directly; the class below is the resolved class of the root export, not a
filename heuristic. Counts and payload sizes include every matching member.

| Exported UAsset class | Count | Payload bytes |
| --- | ---: | ---: |
| Texture2D | 97 | 600,940,907 |
| MetaHumanCharacter | 1 | 434,080,628 |
| GroomAsset | 3 | 178,456,466 |
| SkeletalMesh | 10 | 135,400,415 |
| ChaosOutfitAsset | 3 | 99,281,072 |
| ControlRigBlueprint | 3 | 34,139,294 |
| StaticMesh | 33 | 18,171,297 |
| DNA | 2 | 15,614,071 |
| ChaosClothAsset | 3 | 11,316,845 |
| Texture2DArray | 1 | 2,504,615 |
| MaterialFunction | 66 | 2,033,612 |
| Skeleton | 6 | 1,192,247 |
| Material | 13 | 648,442 |
| PhysicsAsset | 6 | 279,441 |
| MaterialInstanceConstant | 15 | 220,415 |
| SkeletalMeshLODSettings | 2 | 207,331 |
| AnimBlueprint | 1 | 131,739 |
| Dataflow | 4 | 120,587 |
| MetaHumanWardrobeItem | 6 | 78,941 |
| GroomBindingAsset | 3 | 21,805 |
| ControlRigShapeLibrary | 1 | 4,735 |
| SubsurfaceProfile | 1 | 3,451 |

The prior UE import study's lower-level totals — 98 textures including the
array, 95 material-related assets, 10 skeletal meshes and 3 each of grooms,
bindings, outfits and cloth — agree with this count. It listed five skeletons;
the class summary resolves six distinct `Skeleton` packages (`metahuman_base_skel`
under the female character dependency, `metahuman_base_skel` under the male
outfit dependency, three groom-head skeletons, and `Face_Archetype_Skeleton`).
The twenty-two class labels above account for all 280 UAssets.

### Do not mistake dependency source bodies for the character

The dependency tree includes an outfit source body named
`SK_Metahuman_Tall_Normal_Male` and an outfit skeleton; these are borrowed
authoring dependencies for a male outfit. The character's own skeleton
dependency resolves under
`MetaHumans/Common/Female/Medium/NormalWeight/Body/metahuman_base_skel`.
Persona needs to resolve the active `InternalCollection`/instance and its slot
selections; importing every skeleton-shaped dependency would create a mixed
body.

### Missing optional content

Unreal 5.9 loaded the editable character successfully but logged two required
optional references that are not in this archive:

- `/MetaHumanCharacter/Optional/Grooms/Bindings/Eyebrows/WI_Eyebrows_M_Shaded`
- `/MetaHumanCharacter/Optional/Grooms/Bindings/Eyelashes/WI_Eyelashes_L_Curl`

The editor removed both slot selections from `InternalCollection.DefaultInstance`
after failing to resolve them. The archive therefore does not supply every groom
referenced by the editable character. A Persona importer must report unresolved
references and cannot claim a complete visual reconstruction from this file alone.

## 3. The editable character payload

`MC_Tina.uasset` (434,080,628 bytes) has root class `MetaHumanCharacter`, 285
names, 47 imports and 9 exports. Its names describe authored appearance fields,
not just a pipeline stub: `SkinSettings`, `HeadModelSettings`, `EyesSettings`,
`MakeupSettings`, `FaceEvaluationSettings`, `ViewportSettings`, `AssemblySettings`,
`FaceAlbedo`, `FaceNormal`, `FaceCavity`, `FaceAnimatedMaps`, `BodyAlbedo`,
`BodyNormal`, `BodyCavity`, `BodyMasks`, `Melanin`, `Redness`, `Roughness`,
`Freckles`, `Iris`, `Pupil`, `Sclera`, `Cornea`, `Dentition`, etc.

The following values were read through the UE 5.9 reflection API on a staged
copy; they are observed property values, not inferred defaults.

### Skin and texture overrides

- `preview_material_type`: `Editable`; high-resolution textures present (`true`).
- `skin_settings.desired_texture_sources_resolutions`: face albedo, normal,
  cavity and animated maps plus body albedo, normal, cavity and masks are all
  requested at `Res4k`.
- Texture material override set:
  - Face `Basecolor` → `/Game/Tina/Tex/head/Head`
  - Face `Normal` → `/Game/Tina/Tex/head/2`
  - Body `Body_Basecolor` → `/Game/Tina/Tex/Body/Body`
  - Chest `Normal` → `/Game/Tina/Tex/Body/2`
  - Body underwear mask → `/Engine/EngineResources/Black`
- `has_high_resolution_textures = true`; `high_res_body_textures_info` has 11
  body texture types and `synthesized_face_textures_info` has 9 face texture
  types. The ordinary `body_textures` and `synthesized_face_textures` maps are
  empty; this is consistent with the active source being the explicit override set.
- Skin core: `body_texture_index=1`, `face_texture_index=0`, `roughness=1.0`,
  `palm_lightness=0.75`, `palm_tint=0.5`, `palm_cavity_darkness=0.15`.
- Freckles: density 0.12, strength 0.2, saturation 0.6, tone shift 0.65, mask
  `Type2`.
- Accent redness (all other accents are 0.5): nose 0.85, under-eye 0.763,
  cheeks 0.801.

### Eyes, makeup, head and evaluation

- Both eyes: `Iris006` pattern, radial colour blend 0.837016, limbal-ring size
  0.775, softness 0.085849, global saturation 4.0, pupil dilation 0.955,
  feather 0.66, cornea size 0.185, limbus softness 0.0905, sclera custom tint
  (0.878125, 0.837268, 0.816840), transmission spread 0.03, vascularity
  intensity 0.0 and coverage 0.1.
- Makeup: foundation applied (intensity 0.1, roughness 0.1, concealer 0.1);
  eye `ThinLiner` (roughness 0.75, opacity 0.85); blush and lips set to none.
- Head model: eyelash type `LongCurl` with enabled grooms (melanin 0.3, redness
  0.28, roughness 0.25, salt-and-pepper 0.2); all dental shaping values are zero
  and the teeth/gum/plaque colours are white.
- Face evaluation: `global_delta=1.0`, `high_frequency_delta=0.0`, `head_scale=1.0`.
- Viewport settings: `Studio` environment, light rotation -43.043468, LOD0, face
  camera frame.
- Flags: `fixed_body_type=false`, `has_high_resolution_textures=true`.
- Assembly settings: `Cinematic` pipeline type, `High` quality, root directory
  `/Game/MetaHumans`, `name_override="MC_Tina"`, `bake_makeup=true`.

The main package also embeds four complete PNG streams. Each validates every
chunk CRC through `IEND` and each IHDR is 4096×4096, 8-bit RGBA (colour type 6):

| UAsset byte offset | Complete PNG bytes |
| ---: | ---: |
| 45,427,176 | 17,265,575 |
| 91,754,236 | 21,196,580 |
| 145,973,354 | 44,542,087 |
| 354,473,508 | 51,097,606 |

Sixteen further PNG signatures exist in the same package but do not form
complete CRC-valid streams. Their material roles are not established by this
probe; preserve them as opaque embedded data until decoded.

## 4. Rig and geometry: two indexed DNA 2.8 streams

The archive carries exactly two `DNA` class UAssets. Each contains one indexed
OpenRigLogic DNA generation 2 version 8 stream preceded by 2,136 or 2,238 bytes of
UAsset object data. The 11-layer table is repeated here with lengths in bytes:

| Layer | Version | Face offset:len | Body offset:len |
| --- | --- | ---: | ---: |
| `desc` | 1.1 | 187:70 | 187:43 |
| `defn` | 1.1 | 257:69,227 | 230:19,824 |
| `bhvr` | 1.1 | 69,484:3,851,876 | 20,054:30,538 |
| `geom` | 1.1 | 3,921,360:7,115,154 | 50,592:4,484,484 |
| `mlbh` | 1.0 | 11,036,514:24 | 4,535,076:24 |
| `rbfb` | 1.0 | 11,036,538:2,947 | 4,535,100:16,457 |
| `rbfe` | 1.0 | 11,039,485:1,772 | 4,551,557:8,913 |
| `jbmd` | 1.0 | 11,041,257:5,224 | 4,560,470:2,056 |
| `twsw` | 1.0 | 11,046,481:8 | 4,562,526:504 |
| `mlbe` | 1.0 | 11,046,489:20 | 4,563,030:20 |
| `dsce` | 1.0 | 11,046,509:17 | 4,563,050:17 |

- Face UAsset: `MC_Tina/Fab/MetaHuman_Casual_Shorts_01/OA_ARCJ_SHORTS/MetaHumans/Common/Face/SKM_Face_DNA.uasset`
  — DNA offset **2,136**, indexed length **11,046,526**
- Body UAsset: `MC_Tina/Fab/MetaHuman_Casual_Shorts_01/OA_ARCJ_SHORTS/MetaHumans/Alina/Body/SKM_NewMetaHumanCharacter_BodyMesh_DNA.uasset`
  — DNA offset **2,238**, indexed length **4,563,067**

Both streams end before the end of their UAsset, so an extractor must slice by
the layer table's `byte_len` and not copy to end-of-file. The extracted slices
are a byte-identical, independently checkable reference:

- `SKM_Face_DNA.dna`: SHA-256 `a57db121564c8d7b2739f664b8dd77ddc22c87ed98b3ee964a309e521eea2fed`
- `SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna`: SHA-256 `b168d79b38c1f336b370872c5deb5c54de8bdda0a5e3a9da6bbe6366292317eb`

OpenRigLogic's independent binary reader reports:

| Property | Face DNA | Body DNA |
| --- | ---: | ---: |
| File format | 2.8 | 2.8 |
| Descriptor name | `Archetype` | (empty) |
| Archetype / gender / age | 5 / 1 / 24 | 0 / 2 / 0 |
| Descriptor metadata | `archetype=Eu` | none |
| Translation / rotation units | cm / degrees | cm / degrees |
| Coordinate system | left, up, front | left, up, front |
| Rotation sequence / signs | xyz / +,+,+ | xyz / +,+,+ |
| Face winding | CCW | CCW |
| LOD count | 8 | 4 |
| DB complexity / name | `A1` / `MH.6` | `A1` / `MHB.1` |
| GUI controls | 174 | 0 |
| Raw controls | 263 | 176 |
| Joints | 870 | 342 |
| Blend-shape channels | 0 | 0 |
| Animated maps | 82 | 0 |
| Meshes across LODs | 50 | 4 |

### Face raw controls and LOD behavior

The 263 face raw controls comprise 251 `CTRL_expressions.*` controls plus 12
quaternion components: `neck_01.q{x,y,z,w}`, `neck_02.q{x,y,z,w}` and
`head.q{x,y,z,w}`. The body's 176 raw controls are all bone quaternion
components. This is why a "blendshape only" replacement cannot match MetaHuman
facial motion: face LOD0 has zero blend-shape channels yet moves joints, skin and
animated maps through a dense control-to-PSD graph.

| Face LOD | Joints in LOD | Mesh sections | Total positions | Total faces | Animated maps |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 840 | 9 | 33,845 | 32,231 | 82 |
| 1 | 617 | 9 | 18,649 | 17,551 | 82 |
| 2 | 413 | 8 | 9,283 | 8,959 | 0 |
| 3 | 301 | 7 | 3,789 | 3,653 | 0 |
| 4 | 84 | 5 | 1,796 | 1,896 | 0 |
| 5 | 70 | 4 | 788 | 888 | 0 |
| 6 | 41 | 4 | 383 | 424 | 0 |
| 7 | 26 | 4 | 211 | 218 | 0 |

LOD0 sections are `head`, `teeth`, `saliva`, `eyeLeft`, `eyeRight`, `eyeshell`,
`eyelashes`, `eyeEdge` and `cartilage`, in that order. Faces, eyes, lashes and
cartilage are separate meshes with their own LOD presence: for example, LOD4
drops saliva, cartilage, eyeEdge and eyelashes, while eyeLeft/eyeRight remain
through LOD7.

The 82 animated maps split into 41 colour + 41 normal maps across three masks:

| Namespace | Colour maps | Normal maps |
| --- | ---: | ---: |
| `head_cm1_color` / `head_wm1_normal` | 19 | 19 |
| `head_cm2_color` / `head_wm2_normal` | 10 | 10 |
| `head_cm3_color` / `head_wm3_normal` | 12 | 12 |

They exist only at LOD0 and LOD1. Names include paired left/right facial
actions such as brow raise, blink, squint and cheek raise, plus `jawOpen` on the
first two masks. This is the dynamic skin layer (colour and normal response),
separate from pose geometry.

Body LODs are 0: 30,455 positions / 30,408 faces; 1: 7,622 / 7,606; 2: 3,328 /
3,364; 3: 985 / 998, with 342, 198, 108 and 40 joints respectively. Its 342
joints and 176 raw quaternion controls are body rig data; the face and body
streams are complementary and must both be loaded.

## 5. Why the result reads as realistic

The package layers several independent systems instead of relying on one hero
asset:

1. **Separable geometry.** Head, eyes, eye shells, lash cards, teeth, saliva and
   cartilage have their own meshes and LODs. The eye and mouth look do not come
   from painted colour on a single head.
2. **Rig-driven face and skin.** 263 face channels drive 870 joints, plus 82
   colour/normal animated maps at the top two LODs. A jaw or blink changes both
   shape and skin surface, not just a weight blend.
3. **Baked + procedural skin detail.** 97 `Texture2D` and one array include
   base colour, normal, cavity, scatter and SRMF maps, separate directional pore
   tiles, pore flow/region/nose masks, microtiling, bent-normal AO, animated
   wrinkle masks and a dedicated subsurface profile. 66 material functions and
   one subsurface profile combine them. These are distinct channels; collapsing
   them into one albedo map loses most of the look.
4. **Groom-specific assets.** Three `GroomAsset` streams (97,973,798 + 48,538,606
   + 31,944,062 payload bytes), card-mesh LODs, card atlases, tangent/depth-group
   data, a per-groom skeleton and a binding all exist. Hair cards are
   fallback/game LODs, not a replacement for the authored groom at close range.
5. **Cloth is a simulation and a render mesh.** Three `ChaosOutfitAsset` and
   three `ChaosClothAsset` assets, plus Dataflow graphs and MaterialFunctions,
   carry authored garments. They are not just static skinned triangles.
6. **Identity and look settings are data.** The main character stores skin
   accent redness, freckles, iris/pupil/cornea/sclera values, makeup, eyelashes,
   dental settings, evaluation deltas and 4K override paths. A generator that
   stamps one generic face texture cannot reproduce this identity.

The package does **not** prove visual parity by itself: the optional eyebrow and
eyelash grooms are missing, the 16 non-complete PNG signatures are undecoded,
and no matched-camera render was performed in this study.

## 6. Persona ingestion plan and follow-up status

The package reader lives in `crates/foreplay-persona/src/mhpkg.rs`; the
`foreplay-persona` crate exposes `inspect_mhpkg`, `MhpkgInspection`,
`MhpkgArchiveIndex`, `DnaInterchangeIndex::find_all` and the
`inspect_mhpkg` example. It is pure Rust, `#![forbid(unsafe_code)]`, and needs
no new crate dependency.

```sh
cargo run --locked -p foreplay-persona --example inspect_mhpkg -- \
  /path/to/mc_tina.mhpkg

cargo run --locked -p foreplay-persona --example inspect_mhpkg -- \
  /path/to/mc_tina.mhpkg --json --extract-dna port_mounts/persona-mc-tina-dna
```

The extractor writes the two streams as
`SKM_Face_DNA.dna` (11,046,526 bytes) and
`SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna` (4,563,067 bytes) only to the
explicit output directory. Both are byte-identical to slices measured at offsets
2,136 and 2,238.

### Implemented in the parallel follow-up round

- **`dna_v28` metadata, raw behavior and evaluator (done, verified).** A
  clean-room `DnaV28Document::parse` decodes `desc` 1.1, `defn` 1.1, optional
  `dsce` 1.0, the complete `geom` 1.1 payloads (positions, UVs, normals, layouts, faces, skin weights, blend targets), the complete `bhvr` 1.1 raw arrays, plus `rbfb`/`rbfe`, `twsw` and `jbmd`. On the real streams it matches
  OpenRigLogic: face has 545 PSDs and 1430 sparse PSD rows/columns/values,
  7,830 joint rows, 814 columns and 122 joint groups; body has no PSDs, 3,078
  joint rows, 390 columns and 72 joint groups. `DnaV28Evaluator` reproduces the
  RBF, PSD, animated-map, Euler face joint, quaternion body joint and
  twist/swing stages: PSD-stage arrays are bit-exact; face named-control joint
  counts 3120/577/2155 (LOD0) and 89/29/55 (LOD7) match; body deterministic
  nonzero counts 1232/549/40/40 across its four LODs match. See
  [the DNA v2.8 reader](mhpkg-dna-v28.md). ML evaluation remains open.
  Blend-shape channel copy is implemented but both references have zero
  channels (`blend_shape_outputs = Some(vec![])`); the evaluator supports all
  six upstream Euler rotation orders, while the separate skinning bridge is
  still xyz-only.
- **Authored look import (done, typed).** [ue_persona_mhpkg_probe.py](../../scripts/ue_persona_mhpkg_probe.py)
  reads the loaded `MetaHumanCharacter` with Unreal reflection and writes the
  typed `foreplay.mhpkg-look/1` JSON; `MhpkgLookSpec::from_json_str` parses all
  skin, eye, makeup, head-model, face-evaluation, viewport and assembly fields.
  The captured MC Tina report is git-ignored. Only `freckles.density` maps
  exactly to `SkinComplexionParams` today (`freckle_density`); other values stay
  typed rather than being fabricated into fields Persona does not have. See
  [look-settings import](mhpkg-look-import.md).
- **Class-backed planning (done, path heuristic).** `MhpkgCharacterPlan::from_inspection`
  resolves six Fab groups, 3 groom bundles, 3 outfit bundles, face/body DNA
  roles and 97 Texture2D roles (skin 33, groom 22, outfit 32, placeholder 10,
  unknown 0) from the UAsset class records. Every bundle is class-backed, but
  membership uses the top-level Fab directory and is explicitly a heuristic;
  warnings are preserved. See [character plan](mhpkg-plan.md).
- **Groom/binding/outfit/cloth metadata (done, reflection).** The UE 5.9 probe
  loaded 12/12 assets: 5 hair groups, 278,487 curves, 3,380 guides, 11,654,684
  curve vertices, 8 LODs per group (STRANDS/CARDS/MESHES ladder), and all three
  groom bindings point source == target `SKM_MH_Groom_Head` with 100
  interpolation points. It also records material, physics, card-mesh and
  Dataflow evidence. It did **not** import strands or cloth. See
  [groom/outfit findings](mhpkg-groom-outfit-findings.md).
- **Persona Studio intake (done).** `--persona-source` on an `.mhpkg` now shows
  the class-backed summary, DNA offsets/lengths, the path-heuristic plan
  (3/3 bundles, DNA roles, texture roles), plan warning count, and the still
  required Unreal DCC Export notice. It does not claim direct renderability.
- **DNA geometry payloads materialized (done, bit-exact).** `DnaV28MeshGeometry`
  now carries every decoded mesh element: positions, UVs, normals, vertex
  layouts, faces, skin weights/joint indices and blend targets. Fingerprints
  match OpenRigLogic for all 50 face meshes and 4 body meshes: 68,744 / 42,390
  positions, 65,820 / 42,376 faces and 363,935 / 226,426 skin weights
  (face/body totals). Face mesh0 has 24,049 positions and 24,002 faces; body
  LOD0 has 30,455 positions and 30,408 faces. The real-reference gate asserts
  counts and hashes. See [DNA 2.8 reader](mhpkg-dna-v28.md).
- **Authored collection and missing references resolved (done, reflection).**
  The live `MetaHumanCharacter` exposes 11 slots and 16 collection items; 9
  items are unresolved (`wardrobe_item:null`) including six hair bindings,
  eyebrows and eyelashes. The default instance has four post-load selections:
  outfits `vivi_tt101` and `OA_ARCJ_SHORTS`, peachfuzz
  `GB_Hair_F_Ponytail_MessyWavy_01`, and character `MC_Tina`. Eyebrow and
  eyelash `WI_*` selections were removed by UE PostLoad and are captured only
  as `source:"editor_log"` evidence (the two missing optional packages).
  `MhpkgLookSpec.internal_collection`/`direct_object_references` carry the
  typed data. See [look-settings import](mhpkg-look-import.md).
- **Texture taxonomy and source pixels (done).** All 97 Texture2D assets
  loaded: 4096² 32, 2048² 14, 1024² 1, 512² 14, 32² 12, plus smaller/odd sizes;
  source formats BGRA8 76 / RGBA16 13 / G8 8; 168 material texture bindings
  (156 to 37 in-package textures). All **97 source images** were decoded
  offline from `FCompressedBuffer` (Oodle + UE delta), written as 97 RGBA PNGs
  (688.5 MiB) and re-read to verify source-pixel SHA-256 and channel min/max
  against reflection (max error 7.4e-8). `MI_Body_Baked` binds T_Body_BC/N/
  SRMF/Scatter and T_Skin_Microtiling_M; `MI_Head_Baked_LOD0` still resolves
  baked face parameters to placeholders, so the real 4K face override
  (`Tex/head/Head`, `Tex/head/2`) must be resolved through the character
  override path. Platform BC/GPU pixel format, built mip count, Texture2DArray
  slice order and exact shader math remain unverified. See
  [texture findings](mhpkg-texture-findings.md).
- **UE material/channel contract (done, graph observation).** The UE
  5.9 material graph was captured: root `MF_Skin_ScalableNormals` call chain and
  expression links; `MI_Head_Baked_LOD0`/`MI_Body_Baked` switch state; parameter
  snapshots; `T_head_wm_msk_Array` live slice order (wm1_01..04a, wm2_01..03a,
  wm3_01..02, wm13_01) and animated-map masks. Exact decoded channels:
  **`T_Body_SRMF` R=specular, G=roughness, B=metallic (constant 0), A=fuzz**;
  `T_Body_Scatter` RGB drives mean free path with anisotropy 0.0. Use Scalable
  Normals is false in saved Tina, so all `T_Pores_*` N3C/flow branches are
  defined but bypassed and FlowMap strength is 0. `T_skinMicro3_CAV` R is
  cavity; `T_Skin_Microtiling_M` R/G map to MaskA/B on body. Authored look
  `enable_texture_overrides=true`, `enable_material_overrides=false`; explicit
  face overrides `Tex/head/Head` + `Tex/head/2`, body `Tex/Body/Body` +
  `Tex/Body/2` and black underwear mask. Runtime binding root cause resolved:
  Editable preview uses transient MIDs from plugin
  `/MetaHumanCharacter/Materials/MI_Skin_Head_UI_LOD0` (parent chain to
  `M_skin_unified_UI`, 147 expressions) and `MI_Skin_Body_MHC`, not the saved
  Lookdev `M_skin_unified_baked`. UI graph has 80 texture params and source
  paths write literal `Basecolor`/`Normal`/`Cavity` + animated delta names;
  `Use Texture Override=1.0` is set for MC Tina. Baked pipeline separately uses
  `Basecolor Baked`/`SRMF Baked`/`Normal Baked`. See
  [material contract](mhpkg-material-contract.md).
- **Matched-camera UE reference + parity board (camera-only match).** The
  Persona comparison camera was reproduced in the UE FSceneView
  (`fov_y=35°`, target `(0,1.5975,0.0405)` m, yaw 2°, pitch 0.5°, fit pads
  1.02/1.00; exact computed target/eye and UE coordinate mapping in
  [UE reference](mhpkg-ue-reference.md)). `mc-tina-ue-reference-matched.png`
  and the 1280×640 side-by-side
  `mc-tina-ue-reference-matched-parity.png` (UE left, Persona textured neutral
  right) are saved. Framing is close, not pixel-identical; **lighting is not
  matched** (UE keeps thumbnail-scene lights) and the UE face reads larger in
  the parity board. The comparison visibly shows the remaining realism gap:
  real UE skin/shadows/eyes/hair vs Persona's textured clay without eye optics,
  proper material channels or hair in that tile.
- **Lighting-matched Persona parity comparison (done, approximate).** A public
  additive `PersonaStudioLightingOverride` + `render_persona_comparison_with_lighting_rgba`
  path reproduces the UE thumbnail-scene light directions/intensities and black
  background in the Persona compare camera (key L=[0.625,0.643,0.443] ×5,
  fill [0.400,0.873,−0.280] ×1, rim [−0.438,0.822,−0.365] ×0.2, ambient 1.69,
  exposure 0.28). Image-space mean luma 20.35 vs UE 20.47; lit-pixel mean
  67.8 vs 63.2. Output `mc-tina-parity-persona-matched-light.png` and
  `mc-tina-parity-light-board.png`. This narrows the lighting gap for the
  neutral camera comparator only: the comparator still has no hair/top and
  eyes are clay (is_eye=false), skin BRDF/color/shadows differ from UE. The
  default Persona render path is unchanged. See
  [visual-board notes](mhpkg-visual-board.md).
- **Groom cards + full FHairDescription strand buffers (done, C++ probe).**
  A small UE 5.9 editor commandlet built with UBT and
  `UGroomAsset::LoadHairDescription(EHairDescriptionType::Source)` extracted
  actual strand data for all 3 grooms (working load order Updo → High → Messy):
  **281,867 strands** (3,380 guides) and **11,475,378 vertices** (99,181 guide
  vertices). Prior metadata reconciles exactly: 278,487 non-guide curves,
  3,380 guides, and 11,654,684 curve vertices = 11,376,197 non-guide vertices
  + 278,487 end control points. Full position/meta dumps are in
  `port_mounts/persona-mc-tina-groom-cpp-strand-vertices.bin` (131 MiB),
  `...-strand-meta.bin`, and `...-strand-manifest.json`; guide-only binary is
  1.1 MiB. Per-groom bounds/FNV hashes, group counts and the loader format are
  in [groom C++ findings](mhpkg-groom-cpp-findings.md). Python/asset exporters
  could not reach these buffers; the C++ route did. Card StaticMeshes
  (20 cards + 6 helmets: 295,650 card vertices / 261,607 triangles) remain
  available via reflection as documented in
  [groom export findings](mhpkg-groom-export-findings.md).
- **ChaosCloth render/sim arrays extracted (done, C++ probe).** The same
  C++/UBT route loaded all 3 ChaosClothAssets and 6 collections (LODs), dumping
  126 typed blocks: **18 render patterns, 60,196 render vertices, 106,891
  render triangles, 70,564 UV components, 345,572 render bone influences** and
  17 sim patterns, 8,933 sim3D vertices, 10,302 sim2D vertices, 17,304 sim
  faces. Arrays include positions/normals/tangents/colors/indices/UVs/render
  bone weights plus sim 3D/2D positions, indices, lookup, import ids and bone
  weights. The 3 OutfitAssets match matching cloth collections. Counts: shorts
  1 LOD (6,032 v), casual outfit 4 LODs (23,324/11,662/8,163/5,831 v), tt101
  1 LOD (5,184 v). All block hashes and Python verification passed. The casual
  outfit's saved collections contain no sim geometry (hasSim=0), not
  synthesized. See [cloth C++ findings](mhpkg-cloth-cpp-findings.md).
- **Groom-guide and follower hair boards (done, limited).** The example loaded
  the 3,380 guide strands (99,181 guide vertices) as `HairStrand`s and rendered
  them via the Hero Strand pass. `mc-tina-groom-board.png` shows neutral and
  jaw-open clay vs clay+guides. Further diagnostics loaded the selected
  MessyWavy data: 715 guides (9,279 vertices), a deterministic 32,768-strand
  non-guide subset, and then **all 68,005 strands** (67,290 followers + 715
  guides, 3,115,191 vertices) by overriding the public
  `lod_budget.max_hair_strands`; all produced the same silhouette and the
  followers visibly fill the ponytail. All-followers: 640×640 tile, 97.0% lit,
  at ~2.7 s for vector assembly/upload/render inside the example (peak process
  footprint ~2.5 GB). The selected guides float above the scalp in raw source
  coordinates and were shifted −0.1382 m only for aligned boards (documented
  heuristic, not source fact). Widths/root normals/hair color are visibility
  choices; no hair cards, textures, physics or authored color. (All three
  capture grooms are alternative styles, so the combined clay tile overlays
  three, not one selected look.)
- **Full neutral character assembly (done, diagnostic).** The example assembles
  the body DNA LOD0 (30,455 positions / 32,334 layout vertices / 60,816
  triangles), face subset (30,607 layout vertices / 59,426 triangles), both
  selected ChaosCloth render meshes (`CA_ARCJ_SHORTS` 6,032 v / 10,648 tris,
  `CA_tt101` 5,184 v / 6,656 tris) and the look-selected MessyWavy guides
  (715 / 9,279 guide vertices) in one full-body camera. Total 74,157 layout
  vertices / 137,546 triangles. `mc-tina-full-body-board.png` (1280×1920) shows
  body-only → body+face → +cloth → +hair. A follow-up board replaces the
  715-guide hair with all **68,005 selected MessyWavy strands** (3,115,191
  vertices; peak process footprint ~3.9 GB, hair assembly/render ~4.9 s):
  `mc-tina-full-body-followers-board.png` compares clay/textured and
  guide/all-follower tiles. The denser hair adds visible
  forehead/temple/eyebrow/cheek and shoulder/top-strap overlaps (no collision or
  masking applied). Both cloth meshes overlap the body
  AABB and sit in expected torso bands, but **raw rest-layout cloth
  interpenetrates the body** (top/chest, shorts/hip); isolated cloth diagnostics
  prove the full garments exist. No collision solve/fit was applied. Face/body
  is an un-welded overlay and colors are flat diagnostics (no textures in this
  board). See [visual-board notes](mhpkg-visual-board.md).
- **Real UE 5.9 in-engine reference capture, hair-inclusive (done).** A custom
  `MetaHumanVisualProbe` editor commandlet assembled the preview
  (`TryAddObjectToEdit`, `RunCharacterEditorPipelineForPreview`,
  `CreateMetaHumanCharacterEditorActor`) in a transient editor world.
  The first 1280×1280 SceneCapture2D with Metal RHI rendered body/face/skin
  textures/top/shorts but **no strand hair** because UE 5.9's
  `FViewInfo::AllowGPUParticleUpdate()` excludes SceneCapture views
  (`bIsSceneCapture=true`), skipping the HairStrands guide-interpolation pass.
  Switching to an ordinary `FSceneView` via
  `FMetaHumanHairViewScene : FThumbnailPreviewScene` +
  `FSceneViewFamilyContext` rendered the brown MessyWavy strand hair. Final:
  `port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference-hair.png`
  (1280×1280, 774,563 bytes). The old no-hair capture is preserved. This is a
  real engine reference (FOV 18.0°, thumbnail-scene lights; black background),
  not a matched camera/light to the Persona boards. See
  [UE reference](mhpkg-ue-reference.md).
- **Textured full-character diagnostic (done, partial materials).** The
  full-body camera now also renders MC Tina with the authored head override
  pair (`Tex/head/Head` + `Tex/head/2`) and body override pair
  (`Tex/Body/Body` + flat `Tex/Body/2`), real layout UVs and flipped normal-map
  green. `mc-tina-full-body-textured-board.png` (1280×1920) compares untextured,
  head-textured, baked-body (`T_Body_BC`+`T_Body_N`) and override-body variants.
  `T_Body_BC`/`T_Body_N` carry baked underwear; the character's own
  `Tex/Body/Body` override is the underwear-free warm-tan skin, and its
  `Tex/Body/2` normal is a constant flat 128,128,255. Teeth/eyes and cloth stay
  flat diagnostic colors; SRMF/scatter/skin optics are not applied. The cloth
  interpenetration, un-welded face/body overlay and guide-only hair remain
  unchanged.
- **Heuristic garment seating diagnostic (not authored fit).** A local BVH
  against the 60,816 neutral body triangles pushed cloth vertices below 3.5 mm
  clearance outward. It reduced inserted-body vertices from 4,946/11,216
  (44.10%) before to 0 after, with mean moved displacement 27.63 mm and max
  81.47 mm; visual top/shorts coverage improved substantially
  (`mc-tina-full-body-fitted-board.png`). v2 (4-way midpoint subdivision up to
  3 levels; 573,092 submitted vertices / 1,107,456 triangles) lowered the
  residual to **531/1,107,456 triangle centroids inside (0.05%)** and 3,348
  below 3 mm (0.30%), at the cost of large submitted geometry and no
  convergence; an aggressive translation pass hit zero but produced 43 cm spike
  sheets and was rejected. The best non-ugly v2 board is
  `mc-tina-full-body-fitted-v2-board.png`; visible hem wedge/chest crease
  remain. `sim_positions_3d` are a same-position subset, not a fit. This is a
  diagnostic only, not Chaos simulation or authored garment fit.
- **Owned v2.8 runtime adapter (done).** `DnaV28Character` owns a
  `DnaV28Document` and exposes `from_bytes`, `evaluate`, `skin`/`skin_neutral`,
  and `evaluate_persona_output`; `evaluation_to_persona_output` maps the
  evaluator into legacy `PersonaRigOutput` (808-slot PSD vector zero-padded,
  consecutive 9-float joint outputs -> `PersonaJointDelta9`, translations
  cm→m for metre rest poses, blendshape list empty). **Bevy ECS bridge added:**
  `dna_v28_ecs::DnaV28Rig` holds `Arc<DnaV28Character>` and
  `evaluate_dirty_dna_v28_personas_system` maps `PersonaLodTier` to
  LOD0..3, reads `PersonaExpressionState.raw_expressions`, writes
  `PersonaRigOutput`, and clears only `expression_dirty`; errors leave the
  previous output untouched and retry. Body uses its leading 176 of 263 legacy
  slots. The adapter rebuilds evaluator plans per call; no self-referential
  cached evaluator. The legacy `PersonaRigSolver` Euler semantics remain
  separate for exact v2.8 skinning. See [DNA 2.8 reader](mhpkg-dna-v28.md).
- **Identity-to-plan resolution (done).** `MhpkgCharacterPlan::resolve_identity(&look)`
  maps collection object paths (stripping `.ObjectName`/subobject suffixes) to
  plan records. It resolves all 4 live MC Tina selections — 2 outfit assets
  (`vivi_tt101`, `OA_ARCJ_SHORTS`), 1 groom binding
  (`GB_Hair_F_Ponytail_MessyWavy_01`) and 1 character (`MC_Tina`) — and exposes
  the 2 log-derived missing groom selections as unresolved. 11 slots, 16
  collection items (7 resolved / 9 unresolved). Path-heuristic bundle grouping
  remains separate from this identity layer.
- **First matched-camera clay board.** `persona_mc_tina_clay` decoded and
  rendered real MC Tina LOD0 head geometry (24,049 positions, 24,002 faces,
  48,004 triangles; selected 59,426-triangle head+teeth+eyes subset) through
  the same Persona comparison camera/lights/clay as Dario and Ellis neutral
  library busts. The 1280×1280 board is at
  `port_mounts/persona-mc-tina-visual-board/mc-tina-clay-board.png` (ignored).
  [Visual-board notes](mhpkg-visual-board.md) record bounds, coordinate
  conversion (mirror X, cm→m), winding and caveats.
- **FK/LBS skinning + posed clay board (done).** `dna_v28_skin::skin_dna_v28`
  applies neutral joint transforms + evaluator joint outputs with parent-first
  FK, linear blend skinning and inverse-transpose normals. Neutral, blink,
  smile and jaw-open poses across all 9 face LOD0 meshes match the OpenRigLogic
  skin oracle within **4.77e-7–5.96e-7 m** after preview conversion; 33,845
  vertices/persona pose. The 1280×1280 posed board
  (`mc-tina-posed-clay-board.png`) shows 12,519 blink-moved, 22,788 smile-moved
  and 23,307 jaw-open-moved vertices; no detached geometry or obvious
  interpenetration at 640 px. This is real skinned geometry, not textured/
  skin-shading/groom parity.
- **Textured face preview (done, limited material set).** The same example now
  loads the authored 4K `Tex/head/Head` albedo and `Tex/head/2` normal PNGs,
  uses the real per-layout UVs and GL-green-inverted normal map, and renders a
  2×2 neutral/jaw-open clay-vs-textured board (`mc-tina-textured-board.png`).
  Only the head has albedo/normal; teeth/eyes remain clay, SRMF is the constant
  placeholders and there is no skin optics/SSS integration from authored
  settings. It is a real textured geometry preview, not final appearance.

### Remaining, not silently claimed

1. **Main animated scene integration.** `DnaV28Character` and
   `dna_v28_ecs::DnaV28Rig` now provide owned runtime + Bevy ECS dirty
   evaluation (tier→LOD, `PersonaRigOutput` writes, error retry). There is not
   yet a full main-game scene that uses the new ECS system for rendering; the
   legacy `PersonaRigSolver` Euler convention is not rewritten for exact v2.8
   skinning. Full material sampling/multiple LOD sections/body+eye materials
   and final grooming/clothing assembly remain to be wired. ML evaluation
   remains unimplemented (zero ML controls in both references; empty `mlbh`/
   `mlbe` bodies). Blend-shape channel copy is implemented, but both references
   have zero channels; the evaluator supports all six Euler rotation orders.
   The separate FK/LBS skinning bridge is still explicitly xyz-only.
2. **Final material binding and renderer parity.** Runtime UI material binding
   is resolved (transient `MI_Skin_Head_UI_LOD0` / `MI_Skin_Body_MHC` MIDs from
   the plugin UI graph, logical final 9-face/11-body texture set). Minor
   unresolved points remain: `Cavity_Chest VT` helper name absent from the UI
   material params, actual transient UTexture2D identities for non-overridden
   high-res slots not enumerated, and a full build-pipeline output was not run.
   Final GPU/BC format, built mip chains, full N3C blend algebra and runtime
   animated weights are still unobserved. Renders use head/body override
   albedo+normal plus constant placeholder SRMF; eyes/teeth/cloth are not fully
   textured.
3. **Final groom/cloth assembly.** Groom FHairDescription buffers and
   ChaosCloth render/sim arrays are extracted and verified; guide-only, a
   32,768-subset and all 68,005 MessyWavy strands render. Other grooms are not
   imported, and there are no cards/authored widths or final outfit
   material/bone binding into the scene. Cloth seating remains a heuristic; the
   casual outfit's saved collections have no sim geometry. Card entries still
   have a few null/Source-description gaps (not proof of absence).
4. **Visual parity is not yet proven.** Clay, posed, textured, follower-hair
   and full-body boards compare MC Tina with Dario/Ellis clay under one
   camera/lights; a real UE 5.9 hair-inclusive reference capture now exists
   and a camera-matched UE capture / side-by-side parity board has been made
   (`mc-tina-ue-reference-matched-parity.png`). An additive Persona lighting
   override now approximates the UE thumbnail lights and black background
   (`mc-tina-parity-light-board.png`, luma 20.35 vs 20.47), but it is an
   image-space approximation for the neutral comparator: no hair/top in that
   tile, eyes are clay (`is_eye=false`), and skin BRDF/color/shadow shapes still
   differ. Framing is only close. The parity board visibly shows the remaining
   realism gap: real UE skin/shadows/eyes/hair vs Persona's textured clay without
   eye optics, proper material channels or hair in that tile. A heuristic cloth seating pass reduces
   vertex-level interpenetration (v2 residual 0.05% centroids inside), but
   triangle-level penetration and visible creases/hem wedge remain; it is not
   Chaos simulation/authored fit. The assembly also has an un-welded face/body
   overlay, heuristic hair seat/widths, no authored hair color, and flat
   cloth/teeth/eye colors. SRMF/scatter/skin optics and final material sampling
   are unresolved. Current [face-library notes](face-library.md) still record
   eyelid/mouth anatomy and groom calibration gaps.

Licensing: these are reference bytes from a local Fab package. Extracted DNA and
textures belong in an ignored reference directory (`port_mounts/`), not in
tracked assets or distributable bundles. The clean-room path is to reproduce
the schema and evaluator behavior, then use Persona-owned MHR-derived topology,
skin textures, grooms and garments.

## 7. Reproduction details

`scripts/persona_dna_probe.cpp` is the expanded offline OpenRigLogic driver used
for the metadata and control-name table. Build it against the upstream static
library and run it on an extracted `.dna` file:

```sh
c++ -std=c++17 -O2 -I "$OPENRIGLOGIC_SRC/include" \
  scripts/persona_dna_probe.cpp "$OPENRIGLOGIC_BUILD/libriglogic413_5_2.a" \
  -o "$OPENRIGLOGIC_BUILD/persona_dna_probe"
"$OPENRIGLOGIC_BUILD/persona_dna_probe" SKM_Face_DNA.dna --names
```

The same stream can be checked by Persona's Rust layer-table reader, or by the
DNA 2.8 metadata/behavior reader:

```sh
cargo run --locked -p foreplay-persona --example inspect_dna -- \
  port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna
cargo run --locked -p foreplay-persona --example inspect_dna_v28 -- \
  port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna
```

The class-backed plan and the full local reference gate are:

```sh
cargo run --locked -p foreplay-persona --example inspect_mhpkg_plan -- \
  port_mounts/persona-mc-tina-inspection.json
cargo test --locked -p foreplay-persona --test mhpkg_mc_tina_reference -- --nocapture
```

`mhpkg_mc_tina_reference` skips gracefully when the local package and look JSON
are absent; on this host it validates the complete 282-member ZIP64 inventory,
the 22-class plan, both DNA 2.8 decoders (metadata + raw behavior) and the
authored look-spec import.

UE 5.9 was used only to read explicit authoring properties with
`get_editor_property` after loading `/Game/Tina/MC_Tina`; no reference asset
was imported, saved or modified. The UE load emitted the two missing optional
groom warnings quoted above. The follow-up probe scripts
`scripts/ue_persona_mhpkg_probe.py` and
`scripts/ue_persona_mhpkg_groom_outfit_probe.py` are reflection-only as well;
their outputs are git-ignored under `port_mounts/`.

## 8. Local verification receipt

These checks were run on the local worktree after the parallel follow-up and
integration:

- `cargo test --locked -q -p foreplay-persona --all-targets` — **119 library
  tests** and the **`mhpkg_mc_tina_reference` integration gate** passed.
- The reference gate reads the real 1.4 GB package, validates 282 entries / 280
  UAssets / 22 classes, checks the 3 groom + 3 outfit plan, parses both DNA
  streams, verifies every geometry-category fingerprint against OpenRigLogic,
  runs the DNA 2.8 evaluator against named face and body effect counts, parses
  the captured look JSON, resolves the 4 live collection selections and 2
  log-derived missing references, and skips cleanly on a machine without the
  ignored local references.
- `cargo test --locked -q -p foreplay-editor --lib persona_studio::source_intake::tests`
  — **8 tests passed**; the Studio mhpkg report includes the plan summary.
- `cargo run --locked -q -p foreplay-persona --example inspect_mhpkg_plan -- port_mounts/persona-mc-tina-inspection.json`
  — resolved 3 groom bundles, 3 outfit bundles, 6 Fab groups and texture roles
  skin 33 / groom 22 / outfit 32 / placeholder 10 / unknown 0.
- `cargo run --locked -q -p foreplay-persona --example evaluate_dna_v28 -- port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna --lod 0 --pose deterministic`
  — reported 263 raw, 545 PSD, 18 RBF controls and 7,830 joint outputs.
- `cargo run --locked -q -p foreplay-persona --example skin_dna_v28 -- port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna --lod 0 --pose jaw-open`
  — neutral/blink/smile/jaw-open 33,845-vertex face skinning within
  4.77e-7–5.96e-7 m of the OpenRigLogic exporter.
- `cargo run --locked -p foreplay-render --example persona_mc_tina_clay`
  — rendered all MC Tina boards on Apple M5 Metal (hardware accelerated):
  neutral clay, four body/facial poses, textured head, 3,380-guide hair,
  neutral full-body and textured full-body assemblies. The output directory
  contains the individual tiles plus boards; prior board hashes stayed stable.
- The offline texture decoder verified **97/97** source PNGs (688.5 MiB) and
  the C++ UE probes extracted 281,867 groom strands / 11,475,378 vertices plus
  60,196 cloth render vertices / 106,891 cloth triangles; their SHA/FNV and
  bounds checks are recorded in the corresponding port_mounts JSON.
- Clippy reports no diagnostics for the new or changed persona/MHPKG modules;
  pre-existing unrelated warnings elsewhere in the workspace remain.
