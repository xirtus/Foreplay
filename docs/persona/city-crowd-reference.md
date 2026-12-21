# City Sample Crowds — local UAsset reference inventory

**Takeaway.** City Sample Crowds is a large **baked Unreal asset** crowd pack,
not an editable MetaHumanCharacter project. It supplies 12 face identities
(six male-labelled, six female-labelled), two sexes × three body-weight tiers
(`NormalWeight`, `OverWeight`, `UnderWeight`) with the same garment variant
list at every tier, 21 `GroomAsset` packages (19 distinct hair/beard/mustache
style names) with 120 pre-built groom bindings, and shared hair, skin, eye,
teeth and clothing textures. It is useful for body/hair/outfit coverage and
for negative tests that detect the difference between baked MetaHuman-derived
assets and editable DNA characters. It has **no `MetaHumanCharacter` asset,
no body DNA, and no editable character graph**; the only DNA is two embedded
legacy-signature streams inside each of the 12 face `SkeletalMesh` packages.

## Provenance and boundary

| Item | Value |
| --- | --- |
| Source listing | <https://www.fab.com/listings/5f481d73-afb1-4d94-ba6e-7cabf5d296fa> |
| Original Fab library folder | `City Sample Crowds-903037e9` |
| Local root | `/Users/xmacbookm5/Projects/persona/city-crowd-reference/CitySampleCrowd` |
| Sibling provenance note | `/Users/xmacbookm5/Projects/persona/city-crowd-reference/README.md` |
| Relocation | From the Epic Fab cache on 2026-12-20 before removing the launcher caches |
| Size | **1,434 files / 6,505,136,712 bytes (6.1 GB)**: 1,433 `.uasset` + 1 `.umap` |
| License boundary | **Reference/calibration only. Do not redistribute, ship in GPL bundles, or treat as MIT/Apache. Check the Fab license before other use. No AI training use.** |

This is **City Sample Crowds**, the older Epic/Fab crowd pack — not the newer
MetaHuman Crowd Sample.

## Method — read-only loose-UAsset inventory

The corpus has no `.uproject` and is not an `.mhpkg` ZIP. The existing
`foreplay-persona::mhpkg` reader is ZIP-based and therefore does **not** open
these loose packages as mhpkg; the existing UAsset header parser in
[`ue_deep_uasset_scrape.py`](../../scripts/ue_deep_uasset_scrape.py) does parse
them. I added
[`city_crowd_inventory.py`](../../scripts/city_crowd_inventory.py), which reuses
`parse_uasset_binary` to read the package summary, name map, import map and
export map for every file. It opens files read-only, never executes UAsset
payloads and never writes inside the reference root.

```sh
python3 scripts/city_crowd_inventory.py \
  /Users/xmacbookm5/Projects/persona/city-crowd-reference/CitySampleCrowd \
  --out docs/persona/city-crowd-reference-inventory.json
```

[`city-crowd-reference-inventory.json`](city-crowd-reference-inventory.json)
records every file's path, byte size, root export class and SHA-256 plus the
aggregates below. The canonical manifest digest over all
`relative-path<TAB>bytes<TAB>sha256` rows is
`dfaa0f522b48bcf2bd4a384b35c0760b26b871d392f2241b25e3362cec8362cd`.
**All 1,434 files are byte-unique** (no whole-file duplicate content).
Every package header has the same version triple: legacy `-8`, UE4 `522`, UE5
`1004` (the UE5 package version field), and every package parses. No engine
release string was present in the name maps.

A metadata-only REA process capture of the same script (`--no-hash --no-files`)
returned exit 0 and printed `files: 1434 bytes: 6505136712`; its Evidence ID is
`ev_c89f89956e1b0ce562abbc0f949462e06da49da32eea7cfb4d6b6d119cdea551` and
the exported bundle is
[`city-crowd-reference-rea-evidence.json`](city-crowd-reference-rea-evidence.json).
That capture selected no filesystem observation paths (its filesystem effects
remain unknown) and did not compute hashes; the SHA-256 manifest from the
full local run is the digest evidence.

**Limits of this evidence.** The script reads package structure only: class
names, name-map strings, import/export references. It does not decode arbitrary
property payloads, DNA layers, vertex buffers or rendering. In particular,
geometry counts, LOD counts and joint counts from the static header are
reported only where a separate Unreal Editor 5.9 load measured them (see
"Unreal 5.9 load check" below); otherwise they remain explicitly unknown.
The pack is old enough that loading it in UE 5.9 is **not** proof that its
in-engine behavior matches the version it was authored for.

## Inventory by package class and path

### Root export classes (all 1,434 packages)

| Primary class | Count | | Primary class | Count |
| --- | ---: | --- | --- | ---: |
| `Texture2D` | 520 | | `SkeletalMesh` | 135 |
| `MaterialInstanceConstant` | 233 | | `StaticMesh` | 139 |
| `AnimSequence` | 151 | | `GroomBindingAsset` | 120 |
| `GroomAsset` | 21 | | `PoseAsset` | 28 |
| `Material` | 18 | | `MaterialFunction` | 16 |
| `UserDefinedStruct` | 15 | | `PhysicsAsset` | 8 |
| `Blueprint` | 5 | | `AnimBlueprint` | 4 |
| `ControlRigBlueprint` | 4 | | `Skeleton` | 3 |
| `UserDefinedEnum` | 3 | | `SubsurfaceProfile` | 3 |
| `SkeletalMeshLODSettings` | 2 | | `MaterialParameterCollection` | 2 |
| `World` (`.umap`) | 1 | | `Texture2DArray` | 1 |
| `ControlRigShapeLibrary` | 1 | | `BP_CrowdCharacterDataAsset_C` | 1 |

### Path / role totals

| Role (path rule) | Files | Bytes | Classes / composition |
| --- | ---: | ---: | --- |
| Face meshes (`Character/<sex>/<id>/Face`) | 12 | 1,099,366,204 | 12 `SkeletalMesh` |
| Body/outfit meshes (`<sex>/<tier>/Meshes`) | 123 | 807,081,922 | 123 `SkeletalMesh` |
| Body/outfit textures (`<sex>/<tier>/Textures`) | 132 | 971,832,306 | 132 `Texture2D` |
| Body/outfit materials (`<sex>/<tier>/Materials`) | 42 | 1,647,087 | 42 `MaterialInstanceConstant` |
| Per-tier body rig (`<sex>/<tier>/Rig`) | 6 | 212,712 | 6 `PhysicsAsset` |
| Identity hair (`<sex>/<id>/Hair`) | 157 | 417,701,528 | 21 `GroomAsset`, 114 `StaticMesh`, 22 `Texture2D` |
| Groom bindings (`<sex>/GroomBindings`) | 120 | 303,940 | 120 `GroomBindingAsset` |
| Shared (`Character/Shared`) | 415 | 1,462,347,103 | 298 `Texture2D`, 44 MI, 16 Material, 16 MaterialFunction, 4 ControlRig BP, 3 Skeleton, 3 SubsurfaceProfile, 2 LOD settings, 2 PhysicsAsset, 2 AnimBP, 1 `Texture2DArray`, 1 data asset, etc. |
| Identity materials + textures | 146 | 8,323,413 | 134 `MaterialInstanceConstant`, 12 `Texture2D` |
| Sex-shared rig / poses / textures | 68 | 302,208,154 | 28 `PoseAsset`, 28 `AnimSequence`, 10 `Texture2D`, 2 `AnimBlueprint` |
| Animations (`Character/Anims`) | 123 | 379,808,463 | 123 `AnimSequence` |
| Accessories (`Character/Accessories`) | 79 | 896,949,845 | 22 `StaticMesh`, 12 MI, 45 `Texture2D` |
| Maps | 6 | 155,745,410 | 1 `World` (`CitySampleCrowd_LVL.umap`), 1 `StaticMesh`, 1 `Texture2D`, 2 Material, 1 MI |
| Blueprints | 3 | 1,595,117 | 3 `Blueprint` (`BP_CrowdCharacter`, `BP_CrowdCharacterDataAsset`, `BPI_CrowdCharacter`) |
| Asset guidelines | 2 | 13,508 | 2 `Blueprint` (RigLogic, VT static lighting) |

The 123 animation files in `Character/Anims` are the 6 facial clips, 1
`HandsClosed_MetaHuman`, 15 loose `Character/Anims/Loco` clips and six loco
sets (FTN 22, FTO 14, FTU 14, MTN 18, MTO 16, MTU 17). A further 28
`AnimSequence` files live beside the 28 `PoseAsset` files in
`Character/{Male,Female}/Rig/Poses` (14 of each per sex), giving 151
animations total.

### Character identities and local hair assets

The 12 identities are anonymous path labels (`m_001`–`m_006`, `f_001`–`f_006`),
not named people. No age, ethnicity or measured demographic field was present
in the parsed name maps; the sex label is only the folder name. Each identity
has one own face SkeletalMesh of ~91.6 MB and its own local hair asset
packages. Local grooms are **not** a fixed individual look: every male identity
has bindings to all 14 male-set styles and every female identity to all 6
female-set styles.

| Identity | Face (all `*_nrw_FaceMesh`) | Local hair groom(s) | Local facial-hair groom(s) | Groom bindings |
| --- | --- | --- | --- | ---: |
| `m_001` | `Character/Male/m_001/Face/m_001_nrw_FaceMesh.uasset` | `Hair_S_AfroFade` | `Beard_S_Stubble`, `Mustache_S_Stubble` | 14 |
| `m_002` | `Character/Male/m_002/Face/m_002_nrw_FaceMesh.uasset` | `Hair_S_CurlyFade`, `Hair_S_Messy` | `Beard_S_Full`, `Mustache_L_Messy` | 14 |
| `m_003` | `Character/Male/m_003/Face/m_003_nrw_FaceMesh.uasset` | `Hair_M_SideSweptFringe` | `Goatee_S_ChinStrap`, `Mustache_L_Wavy` | 14 |
| `m_004` | `Character/Male/m_004/Face/m_004_nrw_FaceMesh.uasset` | `Hair_S_BuzzCut`, `Hair_S_PulledBack` | `Mustache_S_ChinStrap` | 14 |
| `m_005` | `Character/Male/m_005/Face/m_005_nrw_FaceMesh.uasset` | — (no local groom) | — | 14 |
| `m_006` | `Character/Male/m_006/Face/m_006_nrw_FaceMesh.uasset` | `Hair_S_HairLoss` | — | 14 |
| `f_001` | `Character/Female/f_001/Face/f_001_nrw_FaceMesh.uasset` | `Hair_S_Coil` | — | 6 |
| `f_002` | `Character/Female/f_002/Face/f_002_nrw_FaceMesh.uasset` | `Hair_S_Pixie` | — | 6 |
| `f_003` | `Character/Female/f_003/Face/f_003_nrw_FaceMesh.uasset` | `Hair_S_LowPonytail`, `Hair_S_Updo` | — | 6 |
| `f_004` | `Character/Female/f_004/Face/f_004_nrw_FaceMesh.uasset` | `Hair_S_Updo` | — | 6 |
| `f_005` | `Character/Female/f_005/Face/f_005_nrw_FaceMesh.uasset` | `Hair_M_BobCurly` | — | 6 |
| `f_006` | `Character/Female/f_006/Face/f_006_nrw_FaceMesh.uasset` | `Hair_S_Messy` | — | 6 |

Binding names follow
`GB_<identity>_nrw_FaceMesh_<style>`; e.g.
`Character/Female/GroomBindings/GB_f_001_nrw_FaceMesh_Hair_M_BobCurly.uasset`
imports both `f_001` and the `f_005` source groom. All 120 binding packages
resolve; their imports reference 32 existing packages and there are 0 missing
targets. `Hair_S_Messy` has two groom packages (m_002, f_006), so it has 12
bindings; every other style has 6.

### Body weight tiers and outfit variety

The pack has **six body families**: two sexes × three tiers. Every tier has
its own `_body` mesh and `_base` mesh plus the same per-sex garment-variant
names. **The face meshes are per identity, not per tier**: the data layout
offers 6 faces per sex and 3 bodies per sex to compose, but does not encode a
fixed one-identity-to-one-weight pairing.

| Sex | Tier | `SkeletalMesh` in tier | Garment mesh variants | Tier `MaterialInstanceConstant` | Tier `Texture2D` |
| --- | --- | ---: | ---: | ---: | ---: |
| Male | `NormalWeight` | 22 | 20 | 17 | 55 |
| Male | `OverWeight` | 22 | 20 | 8 | 25 |
| Male | `UnderWeight` | 22 | 20 | 1 | 0 |
| Female | `NormalWeight` | 19 | 17 | 12 | 45 |
| Female | `OverWeight` | 19 | 17 | 3 | 7 |
| Female | `UnderWeight` | 19 | 17 | 1 | 0 |

The garment variant set is **identical across all three tiers of a sex**
(verified by comparing the name lists):

- **Male, 20 variants:** `buttonDown`, `buttonDown_blazer`, `buttonDown_tie`,
  `buttonDown_tie_blazer`, `buttonDown_tie_vest`,
  `buttonDown_tie_vest_blazer`, `buttonOpen`, `buttonOpen_blazer`, `crewneck`,
  `crewneck_blazer`, `jeans`, `jeansLong`, `jeansLong_belt`, `jeans_belt`,
  `loafers`, `oxfords`, `slacks`, `slacks_belt`, `turtleneck`,
  `turtleneck_blazer`.
- **Female, 17 variants:** `buttonDown`, `buttonDown_blazer`, `buttonOpen`,
  `buttonOpen_blazer`, `dressFlats`, `jeans`, `jeans_belt`, `loafers`,
  `oxfords`, `scoopneck`, `scoopneck_blazer`, `scoopneck_croppedJacket`,
  `skirt`, `slacks`, `slacks_belt`, `turtleneck`, `turtleneck_blazer`.

So there are **37 distinct named garment variants** (20 male + 17 female),
instantiated in all three tiers for a total of 111 clothing `SkeletalMesh`
packages (plus 6 `_body` and 6 `_base` = 123). This is a real layered business
casual/office template (blazer, tie, vest, belt, slacks, jeans, shoes,
turtleneck, skirt, dress flats, scoop-neck, cropped jacket). There are no
Chaos Cloth / cloth assets in the class inventory; garments are separate
skinned meshes, not a simulated cloth graph.

`Character/Shared/Textures` and `Character/Shared/Materials` supply shared
texture definitions (see "Texture sharing" below), so material and texture
counts per tier are not a measure of unique appearance variants.

**Accessories:** 22 `StaticMesh` packages normalized to 11 item kinds —
`backpackA/B`, `briefcaseA/B/C`, `cupA/B`, `phoneA`, `purseA/B/C` — plus 12
material instances and 45 textures. The backpacks have sex/weight variants
(`m_nrw_`, `m_ovw_`, `m_uvw_`, `f_nrw_`, `f_ovw_`, `f_unw_`), while the
briefcases/cups/phone/purses are generic. The sample root assets include
`Character/Accessories/backpackA.uasset` and
`Character/Accessories/phoneA.uasset`.

## What kind of data is actually present

### Editable DNA or baked assets?

**Baked assets; not editable MetaHumanCharacter DNA assets.**

- No package's export class is `MetaHumanCharacter`; the string
  `MetaHumanCharacter` occurs in no parsed name map or import. There are no
  `.mhpkg` ZIP members, `.dna` files, `DNA` `.uasset` packages or body DNA
  streams.
- The character content is Unreal skeletal-mesh/groom asset data:
  **135 `SkeletalMesh`**, **139 `StaticMesh`**, **21 `GroomAsset`**,
  **120 `GroomBindingAsset`**, **3 `Skeleton`**, **8 `PhysicsAsset`**,
  **28 `PoseAsset`**, **4 `ControlRigBlueprint`**, **4 `AnimBlueprint`** and
  **2 `SkeletalMeshLODSettings`**.
- Every one of the **12 face `SkeletalMesh`** packages has one export whose
  class resolves to `DNAAsset` (object name `DNA`). Inside each face package
  I found **two distinct `DNA\0` + bytes `02 00 01 00` streams** (if read as
  little-endian major/minor: 2.1; the same four bytes read big-endian would
  be 512.1). The two streams are not byte-identical to each other. A global
  scan found these 24 streams only in the 12 face packages — **zero** in the
  123 body/outfit SkeletalMeshes or any other file.
- All 12 faces contain the same DNA file-name string,
  `../../../Collaboration/MetaHumanTool/Plugins/CharacterParts/Content/Face/DNA/NeckCharacters/neck_f_med_nrw_LF.dna`;
  this matches the shared character-tool source path, not a per-identity DNA
  name. Do not infer identity from it.
- The repo's current DNA readers target 2.5 / 2.8 profiles
  ([`dna_v28`](mhpkg-dna-v28.md), [`dna_codec`](../../crates/foreplay-persona/src/dna_codec.rs)).
  These 2.1-signature streams were **not decoded or round-trip tested** here.
  Treat them as an open compatibility probe, not as editable character DNA.

### Skeleton, morph targets and LOD-related assets

- **3 `Skeleton` packages** in `Character/Shared/Rig`:
  `Face_Archetype_Skeleton`, `metahuman_base_skel`, `SK_Base`. Import edges:
  the 12 face meshes import `Face_Archetype_Skeleton`; the six `_body`
  meshes import `metahuman_base_skel`; the 117 `_base`/garment SkeletalMeshes
  import `SK_Base`.
- **24 `MorphTarget` exports total**, all in face meshes: **2 per face**
  (`Frosty_ovw`, `Frosty_unw`). No body/outfit `SkeletalMesh` has a
  `MorphTarget` export. Each face name map also contains **860
  `FACIAL_*` names** (e.g. `FACIAL_C_12IPV_AdamsA1`,
  `FACIAL_L_12IPV_EyeCornerO2`); these are name-table feature entries, not
  860 morph-target exports. The face `SkeletalMeshLODSettings` package
  repeats many of these names in its `BoneList`.
- **2 `SkeletalMeshLODSettings`**: `Crowd_LODSettings` (body/outfit) and
  `Face_Crowd_Archetype_LODSettings` (face). Their name maps contain
  `LODGroups`, `ScreenSize`, `NumOfVertsPercentage`, `MaxNumOfVerts`,
  `BoneList`, etc.; header-only parsing cannot turn those into authoritative
  per-mesh LOD counts.
- **8 `PhysicsAsset`**: `PA_Base` and `Face_Archetype_Physics` shared +
  one per `(sex, tier)` body. **28 `PoseAsset`** = 14 limb poses per sex
  (calf, clavicle, foot, hand, lowerarm, thigh, upperarm; left/right), each
  with a sibling `*_anim` `AnimSequence`.
- **Animations:** 151 `AnimSequence`, of which 123 are under
  `Character/Anims` and 28 are the limb pose anims. `Facial` has 6 clips
  (`Crowd_Angry` etc.), the loco sets cover forward/back/turn direction
  variants (FT/MT × N/O/U sets). **4 `AnimBlueprint`**: two crowd/head
  blueprints and one per sex.

The LODs, vertex/triangle counts and joint counts measured by the optional UE
5.9 load check are recorded in the next section; if that section is absent,
they were not measured and must not be inferred from the file names alone.

### Grooms, hair cards, eyebrows and facial hair

- **21 `GroomAsset` packages → 19 distinct style names**: 12 hair styles and
  7 facial-hair styles. `Hair_S_Updo` and `Hair_S_Messy` each have two
  packages (different folders and different bytes), so 21 packages / 19 names.
- Hair-only style names: `Hair_M_BobCurly`, `Hair_M_SideSweptFringe`,
  `Hair_S_AfroFade`, `Hair_S_BuzzCut`, `Hair_S_Coil`, `Hair_S_CurlyFade`,
  `Hair_S_HairLoss`, `Hair_S_LowPonytail`, `Hair_S_Messy`, `Hair_S_Pixie`,
  `Hair_S_PulledBack`, `Hair_S_Updo`.
- Facial-hair style names: `Beard_S_Full`, `Beard_S_Stubble`,
  `Goatee_S_ChinStrap`, `Mustache_L_Messy`, `Mustache_L_Wavy`,
  `Mustache_S_ChinStrap`, `Mustache_S_Stubble`.
- **114 hair `StaticMesh` packages**: 75 `*_CardsMesh_Group0_LOD0..4`
  (`14` card sets × 5 LODs; `Hair_S_Updo` has two sets) and 39 helmet-card
  meshes (13 sets × LOD 5–7). The GroomAsset name maps include
  `HairGroupsCards`, `HairCardsGeometrySettings`, `HairCardsTextureSettings`
  and `EGroomGeometryType::Cards`; the groom references its external
  `CardsMesh_Group0_LOD*` and helmet static meshes. This is the card-mesh
  crowd path, not a new editable MetaHuman groom; I did not decode the
  nested groom property payload to count guides/strands or confirm its
  active geometry enum value.
- **120 `GroomBindingAsset`** = 6 male identities × 14 styles (7 hair + 7
  facial) + 6 female identities × 6 hair styles. All bindings' imported
  package paths exist (0 missing) and bindings reuse groom assets across
  identity folders (e.g. `GB_f_001…Hair_M_BobCurly` imports the `f_005`
  groom and both `f_001` and `f_005` face meshes).
- **Brows/lashes are textures only in this inventory.** There are 10
  eyebrow baked-texture packages and 5 eyelash card texture sets under
  `Character/Shared/Textures/Hair/` (for example
  `…/Eyebrows_M_Thick_baked/Eyebrows_M_Thick_baked.uasset` and
  `…/Eyelashes_L_SlightCurl_Cards/…Coverage.uasset`), but no `GroomAsset`
  named Eyebrow or Eyelash and no binding for one among the 120. Do not
  count brows/lashes as a groom-style matrix until they are resolved.

### Texture inventory and sharing

**520 `Texture2D` + 1 `Texture2DArray` = 521 texture assets.** The
`Texture2DArray` is
`Character/Shared/Materials/Clothing/Textures/Patterns/Array/T_ShirtPattern_Array.uasset`.

| Texture category (by path) | Count | Meaning |
| --- | ---: | --- |
| `Character/Shared/Textures/Hair/` | 128 | shared hair card atlases, `*_baked`, eyebrow/eyelash textures: 53 texture subdirectories = 38 hair/beard/mustache groups + 10 eyebrow + 5 eyelash |
| `Character/Shared/Textures/` (other) | 67 | shared skin/eye/teeth/brow masks, anim masks, artist-delight makeup/freckles, atlases, neck masks, roughness-region masks, default textures |
| `Character/Shared/Materials/…` | 104 | shared clothing fabric/pattern/leather textures and shared material textures |
| `<sex>/<tier>/Textures/` outfit | 132 | per-weight-tier outfit texture packages (most on NormalWeight) |
| identity `Hair/` local | 22 | e.g. `Hair_S_CurlyFade` depth/tangent/opacity/baked textures stored beside the groom |
| identity `Textures/` LOD-normal | 12 | one `*_nrw_LODnormals` texture per identity |
| sex-shared `Textures/` | 10 | 5 per sex |
| `Character/Accessories/Textures/` | 45 | backpack/briefcase/cup/phone/purse textures |
| `Maps/HDRI_SFCorner` | 1 | map environment texture |
| **Total** | **521** | 520 `Texture2D` + 1 `Texture2DArray` |

**Sharing is package-path sharing, not duplicate files.** All 1,434 files have
unique content, so there are no duplicate texture files to dedupe. There are
**299 shared texture definitions** under `Character/Shared/…` (195 under
`Shared/Textures` and 104 under `Shared/Materials`); **292 of them are
referenced by at least one package's package-import edge and 7 are
unreferenced**. The shared texture subareas are: Hair 128, Clothing 88,
MetaHuman 16, AnimMasks 10, Teeth 9, ArtistDelights 8, Default 8,
RoughnessRegionsMasks 7, Atlases 5, Surfaces 4, NeckMasks 2, top-level
Textures 14. Highest-reference shared texture packages include
`DefaultTexture_VT` (82 importing packages), `FlatNormal_VT` (75),
`DefaultTexture_Linear_VT` (74), `T_FlatNormal` (73),
`DefaultTexture` (73) and `1x1_BakedGroomTextureBase` (68). Example shared
hair path: `Character/Shared/Textures/Hair/Hair_S_Coil/Hair_S_Coil_Attribute.uasset`.

### Maps, data and blueprints

- **Maps:** one `World` (`Maps/CitySampleCrowd_LVL.umap`, 155.7 MB total maps
  directory) plus five support assets: `HDRI_SFCorner` (143 MB `Texture2D`),
  `M_Grey18`, `M_SkyDome`, `MI_SkyDome`, `SM_SphereReversed`.
- **Blueprints:** `Blueprints/BP_CrowdCharacter.uasset`
  (`Blueprint`, parent `SkeletalMeshActor`; 732 exports, 823 names: mesh/outfit
  accessor, hair/beard/accessory/material parameters),
  `Blueprints/BP_CrowdCharacterDataAsset.uasset` (parent `PrimaryDataAsset`)
  and `Blueprints/BPI_CrowdCharacter.uasset` (`Blueprint Interface`).
- **Data asset:** `Character/Shared/Data/CrowdCharacterDataAsset.uasset`
  has root class `BP_CrowdCharacterDataAsset_C` and name strings for
  `CrowdGenderDefinition` (`Male`/`Female`), `NormalWeight`, `OverWeight`,
  `UnderWeight`, `CrowdHairDefinition`, `CrowdHairColorDefinition`,
  `CrowdOutfitDefinition`, `CrowdAccessoryDefinition`, `CrowdBodyOutfitDefinition`
  and `CrowdPatternInfo`. `CrowdBodyType`, `CrowdSkeleton` and
  `CrowdPatternUsage` are UserDefinedEnum packages. This is the pack's own
  crowd-simulation configuration surface, not an authored individual look.
- No `.mhpkg`-style look JSON or CharacterDocument/receipt was present. The
  inventory is of Unreal assets, not of Persona project state.

## Unreal 5.9 load check (optional)

`UnrealEditor-Cmd` **5.9.0-61469031** was run against the throwaway project
`/tmp/citycrowd_probe/CityCrowdProbe.uproject`, whose
`Content/CitySampleCrowd` is a symlink to the reference root. The probe used
`-run=pythonscript -nullrhi -unattended`; it loaded assets but did not render
and did not save or modify any asset. All 12 faces, all 6 `_body` meshes,
two grooms, one binding, one `_base` and two card/helmet static meshes loaded
successfully. The cleaned readback is in
[`city-crowd-reference-ue59.json`](city-crowd-reference-ue59.json). This is
optional editor evidence layered over the static header inventory.
The in-editor probe source is
[`city_crowd_ue59_probe.py`](../../scripts/city_crowd_ue59_probe.py).

| Asset | LODs | LOD0 sections | LOD0 vertices | Bones | Material slots | MorphTargets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `f_001_nrw_FaceMesh` | 8 | 9 | 34,944 | 892 | 15 | 2 (`Frosty_ovw`, `Frosty_unw`) |
| `m_001_nrw_FaceMesh` | 8 | 9 | 34,937 | 892 | 15 | 2 (`Frosty_ovw`, `Frosty_unw`) |
| `m_tal_nrw_body` | 4 | 1 | 10,648 | 150 | 1 | 0 |
| `m_tal_ovw_body` | 4 | 1 | 10,648 | 150 | 1 | 0 |
| `m_tal_unw_body` | 4 | 1 | 10,648 | 150 | 1 | 0 |
| `f_tal_nrw_body` | 4 | 1 | 10,942 | 150 | 1 | 0 |
| `f_tal_ovw_body` | 4 | 1 | 10,647 | 150 | 1 | 0 |
| `f_tal_unw_body` | 4 | 1 | 10,658 | 150 | 1 | 0 |
| `m_tal_nrw_base` (base placeholder) | 4 | 1 | 3 | 171 | 1 | 0 |

The two sampled faces are 8-LOD / 892-bone meshes; the six bodies are
4-LOD / 150-bone meshes. **Do not reuse the MC Tina counts (8/4 LOD,
870/342 joints) for this pack** — these are different rigs. All 12 faces were
individually loaded; each reported the same 2 morph targets and 15 material
slots and identical `BoxSphereBounds`. LOD count, LOD0 vertex and bone counts
were measured only on the two sampled faces and all six bodies.

The per-tier `_base` asset is not a second body: the measured male
normal-weight `_base` has **3 LOD0 vertices and 171 bones** (a tiny reference/
placeholder mesh). Do not count it with the body geometry.

`BoxSphereBounds` extents from the UE load show the three body tiers are not
the same asset, but are **not stature measurements**:

| Tier | Male `_body` box extent (cm, x / y / z) | Female `_body` box extent (cm, x / y / z) |
| --- | --- | --- |
| NormalWeight | 55.386 / 8.141 / 9.363 | 47.919 / 7.116 / 9.104 |
| OverWeight | 56.493 / 8.198 / 9.370 | 48.109 / 6.539 / 8.603 |
| UnderWeight | 52.977 / 8.144 / 9.349 | 47.543 / 6.536 / 8.602 |

The small z extents show these `_body` bounds are not full-height character
bounds, so use them only as a per-tier difference check. All 12 face bounds
are identical (origin ≈ `[0, 2.156, 141.923]` cm, box extent
`[14.940, 10.480, 17.666]` cm), another reason not to use AABB size as an
identity-diversity metric.

**Round-10 follow-up (body geometry):** GLTF export plus dominant skin-weight
analysis shows the six `_body` LOD0 meshes are exposed **hand/forearm skin
patches only** — 10,372 of 10,648 `m_tal_nrw_body` vertices are dominated by
hand/thumb/finger bones and the other 276 by `lowerarm_twist_01_*`; the
±0.48–0.55 m x clusters are the two hands. Their `BoxSphereBounds` extents
(above) are hand extents, not stature or a body-silhouette ladder. A reference
ladder had to use an outfit-shell proxy instead (`jeans` + `turtleneck` +
`loafers` slices): see
[body-controls-city-crowds.md](body-controls-city-crowds.md) and
[city-crowd-body-shape-ladder.json](city-crowd-body-shape-ladder.json). Do not
cite the BoxSphere extents as body dimensions.

The card `Hair_S_Coil_CardsMesh_Group0_LOD0` StaticMesh loads with
**29,798 vertices / 31,948 triangles**, 1 section, and `get_num_lods() == 1`:
the five LODs are five separate StaticMesh packages, not sub-LODs in one
package. The `Hair_S_Coil_Helmet_LOD5` sample loads 530 vertices / 848
triangles, 1 section. The `Hair_S_Coil` `GroomAsset` editor properties report
`HairGroupsCards` length 8, `HairGroupsMeshes` 3, `HairGroupsLod` 1,
`HairGroupsMaterials` 3 and `HairGroupsRendering` 1; these are property-array
lengths, not a claim that all 21 grooms share them. No strand/guide count was
obtained.

## Compare with the current MetaHuman example suite

The current suite is documented in
[`metahuman-example-suite.md`](metahuman-example-suite.md). Its 13
CharacterDocuments, 63 GLBs and four Fab `.mhpkg` packages are small and
mostly single-identity. MC Tina has three long/tied hair bundles; Halloween
has no groom/outfit content; MHC_NR and skotukeda have no class DNA, grooms or
outfits; the MHR starter is one neutral body; the cast studies have differing
rigs and often bake clothing into the body. The four measurable full-body
heights span ~9.5 cm and there is no verified broad weight ladder.

| Axis | Current example suite | What City Sample Crowds adds | Still missing |
| --- | --- | --- | --- |
| Identity count | One real editable MC Tina; a few other DCC/packages with no groom; all others are labels | **12 separate face SkeletalMeshes** (6 male-labelled + 6 female-labelled) | No documented age, ancestry/ethnicity, skin-tone or height metadata; all identities are anonymous asset folders. No verifiable named real-person likenesses. |
| Body type | MC Tina female Medium Normal; Halloween normal adult; labelled cast with inconsistent rigs | **6 body families**: 2 sexes × 3 weight tiers (`NormalWeight`, `OverWeight`, `UnderWeight`), 6 body meshes + 6 `_base`; same 20/17 garment sets at all tiers; shared skeleton/SK_Base structure | No older/child, pregnant, muscular/athletic, tall/short or disability bodies. Weight tiers are file labels, not measured BMI. No weight-shape controls or body DNA. |
| Hair | MC Tina's 3 long tied styles; Recipe names one `waves` preset; no verified short/curly/afro matrix | **12 hair styles**: short/cropped (`Hair_S_BuzzCut`, `Hair_S_Pixie`), coily/afro (`Hair_S_Coil`, `Hair_S_AfroFade`, `Hair_S_CurlyFade`, `Hair_M_BobCurly`), tied/updo (`Hair_S_LowPonytail`, `Hair_S_Updo`, `Hair_S_PulledBack`), plus `Hair_M_SideSweptFringe`, `Hair_S_Messy`, `Hair_S_HairLoss`; **7 facial-hair styles** and 120 bindings across all identities | No very long loose straight/wavy hair, braids, locs/dreads, distinct protective styles or a verified age/ethnicity style matrix. No strand/guide groom count evidence; card-mesh path only. No eyebrow/eyelash groom assets (texture variants only). |
| Wardrobe | Mostly one outfit per source; cast clothing baked into body primitive; no cross-body fit test | **37 distinct garment mesh variants** (20 male + 17 female) × 3 tiers = 111 separate garment SkeletalMeshes, with layered blazer/tie/vest/belt looks; 11 accessory kinds (22 meshes) | No cloth simulation assets, no all-gender garment set, no sportswear/seasonal range, no fit/penetration measurement. Material/texture count per tier is not unique appearance count (shared texture dependencies). |
| Textures | MC Tina 97 (33 skin/22 groom/32 outfit/10 placeholder); Halloween none; etc. | **521 texture assets** (520 Texture2D + 1 array): 299 shared defs, 132 tier outfit textures, 128 shared hair/brow/lash, 45 accessory, 22 local groom, 12 identity normals, etc. **Every file byte-unique**. | No resolution/mip/compression/semantic audit here. Shared dependency paths are not deduplicated copies. Brow/lash textures are not proven groom content. |
| Editable characters | 4 editable `MetaHumanCharacter` mhpkg packages; DNA 2.5/2.8; controls and looks | **None**. This is 135 SkeletalMesh, 21 GroomAsset, 120 GroomBinding, 139 StaticMesh, 28 PoseAsset, 151 AnimSequence; only 12 face-embedded legacy signature DNAAsset objects | No `MetaHumanCharacter`, no body DNA, no DNA 2.5/2.8, no CharacterDocument, no look JSON, no authored revision/control state. Cannot be counted as editable MetaHuman shape coverage. |

### Suggested reference-diversity/body/hair test additions

These are tests to add (the pack itself is local-only; skip cleanly when the
root is absent, never commit it):

1. **Inventory contract test** — run or load the JSON and assert:
   `file_count == 1434`, `total_bytes == 6505136712`, the manifest SHA-256
   above, every `-8/522/1004` version, and class counts `SkeletalMesh 135`,
   `GroomAsset 21`, `GroomBindingAsset 120`, `StaticMesh 139`,
   `Skeleton 3`, `PhysicsAsset 8`, `PoseAsset 28`, `AnimSequence 151`,
   `Texture2D 520`, `Texture2DArray 1`. Add a negative test for a changed
   manifest and a parser refusal of a ZIP `.mhpkg` passed where a loose
   UAsset is expected.
2. **Reference-diversity coverage** — add City Sample Crowds as a
   **reference-only, non-editable** row in the audit (not as a new
   CharacterDocument). Encode the body matrix as
   `2 sexes × 3 tiers` and the hair matrix as the 12 style labels plus 7
   facial-hair labels. Keep this distinct from editable MetaHuman/DNA
   coverage; do not let it turn a "0 editable" assertion into a pass.
3. **Body test** — assert all six tiers exist, each has a `_body` and `_base`
   `SkeletalMesh`, the 20 male / 17 female garment names are identical across
   their three tiers, all six `_body` meshes import `metahuman_base_skel`,
   all 117 others import `SK_Base`, each tier has a `PhysicsAsset`, and no
   body/outfit mesh has a `MorphTarget` export or a DNA stream. Use the UE
   measurements below for dimensions/vertex counts; do not infer those from
   `_ovw`/`_unw` labels.
4. **Hair test** — assert 21 `GroomAsset` / 19 unique names / 120 bindings /
   0 missing targets / 14 male-set bindings per male identity and 6 female
   bindings per female identity; assert the style-name set includes at least
   short/cropped, afro/coil/curly, long/tied and facial-hair classes. Assert
   the explicit card/helmet LOD chain: 75 cards meshes for LOD0–4 (14 sets)
   and 39 helmet meshes for LOD5–7 (13 sets). Add a negative assertion that
   no Eyebrow/Eyelash `GroomAsset` or binding is counted.
5. **DNA vs baked-asset negative test** — assert 12 `DNAAsset` exports (one
   per face), 24 morph targets, 24 legacy `DNA\0` version-like signatures
   and zero `MetaHumanCharacter` hits. This guards against accidentally
   reporting the corpus as an editable MetaHumanCharacter source. Do not
   assert the legacy 2.1 signature is decodable by the current 2.5/2.8
   readers; add that as a separate, explicit probe if pursued.
6. **Texture-sharing test** — assert 521 texture assets, zero whole-file
   duplicate SHA-256 groups, 299 shared texture definitions, 292 referenced,
   7 unreferenced, and the category counts above. Prefer import-edge
   reference checks over assuming every `*_baked` or `*_Cards` file is used.

## Sample paths for follow-up probes

| Purpose | Path (relative to the reference root) |
| --- | --- |
| Female face + embedded DNA/morphs/name table | `Character/Female/f_001/Face/f_001_nrw_FaceMesh.uasset` |
| Male face (same pattern) | `Character/Male/m_001/Face/m_001_nrw_FaceMesh.uasset` |
| Overweight male body | `Character/Male/OverWeight/Meshes/m_tal_ovw_body.uasset` |
| Underweight female body | `Character/Female/UnderWeight/Meshes/f_tal_unw_body.uasset` |
| Male layered garment | `Character/Male/NormalWeight/Meshes/m_tal_nrw_buttonDown_tie_vest_blazer.uasset` |
| Female garment | `Character/Female/NormalWeight/Meshes/f_tal_nrw_skirt.uasset` |
| Coily afro groom | `Character/Female/f_001/Hair/Hair/Hair_S_Coil.uasset` |
| Short/buzz groom | `Character/Male/m_004/Hair/Hair/Hair_S_BuzzCut.uasset` |
| Full beard groom | `Character/Male/m_002/Hair/Hair/Beard_S_Full.uasset` |
| Groom binding (cross-identity) | `Character/Female/GroomBindings/GB_f_001_nrw_FaceMesh_Hair_M_BobCurly.uasset` |
| Shared hair texture | `Character/Shared/Textures/Hair/Hair_S_Coil/Hair_S_Coil_Attribute.uasset` |
| Shared body/outfit texture | `Character/Shared/Materials/Clothing/Textures/Patterns/Array/T_ShirtPattern_Array.uasset` |
| Crowd data asset | `Character/Shared/Data/CrowdCharacterDataAsset.uasset` |
| Crowd character blueprint | `Blueprints/BP_CrowdCharacter.uasset` |
| Skeleton | `Character/Shared/Rig/metahuman_base_skel.uasset` |
| Level | `Maps/CitySampleCrowd_LVL.umap` |
