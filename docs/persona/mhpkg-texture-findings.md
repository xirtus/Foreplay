# MC Tina `.mhpkg`: Texture2D taxonomy and channel findings (UE 5.9 reflection)

This closes the texture taxonomy gap left by
[mhpkg-mc-tina.md](mhpkg-mc-tina.md) and the class plan in
[mhpkg-plan.md](mhpkg-plan.md). It is a read-only UE 5.9 reflection study of
all **97 `Texture2D` UAssets** in the MC Tina package.

- Run: `2026-12-20T06:40:52Z`, `5.9.0-61469031+++UE5+Release-5.9`, Python
  3.13.17.
- Probe: [ue_persona_mhpkg_texture_probe.py](../../scripts/ue_persona_mhpkg_texture_probe.py)
- Full observed values: [persona-mc-tina-textures.json](../../port_mounts/persona-mc-tina-textures.json)
  and [persona-mc-tina-textures.txt](../../port_mounts/persona-mc-tina-textures.txt).
- Inspection input: [persona-mc-tina-inspection.json](../../port_mounts/persona-mc-tina-inspection.json).
- Staged project: `/tmp/mc_tina_ue` (read-only symlinks into
  `/tmp/mc_tina_stage`), run with
  `-unattended -nullrhi -nop4 -nosplash -DDC-ForceMemoryCache`.
- **97 / 97** loaded. No asset was saved, modified, or rendered. The
  reflection probe itself did not export pixels; an optional ImageWrite
  export attempt was rejected (see
  [§6](#6-unresolved-and-next-steps)).
- **Source pixels recovered for all 97 `Texture2D` assets** by a separate
  offline `FTextureSource` decode (no RHI): **97 / 97 decoded, 97 / 97 min/max
  verified, 0 skipped**, 721,916,944 PNG bytes. Evidence:
  [persona-mc-tina-texture-pixels.json](../../port_mounts/persona-mc-tina-texture-pixels.json)
  and the 97 PNGs under
  [persona-mc-tina-texture-pixels/](../../port_mounts/persona-mc-tina-texture-pixels).
  Re-run with
  `MHPKG_TEXTURE_SOURCE_PIXEL_EVIDENCE=1 python3 scripts/ue_persona_mhpkg_texture_probe.py`.
  See [§7](#7-actual-source-pixels-recovered-offline).

The probe reads UE Python reflection (`EditorAssetLibrary.load_asset`,
`get_editor_property`, `blueprint_get_size_x/y`, `blueprint_get_built_texture_size`,
`blueprint_get_texture_source_disk_and_memory_size`,
`compute_texture_source_channel_min_max`), the Unreal asset registry tags
(`Dimensions`, `Format`, `SourceFormat`, `CompressionSettings`, ...), package
referencers, and `MaterialEditingLibrary` texture parameter names on all 28
`Material` / `MaterialInstanceConstant` assets. `Texture.Source` is refused by
UE Python as protected and no built mip count is exposed, so those two facts
come from a read-only tagged-property fallback over the same UAsset export
bytes (`FTextureSource`); that fallback is recorded separately as
`source_metadata` in the JSON.

Role names (`skin`, `groom`, `outfit`, `placeholder`, `unknown`) mirror the
deterministic `mhpkg_plan` filename/path + class-backed Fab-group rules. They
are a Persona taxonomy, not authoring metadata returned by Unreal: the
`role_counts` are **skin 33, groom 22, outfit 32, placeholder 10, unknown 0**.

## 1. Exact counts

| Role | Count | Dimensions | Source formats | Compression settings | sRGB true |
| --- | ---: | --- | --- | --- | ---: |
| skin | 33 | 4096² ×7, 2048² ×11, 1024² ×8, 512² ×4, 512×511 ×2, 64² ×1 | BGRA8 31, RGBA16 2 | TC_MASKS 13, TC_DEFAULT 8, TC_BC7 7, TC_NORMALMAP 5 | 8 |
| groom | 22 | 8192² ×1, 4096² ×4, 2048² ×2, 1024² ×2, 512² ×10, 32² ×3 | BGRA8 20, G8 2 | TC_DEFAULT 10, TC_MASKS 8, TC_GRAYSCALE 3, TC_VECTOR_DISPLACEMENTMAP 1 | 5 |
| outfit | 32 | 4096² ×21, 1024² ×8, 2048² ×1, 32² ×1, 1×1 ×1 | BGRA8 19, RGBA16 11, G8 2 | TC_DEFAULT 23, TC_NORMALMAP 7, TC_MASKS 2 | 11 |
| placeholder | 10 | 32² ×8, 16² ×2 | BGRA8 6, G8 4 | TC_DEFAULT 5, TC_MASKS 2, TC_NORMALMAP 2, TC_HDR 1 | 4 |
| **total** | **97** | **4096² ×32, 1024² ×18, 2048² ×14, 512² ×14, 32² ×12, 16² ×2, 512×511 ×2, 64² ×1, 1×1 ×1, 8192² ×1** | **BGRA8 76, RGBA16 13, G8 8** | **TC_DEFAULT 46, TC_MASKS 25, TC_NORMALMAP 14, TC_BC7 7, TC_GRAYSCALE 3, TC_HDR 1, TC_VECTOR_DISPLACEMENTMAP 1** | **28 true / 69 false** |

All 97 source images carry `TSF` source format from the asset-registry
`SourceFormat` tag (BGRA8 76, RGBA16 13, G8 8), `SourceCompression` = `UE
Delta` (`TSCF_UEDELTA`), and **exactly one source mip** (`NumMips` = 1 in
`FTextureSource`). Reflection dimensions, registry `Dimensions`, and
`FTextureSource.SizeX/SizeY` agree with **0 mismatches**. Every
`compute_texture_source_channel_min_max` call succeeded.

Other uniformly observed reflection values:

- `MipLoadOptions` = `DEFAULT` (97/97), `Filter` = `TF_DEFAULT` (97/97),
  `AddressX`/`AddressY` = `TA_WRAP` (97/97), `Availability` = `GPU` (97/97),
  `NeverStream` = false (97/97), `TextureStreamingMethod` =
  `TSM_NOT_STREAMED` (97/97).
- `MipGenSettings`: `TMGS_FROM_TEXTURE_GROUP` 90; `TMGS_SHARPEN2` 4
  (`T_Pores_{Horizontal,Neutral,Nose,Vertical}_Normal3C`), `TMGS_SHARPEN10` 1
  (`T_Pores_RegionMask`), `TMGS_SHARPEN5` 1
  (`Hair_L_HighPonytail_RooUVSeedCoverage`), `TMGS_SHARPEN4` 1
  (`T_Black` in the male outfit).
- `VirtualTextureStreaming` is true for exactly 4 assets: the four
  `T_Flat_*_VT` placeholder variants. It is false for the other 93.
- `LODGroup`: `TEXTUREGROUP_WORLD` 61, `TEXTUREGROUP_CHARACTER` 17,
  `TEXTUREGROUP_WORLD_NORMAL_MAP` 11, `TEXTUREGROUP_CHARACTER_NORMAL_MAP` 2,
  `TEXTUREGROUP_WEAPON` 3, plus `TEXTUREGROUP_CHARACTER_SPECULAR` 1
  (`T_Pores_Vertical_Normal3C`), `TEXTUREGROUP_PIXELS2D` 1
  (`T_Pores_RegionMask`) and `TEXTUREGROUP_HIERARCHICAL_LOD` 1
  (`T_BaseNormal`). The LOD group is not a reliable semantic-role selector:
  many skin/outfit textures are `WORLD` or `WORLD_NORMAL_MAP`.

> Round 8 update: the built platform PixelFormat was measured in C++ under the real Metal SM6 editor RHI for three representative textures (`T_Body_SRMF` → PF_DXT5, face-overlay `Head` → PF_DXT1, face-overlay normal `2` → PF_BC5; 13 mips each). See [mhpkg-groom-attrs-round8.md](mhpkg-groom-attrs-round8.md). This does not change the all-97 nullrhi result below.

### 1.1 Pixel format: not observed in this run

The asset-registry `Format` tag is **`unknown` for all 97**; the
`HasAlphaChannel` registry tag is also `false` for all 97. Under
`-nullrhi` no built platform data is ready, so `UTexture2D::GetPixelFormat()`
has no real platform format to report (`blueprint_get_memory_size()` is 0 for
all 97). `CompressionSettings`, `sRGB`, source format and LOD group are
observed, but **the final GPU pixel format (BC1/BC3/BC5/BC7, sRGB variant,
etc.) is unverified**. `blueprint_get_built_texture_size()` returns the
source-derived logical size (same as dimensions for 97/97), not a measured
platform build. Do not use the all-false `HasAlphaChannel` tag as an alpha
signal.

## 2. Skin / face / body texture taxonomy

This was the priority group. Paths are shortened to the leaf here; exact
inspection paths, byte counts, registry tags and material links are in the
JSON. Channel ranges are normalized `RGBA min -> max` from
`compute_texture_source_channel_min_max` (the probe records full precision).

### 2.1 The 4 root texture overrides (`Tex/...`)

These live outside the Fab groups and are referenced **only by the
`MetaHumanCharacter` asset `MC_Tina`**, not by material texture-parameter
values. They are the authored 4K skin override set from the look settings.

| Asset | Size | Source | Compression | sRGB | RGBA min -> max |
| --- | ---: | --- | --- | --- | --- |
| `Tex/head/Head` | 4096² | BGRA8 | TC_DEFAULT | true | 0,0,0,1 -> 0.468,0.195,0.080,1 |
| `Tex/head/2` | 4096² | BGRA8 | TC_NORMALMAP | false | 0.084,0,0,1 -> 0.323,1,1,1 |
| `Tex/Body/Body` | 4096² | BGRA8 | TC_DEFAULT | true | 0,0,0,1 -> 0.456,0.191,0.078,1 |
| `Tex/Body/2` | 4096² | BGRA8 | TC_NORMALMAP | false | **constant 0.216,0.216,1,1** |

The body normal override (`Tex/Body/2`) is flat/constant in this package,
while the head normal (`Tex/head/2`) carries real variation. These four
textures have no entry in the Material/MIC texture-parameter bindings; a
material importer that only reads material instances will miss the face
colour/normal entirely.

### 2.2 Body baked set (bound by `MI_Body_Baked`)

`MI_Body_Baked` (a `MaterialInstanceConstant`, 40 texture parameter names, 5
explicit overrides) resolves these five parameters:

| Parameter | Asset | Size | Source | Compression | sRGB | RGBA min -> max |
| --- | --- | ---: | --- | --- | --- | --- |
| `Basecolor Baked` | `T_Body_BC` | 4096² | BGRA8 | TC_DEFAULT | true | 0.102,0.078,0.056,1 -> 0.680,0.305,0.309,1 |
| `Normal Baked` | `T_Body_N` | 4096² | BGRA8 | TC_NORMALMAP | false | 0.039,0.051,0.612,1 -> 0.945,0.973,1,1 |
| `SRMF Baked` | `T_Body_SRMF` | 4096² | BGRA8 | TC_MASKS | false | 0.239,0.306,0,0 -> 1,1,0,1 |
| `Scatter Baked` | `T_Body_Scatter` | 512² | BGRA8 | TC_DEFAULT | true | 0,0,0,1 -> 0.397,0.397,0.397,1 |
| `Micro Skin Details Mask` | `T_Skin_Microtiling_M` | 1024² | RGBA16 | TC_MASKS | false | 0,0,0,0 -> 1,1,1,1 |

The names are read from the material parameter table, not inferred. The
`SRMF Baked` observation is channel-level concrete: R and G vary
(0.239..1, 0.306..1), **B is constant 0**, and A spans 0..1. The scatter map
is colour-ish (sRGB true, R=G=B range 0..0.397) while its parameter name says
Scatter. The `T_Skin_Microtiling_M` mask is a 16-bit source and is only
overridden on the body instance; `MI_Head_Baked_LOD0` leaves that parameter
at `T_Flat_Black_M`.

### 2.3 Shared skin detail maps

| Asset | Size | Source | Compression | sRGB | RGBA min -> max | Material parameter / reference |
| --- | ---: | --- | --- | --- | --- | --- |
| `T_MH_BentNormal_AO` | 1024² | BGRA8 | TC_BC7 | false | 0,0,0.549,0 -> 1,1,1,1 | `Bent Normal` on all 3 skin materials; also referenced by `MF_skin_bentNormalsAO` |
| `T_Pores_FlowMap` | 1024² | RGBA16 | TC_DEFAULT | true | 0.045,0.025,0,1 -> 0.955,0.932,0,1 | `Flow Map`; referenced by `MF_Skin_ScalableNormals` |
| `T_Pores_Horizontal_Normal3C` | 512×511 | BGRA8 | TC_BC7 | false | 0.416,0.310,0,0 -> 0.604,0.682,1,1 | `Horizontal N3C` |
| `T_Pores_Neutral_Normal3C` | 512×511 | BGRA8 | TC_BC7 | false | 0.345,0.337,0,0 -> 0.655,0.659,1,1 | `Neutral N3C` |
| `T_Pores_Nose_Normal3C` | 512² | BGRA8 | TC_BC7 | false | 0.255,0.251,0,0 -> 0.749,0.776,1,1 | `Nose N3C` |
| `T_Pores_Vertical_Normal3C` | 512² | BGRA8 | TC_BC7 | false | 0.149,0.267,0,0 -> 0.918,0.745,1,1 | `Vertical N3C` |
| `T_Pores_PoreMask` | 512² | BGRA8 | TC_BC7 | false | all channels 0..1 | `MF_Skin_ScalableNormals` + `M_skin_unified_baked` referencers; no direct Material/MIC parameter name |
| `T_Pores_RegionMask` | 1024² | BGRA8 | TC_BC7 | false | all channels 0..1 | same referencers; `TEXTUREGROUP_PIXELS2D`, `TMGS_SHARPEN10` |
| `T_SkinMicro3_N` | 1024² | BGRA8 | TC_NORMALMAP | false | 0.086,0.067,0.569,1 -> 0.941,0.898,1,1 | `Micro Skin Details Normal` (all 3 skin materials) |
| `T_skinMicro3_CAV` | 1024² | BGRA8 | TC_MASKS | false | all channels 0..1 | `Micro Skin Details Cavity`; also `MF_skin_microSkinDetails` referencer |

Channel-level clues:

- `T_Pores_FlowMap` is a two-signal source: **B is constant 0, A is constant
  1**, with R/G varying on both sides of 0.5 (0.045..0.955 and 0.025..0.932).
  Its `sRGB` flag is true even though a flow map is data; sampling it through
  an sRGB texture view would change those values. The material parameter name
  `Flow Map` plus the two varying channels makes it a flow-vector candidate;
  the flow encoding/basis still needs the material function graph.
- The four `*_Normal3C` maps are `TC_BC7`, not `TC_BC5`-style normal-map
  compression, and **all four channels vary** (B 0..1, A 0..1) on a
  `512×511`/`512²` source. They are a 3-channel-normal scheme whose
  reconstruction math must come from `MF_Skin_ScalableNormals`, not from a
  generic two-channel BC5 decoder.
- `T_Pores_PoreMask` and `T_Pores_RegionMask` are both all-channel full-range
  (0..1) masks; no single channel is constant, and neither appears in the
  Material/MIC parameter table (only as material-function / material
  references). Their per-channel meaning is unresolved.
- `T_Skin_Microtiling_M` is an **RGBA16** mask whose four channels all span
  0..1; `T_skinMicro3_CAV` is the corresponding `TC_MASKS` cavity map (all
  channels 0..1). Both need graph/sampler inspection to assign channel roles.
- `T_Body_SRMF` keeps R/G varying and sets **B=0, A variable**; treat SRMF as
  a packed data texture, not as an arbitrary colour.

### 2.4 Animated head masks (`Skin_Animated/T_head_wm*_msk_*`)

There are **10** `Texture2D` slices, all **2048×2048 BGRA8, TC_MASKS,
sRGB=false, LODGroup WORLD, 1 source mip**:

`T_head_wm1_msk_01`, `_02`, `_03`, `_04a`; `T_head_wm2_msk_01`, `_02`,
`_03a`; `T_head_wm3_msk_01`, `_02`; and `T_head_wm13_msk_01`.

Their channel min/max is essentially full range in every channel (for
example `T_head_wm1_msk_01` max = 1,1,0.984,0.984; `T_head_wm2_msk_03a` has
B constant 1; `T_head_wm1_msk_03` B/A max 0.992). None of these 10 textures is
a direct Material/MIC texture parameter value. Each is referenced by exactly
one `Texture2DArray`, `T_head_wm_msk_Array` (compression TC_MASKS,
sRGB=false, WORLD). That array is referenced by `M_skin_unified_baked` and by
the material function `MF_HeadMask_TexArraySample`. The animated skin path is
therefore the array/material-function path, not a Texture2D parameter. The
array slice order is not exposed by these Python reads.

### 2.5 Generic Gray base textures

`T_Gray_Eyes_D` (1024², DEFAULT, sRGB), `T_Gray_Head_D` (2048², DEFAULT,
sRGB), `T_Gray_N` (64², NORMALMAP, linear), `T_Gray_Teeth_D` (1024², DEFAULT,
sRGB) are referenced by `M_GrayTexture_Eyes/Head/Teeth` (and
`MF_GrayNormal` for `T_Gray_N`), not by the skin material parameter table.
They are the generic character base maps rather than the MC_Tina face
overrides.

### 2.6 Placeholders (10) and material defaults

All are small constants: `T_Flat_Black_M`, `T_Flat_Black_M_VT`,
`T_Flat_Grey_C`, `T_Flat_Grey_C_VT`, `T_Flat_Grey_HDR_C`,
`T_Flat_Grey_linear`, `T_Flat_N`, `T_Flat_N_VT`, `T_Flat_White_C`,
`T_Flat_White_C_VT`. Sizes are 32² except the two normal placeholders (16²).
Their min/max values confirm they are constants (black, a fixed grey, flat
normal 0.5/0.5/1, white). `_VT` variants carry
`VirtualTextureStreaming=true` and the same source id as their non-VT twin.

The material defaults matter for the face: `M_skin_unified_baked` has 40
texture parameter names whose baked values are `T_Flat_Grey_C` (Basecolor
Baked), `T_Flat_N` (Normal Baked), `T_Flat_Black_M` (SRMF Baked) and
`T_Flat_White_C` (Scatter Baked). `MI_Head_Baked_LOD0` has **0 explicit
texture-parameter overrides**, so it resolves those four to the same
placeholders. `MI_Body_Baked` has 5 overrides (table above). This means the
material-parameter path alone does not wire the real 4K head colour/normal;
the `MetaHumanCharacter` texture overrides (`Tex/head/*`) and the animated
array must be resolved as well. This is an important ingestion caveat, not a
format error.

## 3. Groom and outfit texture taxonomy

### 3.1 Groom: 22 textures in 3 Fab groups (10 / 9 / 3)

- `MetaHuman_Long_High_Ponytail_Groom` — 10: card atlas attribute and tangent
  (4096², TC_DEFAULT), `ColorXYDepthGroupID` (512², TC_MASKS),
  `RooUVSeedCoverage` (2048², TC_MASKS), `TangentCoordU` (512², TC_MASKS),
  `Thumb` (512², DEFAULT sRGB), `Hair_L_HighPonytail_baked` (**8192²,
  TC_VECTOR_DISPLACEMENTMAP**, the only vector-displacement-map setting in the
  package), `HighlightMask_medium` (1024², G8), `TilingNoise05` (512²,
  GRAYSCALE) and `T_Black_Linear` (32²).
- `MetaHuman_Updo_Dutch_Braid_Groom_00` — 9: the same card/seed/tangent
  family (attribute/tangent at 4096² are TC_MASKS here), `Thumb`,
  `HighlightMask_strips`, `TilingNoise05`, `T_Black_Linear`; no 8192² baked
  asset.
- `Ponytail_MessyWavy_Hair_-_MetaHuman_Groom_HairCard_00` — 3: only `Thumb`,
  `T_TilingNoise_005`, `T_Black_Linear`. Its card-source data was noted as
  unresolved in the earlier groom/outfit probe.

Groom source formats: BGRA8 20, G8 2. Groom compression: TC_DEFAULT 10,
TC_MASKS 8, TC_GRAYSCALE 3, TC_VECTOR_DISPLACEMENTMAP 1. Groom sRGB is true for
only the 5 `Thumb`/highlight masks; the rest are linear/data.
`GroomAsset` references 10 of these directly; the remainder are referenced by
`MetaHumanWardrobeItem` or grooming material assets.

### 3.2 Outfit: 32 textures across 3 Fab groups (8 / 15 / 9)

- `MetaHuman_Casual_Shorts_01` — 8: six 4096² sRGB denim `BaseColor_*`
  variants (TC_DEFAULT, BGRA8), `Shorts_Normal` (4096², TC_NORMALMAP) and
  `Shorts_Roughness` (4096², **G8**, TC_DEFAULT, sRGB false). The shared
  character skin/placeholder textures in the same Fab group are counted in
  the skin/placeholder roles, not here.
- `MetaOutfits_-_Casual_Wear_-_Male_Outfit` — 15, including the **RGBA16**
  set (`T_M_Casual_Pant_*`, `T_M_Casual_Shirt_*`,
  `T_Casual_Slipper_*`, `T_M_Casual_BodyMask`), 4096² BGRA8 masks
  (`T_M_Casual_Pant_Mask_RGB`, `T_M_Casual_Shirt_Mask_RGB`), `T_BaseNormal`
  (1×1 flat normal), and `T_Black` (32² placeholder-like black but classified
  outfit by its path/group).
- `Top_-_101` — 9: `T_MaskBody_tt101`, `T_MaskFace_tt101`,
  `micro_double_knit_N`, `micro_double_knit_height1` (G8),
  `T_Seam_01/04`, `T_FabricCotton002_GLOSS_1K`,
  `T_FabricCotton002_NRM_2K`, `T_fishnet_2`.

Outfit source formats: BGRA8 19, RGBA16 11, G8 2. Outfit compression:
TC_DEFAULT 23, TC_NORMALMAP 7, TC_MASKS 2. `sRGB` true 11 / false 21.

Notable channel observations from the outfit set:

- `T_M_Casual_{Pant,Shirt}_OcclusionRoughnessMetallic` are RGBA16, sRGB
  false; **R is constant 1**, G varies ~0.49..0.81, **B is constant 0**, A is
  constant 1. That is consistent with a packed ORM layout (AO white,
  roughness in G, metallic 0), but the layout is not proven without the
  material graph.
- `T_Casual_Slipper_Black_Mask_RGB_1` is a 4096² RGBA16 mask with only **R**
  varying (min/max R 0..1, G=B=0); `T_Casual_Slipper_Black_Mask_RGB` has
  all RGB channels varying. `T_M_Casual_BodyMask`, `T_MaskBody_tt101` and
  `T_MaskFace_tt101` have all channels 0..1.
- `micro_double_knit_height1` is G8; `Shorts_Roughness` is G8; the two
  `HighlightMask_*` groom textures are the only other G8 sources.
- `T_FabricCotton002_GLOSS_1K` is 1024² and **constant black** (all channels
  0), despite the GLOSS name; treat its role as unresolved.
- All outfit LOD groups are `WORLD` or `WORLD_NORMAL_MAP` except
  `micro_double_knit_N` (`CHARACTER_NORMAL_MAP`) and `T_BaseNormal`
  (`HIERARCHICAL_LOD`), so LOD group cannot distinguish outfit vs skin.

### 3.3 Duplicate source payloads

There are **87 unique source ids across 97 textures**. Seven ids are shared:

- five placeholder/VT pairs (`T_Flat_*` / `T_Flat_*_VT`);
- one 32² black source id shared by three groom `T_Black_Linear` assets, the
  male-outfit `T_Black`, and (by that same id) four assets total;
- one 512² tiling-noise source id shared by the three `TilingNoise05` /
  `T_TilingNoise_005` copies.

Source id is a content hash, so those copies can potentially share decoded
pixels even though their package, sRGB/LOD group and compression settings
differ.

## 4. Material usage as exposed by UE

- **28 / 28** `Material` + `MaterialInstanceConstant` assets loaded; all 28
  returned a texture parameter table. There were 0 unresolved parameter names
  from `MaterialEditingLibrary`.
- **168** resolved texture-parameter bindings. **156** of them target **37
  in-package `Texture2D`** assets; **12** target the engine default
  `/Engine/EngineResources/DefaultTexture` (`HighlightsMask` on the four hair
  material assets × three groom groups).
- 37 of 97 textures have a direct Material/MIC parameter binding. All 97 have
  at least one package referencer (148 referencer links total): `Material` 48,
  `MaterialFunction` 37, `MaterialInstanceConstant` 30, `GroomAsset` 10,
  `MetaHumanWardrobeItem` 9, `Texture2DArray` 10, `MetaHumanCharacter` 4.
- The three skin material assets each expose **40** texture parameter names:
  `M_skin_unified_baked` (Material), `MI_Body_Baked` (MIC; 5 explicit
  overrides) and `MI_Head_Baked_LOD0` (MIC; 0 explicit overrides). The
  `M_skin_unified_baked` defaults include the bent-normal, flow-map, four
  `*_N3C` pore maps and the micro-detail normal/cavity; the body instance
  overrides the body baked set and micro mask while the head instance leaves
  the placeholders in place (see §2.6).
- The 10 animated mask `Texture2D`s feed `T_head_wm_msk_Array`, not direct
  material parameters; the array itself is referenced by
  `M_skin_unified_baked` and `MF_HeadMask_TexArraySample`.
- `T_Pores_FlowMap`, `T_Pores_PoreMask`, `T_Pores_RegionMask`,
  `T_MH_BentNormal_AO` and `T_skinMicro3_CAV` are referenced by
  MaterialFunctions (`MF_Skin_ScalableNormals`, `MF_skin_bentNormalsAO`,
  `MF_skin_microSkinDetails`) as well as the skin material. Reading only
  Material/MIC parameter values does not recover every channel usage.

## 5. What this establishes for Persona

The taxonomy is now concrete enough to plan the material path:

1. **Use the 4K root override textures for the face.** They are only reachable
   through the character's explicit texture overrides (`MetaHumanCharacter`
   references), not through `MI_Head_Baked_LOD0` defaults. Read the character
   look settings alongside the material parameter map.
2. **Body baked PBR inputs are directly identifiable.** `MI_Body_Baked`
   literally names Basecolor/Normal/SRMF/Scatter Baked and points to the body
   baked files; the same instance overrides the micro-detail mask to the
   RGBA16 `T_Skin_Microtiling_M`.
3. **Skin detail sampling is a graph problem.** Keep the pore flow/N3C maps,
   pore masks, bent-normal AO, micro normal/cavity and the animated array
   slices as data textures; resolve their channel math from
   `MF_Skin_ScalableNormals`, `MF_skin_bentNormalsAO`,
   `MF_skin_microSkinDetails` and `MF_HeadMask_TexArraySample` before writing
   Persona shaders. Do not assume generic BC5 two-channel normals or generic
   packed-ORM channel order.
4. **Respect source format/sRGB per texture.** All source mips are single;
   source formats include 16-bit RGBA (13 textures) and 8-bit G (8); sRGB
   flags are per texture and sometimes set on data-looking maps
   (`T_Pores_FlowMap`). Build the mip chain in Persona and decode/linearize
   explicitly.
5. **Groom sets are regular enough to group** (card atlas attribute/tangent,
   depth-group ID, seed/coverage, tangent U, thumb, baked, highlight mask,
   helper noise/black) but their per-groom contents differ; use source ids to
   avoid decoding duplicate `TilingNoise`/`T_Black_Linear` payloads.

## 6. Unresolved and next steps

1. **Built GPU pixel format and built mip count.** All 97 `Format` registry
   tags are `unknown` and `blueprint_get_memory_size()` is 0 in this
   `-nullrhi` run. The one-mip `FTextureSource` metadata is observed, not
   the built chain. Re-run with a real RHI/platform if the platform pixel
   format (BC1/BC3/BC5/BC7, sRGB variant) or built mip count is needed; until
   then derive only from `CompressionSettings` and mark it inferred.
2. **Exact channel math.** Resolve `T_Body_SRMF` (R/G varying, B=0, A
   variable), `T_Pores_FlowMap` (R/G flow, B=0, A=1), the four `*_Normal3C`
   BC7 maps (B/A vary), the pore mask pair (all channels 0..1),
   `T_Skin_Microtiling_M` (RGBA16 all channels 0..1) and the animated
   `T_head_wm*_msk` slices (all channels ~0..1) against the MaterialFunction
   graphs and sampler code. Material parameter enumeration alone does not
   expose these functions' texture inputs.
3. **Array slice order.** `T_head_wm_msk_Array` is referenced by the skin
   material and `MF_HeadMask_TexArraySample`, and its 10 Texture2D slices are
   known; the mapping from each `wm*_msk_*` name to array slice index was not
   read. Query the Texture2DArray slices/source order before importing the
   animated skin layer.
4. **Outfit channel packing.** Confirm the ORM/mask channel assignments from
   the outfit MaterialFunctions/Materials; R/G/B ranges are consistent with
   packed ORM but not proof. The constant-black `T_FabricCotton002_GLOSS_1K`
   deserves a graph check.
5. **Built-texture PNG export is still blocked; source pixels are now
   recovered.** A probe-options export (`ImageWriteBlueprintLibrary`) was
   attempted for `T_Pores_FlowMap` and `T_Skin_Microtiling_M`; under
   `-nullrhi` it failed with `Texture2D: Invalid texture supplied`. A
   rendering-enabled commandlet (`-AllowCommandletRendering`, no
   `-nullrhi`) loaded the texture but `export_to_disk` returned a 32×32
   engine-default PNG for the 1024×1024 `T_Pores_FlowMap` (130 bytes). At that
   point `blueprint_get_memory_size()` reported 4096 bytes (= 32×32×4), the
   log's `Building texture` line arrived only after the export, and a wait
   loop did not help. `UTexture2D.GetCPUCopy` only returns data when
   `Availability == CPU` (the reflected value is `GPU`), and Python exposes
   no `FinishCachePlatformData`/texture-build wait API. Those default PNGs
   were deleted. The separate offline source-pixel path succeeded; see §7.
6. **Build a Persona sampler test against the recovered pixel ground truth.**
   Use [persona-mc-tina-texture-pixels.json](../../port_mounts/persona-mc-tina-texture-pixels.json)
   and the PNGs in §7; every one of the 97 Texture2D assets now has recovered
   source pixels and channel stats. Only after a sampler test checks these
   actual channels can Persona claim it samples the real source textures
   rather than placeholders.

## 7. Actual source pixels recovered (offline FTextureSource decode)

The probe was extended with an offline `FTextureSource` source-pixel mode
that needs neither Unreal Python nor an RHI. On `2026-12-20T07:56:40Z` it
decoded and verified **97 / 97** Texture2D sources: **97 decoded, 97 verified,
0 skipped, 0 unverified**.

- [persona-mc-tina-texture-pixels.json](../../port_mounts/persona-mc-tina-texture-pixels.json)
  records, per texture, the FCompressedBuffer header, block count, tile count,
  quantized/normalized channel min/max, comparison error, SHA-256 hashes and
  three sample pixels. Every entry has `inspection_path`, `role`,
  `source_format`, `width`, `height`, `source_bytes`,
  `channel_min_max_quantized`, `verified`, `png_sha256`, nested `png` and
  `verification`.
- The 97 PNGs are in
  [port_mounts/persona-mc-tina-texture-pixels/](../../port_mounts/persona-mc-tina-texture-pixels).
  They are actual source pixels written as RGBA at the source bit depth
  (13 RGBA16 PNGs; the rest 8-bit), not the 32×32 defaults from the failed
  ImageWrite path. The original five PNGs retain their names and SHA-256
  digests. Duplicate texture stems get a short path-hash suffix; all 97
  filenames are unique.
- Total PNG bytes: **721,916,944** (~688.5 MiB). Total decoded source bytes:
  **3,429,943,300**. No asset was downscaled or skipped. The JSON records
  `disk_free_bytes_before = 36,287,582,208` and
  `disk_free_bytes_after = 36,139,626,496` around the final run.
  Largest PNG: 80,078,100 bytes (`T_M_Casual_Pant_Normal`); smallest: 70
  bytes (`T_BaseNormal`).

| Role | Decoded / verified | PNG bytes |
| --- | ---: | ---: |
| skin | 33 / 33 | 110,172,781 |
| outfit | 32 / 32 | 451,737,373 |
| groom | 22 / 22 | 160,005,616 |
| placeholder | 10 / 10 | 1,174 |
| **total** | **97 / 97** | **721,916,944** |

Source formats across the 97: `TSF_BGRA8` 76, `TSF_RGBA16` 13, `TSF_G8` 8.
All 97 have `source_num_mips = 1` and `source_num_slices = 1` (so the decoded
bytes are mip 0 only; built mip chains remain unknown).

How the bytes were recovered (all read-only over the staged UAsset):

1. Locate the `FCompressedBuffer` magic `0xb7756362` in the Texture2D UAsset.
   96 sources use method 3 (Oodle), compressor 3, compression level 3,
   256 KiB blocks (`BlockSizeExponent = 18`), a big-endian `uint32`
   compressed-block-size table, and a 32-byte BLAKE3 raw hash in their
   64-byte header. The remaining source, `T_BaseNormal.uasset`, is a 1×1
   BGRA8 texture whose 4-byte raw payload uses method 0 (uncompressed) directly
   after the 64-byte header (no block table). Supporting method 0 closed the
   only skip from the first all-97 pass.
2. Decompress each block with `OodleLZ_Decompress` from the engine-installed
   `Engine/Binaries/DotNET/AutomationTool/runtimes/osx-arm64/native/liboo2core.dylib`
   (`MHPKG_TEXTURE_OODLE_LIB` overrides the path), checking block-table
   accounting, output size and consumed bytes.
3. Reverse `FTextureSource::DoUEDeltaTransform` using the exact split logic
   from `FImageCoreDelta::AddSplitStridedViewsForDelta` and
   `FImageCoreDelta::DoTransform`: row 0 of every tile is copied, each later
   row adds the row above (`uint8` mod 256; `uint16` adds and subtracts the
   `0x8080` bias mod 65536). Tile splits are not cosmetic: 4096-wide BGRA8
   sources use 512 tiles (1024×32), RGBA16 FlowMap uses 32 tiles (512×64),
   and G8 uses its own 1-byte stride. G8 is expanded to RGBA for PNG as
   `RGB = g, A = 255` (`png.channel_layout = g8_expanded_rgba`);
   `source_pixels_sha256` still hashes the original 1-byte source.
4. Compare each decoded channel's min/max with the reflected
   `compute_texture_source_channel_min_max()` values. For 8-bit formats the
   verification compares both raw-normalized and sRGB→linear candidates and
   chooses the one matching the reflected values. 67 entries compare
   raw-normalized and 30 compare sRGB-linearized. **All 97 match**, maximum
   absolute error `7.433e-8` (float32 rounding).
5. Every written PNG was re-read, its filtered scanlines reversed, and its
   bytes mapped back to source layout (RGBA→BGRA for BGRA8, byte-swap for
   RGBA16, collapse G8). All **97 / 97** reproduce the recorded
   `source_pixels_sha256`.

Five entries are recorded in the JSON's `anomalies` list with
`kind = comparison_kind_matches_srgb_flag_false`: their serialized sRGB flag
is `false`, but the reflected `compute_texture_source_channel_min_max()`
values match sRGB-linearized bytes rather than raw-normalized bytes. They are:
`Shorts_Normal`, `Shorts_Roughness`, `T_FabricCotton002_NRM_2K`,
`Tex/Body/2`, and `Tex/head/2`. They still verify (same quantized min/max
range); the anomaly is about the reflection comparison mode, not a decode
failure. There are **0 skipped** and **0 unverified** entries.

Reproduce with:

```sh
MHPKG_TEXTURE_SOURCE_PIXEL_EVIDENCE=1 python3 -B \
  scripts/ue_persona_mhpkg_texture_probe.py
```

The JSON includes 3 sample pixels per texture plus `decompressed_delta_sha256`,
`source_pixels_sha256`, `png.sha256`, `channel_min_max_*` and the reflected
min/max. The FCompressedBuffer header's BLAKE3 `RawHash` is recorded but not
independently recomputed. These remain **source** pixels: built mip chains,
the cooked platform pixel format and rendered sampling are still not
measured. All 97 Texture2D sources are now decoded; no asset was skipped or
downscaled.
