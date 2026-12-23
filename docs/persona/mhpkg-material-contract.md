# MC Tina material and channel contract (UE 5.9 reflection)

This closes the material-graph part of the texture taxonomy in
[mhpkg-texture-findings.md](mhpkg-texture-findings.md) and the look setting
importer in [mhpkg-look-import.md](mhpkg-look-import.md). It is a read-only UE
5.9 reflection study of the `Lookdev_UHM` skin material, its material
functions, its two baked instances, and `T_head_wm_msk_Array`.

- Probe: [ue_persona_material_contract_probe.py](../../scripts/ue_persona_material_contract_probe.py)
- Evidence JSON: [persona-mc-tina-material-contract.json](../../port_mounts/persona-mc-tina-material-contract.json)
  (ignored, 1.85 MB: 60 main-material expressions + 1,180 expressions across
  24 baked material functions + 147-expression runtime UI graph + instance
  parameters + texture array + runtime UI material snapshots + source evidence).
- Runtime binding follow-up: §3.1 and the `runtime_skin_materials` + `runtime_source_evidence` fields in the JSON.
- Material residual closure: §9 and [persona-mc-tina-material-residuals.json](../../port_mounts/persona-mc-tina-material-residuals.json).
- Staged input: `/tmp/mc_tina_look_ue` (symlinks to the read-only
  `/tmp/mc_tina_stage` assets; same read-only content as `/tmp/mc_tina_ue`).
  Run with `-unattended -nullrhi -nop4 -nosplash -DDC-ForceMemoryCache
  -ddc=NoZenLocalFallback`. No asset was saved, modified, imported or rendered.
- Engine: `5.9.0-61469031+++UE5+Release-5.9`.

```sh
MHPKG_MATERIAL_OUTPUT="$PWD/port_mounts/persona-mc-tina-material-contract.json" \
"/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/Mac/UnrealEditor-Cmd" \
  /tmp/mc_tina_look_ue/mc_tina.uproject -run=pythonscript \
  -Script="$PWD/scripts/ue_persona_material_contract_probe.py" \
  -unattended -nullrhi -nop4 -nosplash -stdout -FullStdOutLogOutput \
  -DDC-ForceMemoryCache -ddc=NoZenLocalFallback
```

`MHPKG_MATERIAL_OUTPUT`, `MHPKG_MATERIAL_ROOT` and
`MHPKG_MATERIAL_CHARACTER` override the output path, `Lookdev_UHM` root and
character asset path. The probe reads graphs with
`MaterialEditingLibrary.get_material_expressions`,
`get_material_function_expressions`, `get_inputs_for_material_expression(s)`,
`get_material_expression_input_names`, `get_inputs_for_material_function_expression`,
`get_input_node_output_names_for_material_expression` and
`get_named_reroute_declaration`; arrays are `list()`-ed. It also reads effective
instance parameters with `get_material_instance_*_parameter_value` /
`get_material_default_*_parameter_value` and the Texture2DArray's
`source_textures`.

## 1. Final graph and the active instance state

`M_skin_unified_baked` has **60 expressions**, **40 texture parameters**,
18 static switches, 132 scalars and 5 vectors. The only connected material
property input is `MP_MATERIAL_ATTRIBUTES`:

```
MP_MATERIAL_ATTRIBUTES
  -> NamedRerouteUsage_22
  -> "Live Functions MA" (declaration)
  -> MaterialFunctionCall_0[59] MF_Skin_ScalableNormals
```

The output path is the following call chain (edges read from
`MaterialFunctionCall.Material Attributes` inputs):

```
MF_skin_bakedInputs [34]
  -> MF_skin_fuzzApply [2]            (Fuzz from its Fuzz output; enabled by "Use Fuzz")
  -> MF_skin_bentNormalsAO [32]
  -> MF_skin_globalAdjustmentsPostBake [42] (gets "Use Baked Material")
  -> MF_skin_animated [20]
  -> MF_skin_microSkinDetails [31]
  -> MF_skin_mipmapAdjustments [29]
  -> MF_skin_scatterAnisotropyPT [1]
  -> MF_skin_fakeAO [58]
  -> MF_skin_scalability [46]
  -> MF_skin_utils [21]
  -> MF_Skin_ScalableNormals [59]
  -> MP_MATERIAL_ATTRIBUTES
```

Two side outputs are also wired:

- `MF_skin_bentNormalsAO[32].Bent Normal` -> `BentNormalCustomOutput` main node
  22.
- `MF_skin_scatterAnisotropyPT[1].Mean Free Path` and
  `.Scatter Anisotropy` -> `SubsurfaceMediumMaterialOutput` main node 9.

### Instance hierarchy and switches

`MI_Body_Baked`'s parent is `MI_Head_Baked_LOD0`, whose parent is
`M_skin_unified_baked`. Effective static-switch observations:

| Switch | Material | MI_Head_Baked_LOD0 | MI_Body_Baked |
| --- | --- | --- | --- |
| Use Baked Material | false | **true** | **true** |
| Use Animated Maps | false | **true** | **false** |
| Use Delta Maps | false | **true** | **true** |
| Use Delta Calculation | false | false | false |
| Use Micro Skin Details | false | **true** | **true** |
| Use Bent Normal | true | **true** | **false** |
| Use Material AO | true | **true** | **false** |
| Use Global Adjustments Post-Bake | true | true | true |
| Use Scalability | false | **true** | **true** |
| Use Scalable Normals | false | **false** | **false** |
| Use Virtual Texture | false | false | false |
| Use Fuzz | true | true | true |
| UseFakeAO | false | false | false |
| Normal LOD Baked | false | false | false |

Therefore both saved instances take the **baked** branch; the head also takes
the animated-map, bent-normal and material-AO branches, while the body disables
those three. **`Use Scalable Normals` is false on the material and both
instances.** `MF_Skin_ScalableNormals` ends in `StaticSwitchParameter[156]
"Use Scalable Normals"`; its false input is the untouched input Material
Attributes. So the `T_Pores_*` flow/N3C network is a defined but **bypassed**
branch in the saved Tina instances. (The engine's
`MetaHumanDefaultEditorPipelineBase.cpp` can set that switch true for a face
material during a build; that is a pipeline option, not the state in this
package.)

Instance-only changes relative to parent:

- `MI_Head_Baked_LOD0` vs material: `Use Animated Maps`, `Use Baked Material`,
  `Use Delta Maps`, `Use Micro Skin Details`, `Use Scalability` turned on;
  scalar changes: `Micro MaskA Strength` 1->0, `Micro Skin Cavity Specular
  Multiply` 0.2->0.6, `Micro Skin Normal Strength` 1->0.7,
  `Micro Skin Tiling` 35->44. No texture-parameter override.
- `MI_Body_Baked` vs head: turns **off** `Use Animated Maps`, `Use Bent Normal`
  and `Use Material AO`; scalar changes: `Micro MaskA Strength` 0->1,
  `Micro MaskB Strength` 0->1, `Micro MaskD Strength` 1->0,
  `Micro Skin Tiling` 44->70; texture overrides (5): `Basecolor Baked`
  `T_Body_BC`, `Normal Baked` `T_Body_N`, `SRMF Baked` `T_Body_SRMF`,
  `Scatter Baked` `T_Body_Scatter`, `Micro Skin Details Mask`
  `T_Skin_Microtiling_M`.

The 40 texture parameters are listed in the JSON for each instance. Every
instance returns all 40 through the material-instance getter (inherited or
overridden).

## 2. Channel contract

### 2.1 `MF_skin_bakedInputs`: the PBR/data decode

This function constructs MaterialAttributes from five texture parameters
(plus one fallback normal parameter). Its live graph gives the exact channel
meaning:

| Sample / expression | Graph wiring | Meaning |
| --- | --- | --- |
| `SRMF Baked` (TextureObjectParameter[26], default `T_Flat_Black_M`; masked by `Use VT`) sampled at node 25 | **R** (via reroute 29) -> `Specular`; **G** (via 32) -> `Roughness`; **B** (via 30) -> `Metallic`; **A** (via 31) -> `Fuzz` | SRMF packed channel decode. B is the metallic channel. |
| `Basecolor Baked` sampled at node 33; `Basecolor Baked VT` at 33/55 when `Use VT`; `Fake SSS Strength`=0.8, `Fake SSS MipBias`=1.0; sample 44 | `MF_UHM_QualitySwitch_Vector3`: Low/High = `lerp(BC, max(BC, fakeSSSsample), 0.8)`; Epic = BC (`Reroute[48]`) | Basecolor output (BC). The Epic quality path returns the unmodified BC. |
| `Normal Baked` sampled at node 34 (VT switch at 59); `Normal LOD Baked` is a separate Texture2DParameter | `Normal LOD Baked` switch false -> sampled Normal RGB; true -> `BlendAngleCorrectedNormals(BC Normal, Normal LOD Baked)` | Normal. LOD-baked blend is off in all current instances. |
| `Scatter Baked` sampled at node 39 (sample node's sampler type is **SAMPLERTYPE_MASKS**; selects `Scatter Baked VT` when Use VT) | its **RGB** -> `Scatter` declaration -> `MakeMaterialAttributes.Opacity`; then `MF_skin_scatterAnisotropyPT` reads `GetMaterialAttributes.Opacity` as its **Mean Free Path** output | Subsurface mean-free-path vector. ScatteringDistribution is the scalar `Scatter Anisotropy (PT)` default **0.0**. |
| `Fuzz` output of SRMF.A | main passes it into `MF_skin_fuzzApply` as Fuzz, enabled by `Use Fuzz`=true | Fuzz mask/amount, not albedo. |

Concrete consequences for MC Tina:

- **`T_Body_SRMF` B = 0** (source ranges: R 0.239..1, G 0.306..1, B constant
  0, A 0..1) -> **Metallic = 0** everywhere. This is a real dielectric result,
  not an unused channel. `SRMF.R` -> Specular, `SRMF.G` -> Roughness, `SRMF.A`
  -> Fuzz. There are no other consumers of the SRMF sample outputs in the
  graph.
- **`T_Body_Scatter`** (512², RGBA8, sRGB flag true, source RGB all
  0..0.397) is sampled as data by the graph (the TextureSample expression uses
  `SAMPLERTYPE_MASKS`), its RGB goes to MaterialAttributes **Opacity**, which
  `MF_skin_scatterAnisotropyPT` re-exports as **Mean Free Path**. It is not
  used as base color. No sRGB decode expression exists in that path.
- `T_Body_SRMF`/`T_Body_Scatter` are only default bound on `MI_Body_Baked`
  (the material defaults are placeholders). All textures/bindings are in JSON.

### 2.2 Animated head masks and `T_head_wm_msk_Array`

The Texture2DArray has 10 `source_textures`, read in this exact order
(`source_textures`, not inferred from names):

| Slice | Source texture | Weight function that reads it |
| ---: | --- | --- |
| 0 | `T_head_wm1_msk_01` | `MF_HeadMask_01A` |
| 1 | `T_head_wm1_msk_02` | `MF_HeadMask_01A` |
| 2 | `T_head_wm1_msk_03` | `MF_HeadMask_01A` |
| 3 | `T_head_wm1_msk_04a` | `MF_HeadMask_01A` |
| 4 | `T_head_wm2_msk_01` | `MF_HeadMask_02A` |
| 5 | `T_head_wm2_msk_02` | `MF_HeadMask_02A` |
| 6 | `T_head_wm2_msk_03a` | `MF_HeadMask_02A` |
| 7 | `T_head_wm3_msk_01` | `MF_HeadMask_03A` |
| 8 | `T_head_wm3_msk_02` | `MF_HeadMask_03A` |
| 9 | `T_head_wm13_msk_01` | `MF_HeadMask_01A` and `MF_HeadMask_03A` |

(In `MF_HeadMask_01A` the numeric call order is index 0, 1, 2, 9, 3; all are
summed at its output. The array sampler uses `SAMPLERTYPE_MASKS`.)

`MF_HeadMask_TexArraySample` (12 expressions, full graph in JSON):

```
UVs = AppendVector(TexCoord(0), Index)          # UV0 + z = slice index
t   = SampleTexture2DArray(T_head_wm_msk_Array, UVs, SAMPLERTYPE_MASKS).rgba
w   = saturate(Weights)                         # float4 of scalar expression params
sum = dot(w, 1)                                 # sum of the four weights
contribution = (sum > 0) ? dot(w, t) : 0
```

Each slice therefore has a packed RGBA mask; each channel is a facial-region
weight (the probe captured the full per-slice parameter order). For example,
slice 0 is `(wm1_blink_L, wm1_blink_R, wm1_browsRaiseInner_L,
wm1_browsRaiseInner_R)`; slice 9 is the four `wm13_lips_{DL,DR,UL,UR}` values.
All **41** `head_wm*` scalar parameters in the saved instances are **0.0**.

`MF_AnimatedMaps` (24 expressions) is:

```
Result = Default + (Map1 - Default) * MF_HeadMask_01A
                 + (Map2 - Default) * MF_HeadMask_02A
                 + (Map3 - Default) * MF_HeadMask_03A
```

`MF_skin_animated` calls it twice (basecolor and normal). With
`Use Delta Calculation`=false (all current states), the Map inputs are the
`Basecolor Animated cm1/2/3` and `Normal Animated wm1/2/3` samples; the delta
variant (`Use Delta Calculation`=true) adds `(sample - Original)` to the
current Basecolor/Normal before the same mask blend. `Use Animated Maps` is
true only on the head. In the saved MC Tina instance the animated map
parameters are placeholders and all 41 mask weights are zero, so the animated
contribution is currently zero even though the head switch is on; the runtime
can drive those scalar parameters.

### 2.3 Active micro-skin/pore details: `MF_skin_microSkinDetails`

Both instances have `Use Micro Skin Details`=true. It uses these parameters
(they are not the `T_Pores_*` N3C network):

| Parameter | Texture | Sampling/usage |
| --- | --- | --- |
| `Micro Skin Details Normal` | `T_SkinMicro3_N` (1024², NORMAL, sRGB false) | UVs = TexCoord0 × `Micro Skin Tiling` (head 44, body 70); sample RGB is the normal detail, strength via `MF_normalStrength` (`Micro Skin Normal Strength`: 0.7 on both head and body) then `MF_blendNormals` with the incoming normal |
| `Micro Skin Details Cavity` | `T_skinMicro3_CAV` (MASK) | sample **R only** -> `Cavity Map`; used as alpha in roughness/specular interpolation and concavity/convexity effects |
| `Micro Skin Details Mask` | head `T_Flat_Black_M` (all zero); body `T_Skin_Microtiling_M` (RGBA16, all channels vary) | **R -> MaskA, G -> MaskB, B -> MaskC, A -> MaskD**, each multiplied by `Micro MaskX Strength`; these are alphas in the four-step `LinearInterpolate` chain feeding `Ruler Masked` |

The effective body mask strengths are A=1, B=1, C=0, D=0, so only **R and G**
of `T_Skin_Microtiling_M` contribute there; the head texture is black and its
A/B/D strengths are 0/0/1, so all mask terms are zero. Cavity and normal
detail still apply on both sides. `Micro Skin Cavity Specular Multiply` is
0.6 on both head and body; 0.2 on the base material.

### 2.4 Bypassed scalable-normal / flow-map / N3C pore network

`MF_Skin_ScalableNormals` has **344 expressions** and is the terminal function
of the main graph, but its own `Use Scalable Normals` static switch is false
(see §1): the false branch returns the input MaterialAttributes. This means
the following exact 40-parameter bindings and maps are loaded/referenced but
**do not affect the saved MC Tina material** unless a runtime/pipeline switch
turns the branch on:

- `Flow Map` = `T_Pores_FlowMap` (1024², RGBA16, sRGB true; sampler
  `SAMPLERTYPE_COLOR`). The graph takes **R,G only** (ComponentMask 5), does
  `Subtract(..., 0.51)` (constant B pin = 0.51), multiplies by
  `Flow Map Strength` (**0.0** in the base material and both instances), adds
  to TexCoord0, and feeds `CustomRotator` (center 0.5,0, rotation from the
  region-weight sum). B=0 and A=1 from the source texture are not read.
- `T_Pores_PoreMask` (512², sRGB false) is sampled directly (not a material
  parameter): **R×A -> Neutral**, **G×A -> Vertical**, **1−A -> Nose**,
  **B×A -> Horizontal** (nodes 232, 231, 209, 210 / declarations 201-203, 221).
- `T_Pores_RegionMask` (1024²): **R, G and B** are each passed through
  `MF_Skin_ScalableNormals_Regions` (43 expressions; 4 band weights per channel
  = **12** weights, corrected from the earlier "15" claim; see §9.3). They feed
  the Rotation, Scale and Intensity sums.
- Four `*_N3C` TextureSampleParameter2D (`SAMPLERTYPE_LINEAR_COLOR`), UVs =
  coords × (`Neutral Scale` 1, `Vertical Scale` 2, `Nose Scale` 2,
  `Horizontal Scale` 3), then `ConstantBiasScale` (Bias=-0.5, Scale=2.0) and
  `DeriveNormalZ_Function`. The same N3C RGBA contributes **B=Concavity,
  A=Convexity** via a weighted raw-RGBA accumulator; it is not only a normal
  source. The full, concrete sampling formula and constants are now in §9.3.

So "pores" has two layers: the **active** `T_SkinMicro3_N` / `T_skinMicro3_CAV`
/ `T_Skin_Microtiling_M` micro-skin pass, and the **defined but bypassed**
`T_Pores_FlowMap` / `T_Pores_*_N3C` / `T_Pores_PoreMask` /
`T_Pores_RegionMask` scalable-normal pass.

## 3. Which authored look override is final?

The character look report (`port_mounts/persona-mc-tina-look.json`) says:

- `texture_material_overrides.enable_texture_overrides = true`
- `enable_material_overrides = false`
- `inherit_ui_params_and_src_textures = false`
- material overrides: empty (`skin=[]`, `teeth_and_eyes=[]`, `body=null`)
- explicit texture overrides:
  - Face `Basecolor` -> `/Game/Tina/Tex/head/Head.Head`
  - Face `Normal` -> `/Game/Tina/Tex/head/2.2`
  - Body `Body_Basecolor` -> `/Game/Tina/Tex/Body/Body.Body`
  - Body `Chest_Normal` -> `/Game/Tina/Tex/Body/2.2`
  - Body `Body_Underwear_Mask` -> `/Engine/EngineResources/Black.Black`

Engine 5.9 C++ resolves the precedence in
`FMetaHumanCharacterSkinSettings::GetFinalSkinTextureSet`: it starts from the
synthesized texture set, and when `bEnableTextureOverrides` is true appends
the loaded override set (map `Append`, so same texture types overwrite).
`ShouldInheritUIParamsAndSrcTextures()` is `!bEnableMaterialOverrides ||
bInheritUIParamsAndSrcTextures`, which is **true** for these flags. Therefore
the final authored look path is the **UI/skin-parameter path plus the
character's explicit texture overrides**; no whole-material replacement is
enabled. In plain terms: the explicit character overrides above are final for
those five source-texture types. The saved `MI_Head_Baked_LOD0` has no texture
overrides (its `Basecolor Baked` is the grey placeholder); the authored face
textures are the only concrete face maps in this package. `MI_Body_Baked`
overrides the baked body set with `T_Body_BC`/`T_Body_N`/`T_Body_SRMF`/
`T_Body_Scatter`/`T_Skin_Microtiling_M`, and the enabled character overrides
then supersede `Body_Basecolor` and `Body_Underwear_Mask` by the look settings.

### 3.1 Runtime bridge (resolved): transient UI MIDs receive the final set

The first pass compared `GetFaceTextureParameterName` with the **baked**
`M_skin_unified_baked` parameter table and reported a mismatch. The 5.9
source shows that those maps are used against a *different* material family:
the Editable preview MIDs are created from the plugin-owned UI skin material
`M_skin_unified_UI`, not from the saved `/Game/.../Lookdev_UHM` baked graph.
This completes the binding.

`MC_Tina` has `preview_material_type = Editable` and
`has_high_resolution_textures = true`. On editor load:

1. `UMetaHumanCharacterEditorSubsystem::CreateEditorDataForCharacter`
   (line 1582) calls `UpdateActorsSkinPreviewMaterial(..., Editable)` at 1610.
2. `UpdateActorsSkinPreviewMaterial` (line 4113) calls
   `FMetaHumanCharacterSkinMaterials::GetHeadPreviewMaterialInstance(Editable,
   bFaceVirtualTextures)` and `GetBodyPreviewMaterialInstance(...)` (4115/4117).
   For Editable/Clay those load `/MetaHumanCharacter/Materials/MI_Skin_Head_UI_LOD0`
   (line 1078) or `_VT` (1069), the LOD1/2/3/4/57 variants, and
   `/MetaHumanCharacter/Materials/MI_Skin_Body_MHC` (1187) or `_VT` (1183).
   `CreateMaterialInstance` (line 36) wraps each with
   `UMaterialInstanceDynamic::Create(InBaseMaterial, GetTransientPackage(),
   MID_{BaseMaterialName}_{PreviewMaterialType})`. These are **transient
   UMaterialInstanceDynamic objects**, not saved MIC assets.
3. Reflected parent chains (all present in the JSON; 17 distinct assets,
   14 entry assets including VT variants):
   - `MI_Skin_Head_UI_LOD0` -> `MI_skin_unified_MH_preset` -> `MI_skin_unified`
     -> `M_skin_unified_UI` (Material, **147 expressions**).
   - `MI_Skin_Head_UI_LOD1` -> LOD0; LOD2 -> LOD1; ...; `LOD57` -> LOD4 ->
     LOD3 -> LOD2 -> LOD1 -> LOD0; `_VT` variants form the parallel chain.
   - `MI_Skin_Body_MHC` -> `MI_Skin_Head_UI_LOD0` (parent is the head UI
     instance, not a body-only material); `MI_Skin_Body_MHC_VT` ->
     `MI_Skin_Head_UI_LOD0_VT`.
   - Every one of these assets reports **601 scalar, 143 vector, 64 static
     switch and 80 texture parameter names** (the child instances inherit the
     parent table). The `MI_Skin_Head_UI_LOD0` and `MI_Skin_Body_MHC` static
     switches are both `Use Baked Material=false`, `Use Cavity=true`,
     `Use Micro Skin Details=true`, `Use Scalability=true`; LOD0
     `Use Animated Maps=true`, body false, `IsBody=false/true`. The
     `Use Texture Override` scalar is 0.0 on the saved base instances (see
     next point for the value applied at runtime). These observations are in
     `runtime_skin_materials.assets` in the JSON.
4. `UpdateSkinTextures` (line 4852) calls
   `ApplySynthesizedTexturesToFaceMaterial(HeadMaterials, InSkinTextureSet.Face)`
   (4859) for the head and `GetSkinToneAndUpdateMaterials(..., Body, ...)`
   (4862) for the body. `ApplySynthesizedTexturesToFaceMaterial` (line 787)
   loops the final face texture map over all head skin MIDs:
   `Material->SetTextureParameterValue(GetFaceTextureParameterName(TextureType,
   bWithVTSupport), Texture)` (line 807). The body helper
   `UpdateBodyMaterialFromSkinProperties` (line 388) loops `EBodyTextureType`,
   gets `GetBodyTextureParameterName(TextureType, Texture->VirtualTextureStreaming)`
   (413), sets `InBodyMID->SetTextureParameterValue(...)` (418) for body types
   `<= Body_Underwear_Mask`, and also sets all face Skin MIDs (425) for types
   `>= Body_Underwear_Mask`.

#### Exact parameter names the generated MIDs receive

`GetFaceTextureParameterName` (`MetaHumanCharacterSkinMaterials.cpp` 120-143)
and `GetBodyTextureParameterName` (149-179) are literal maps; these are the
names actually passed to `UMaterialInstanceDynamic::SetTextureParameterValue`:

| Face source type | runtime MID parameter | VT variant |
| --- | --- | --- |
| `Basecolor` | `Basecolor` | `Basecolor VT` |
| `Basecolor_Animated_CM1/2/3` | `Basecolor Animated Delta cm1/2/3` | — |
| `Normal` | `Normal` | `Normal VT` |
| `Normal_Animated_WM1/2/3` | `Normal Animated Delta wm1/2/3` | — |
| `Cavity` | `Cavity` | `Cavity VT` |

| Body source type | runtime MID parameter | VT variant |
| --- | --- | --- |
| `Body_Basecolor` | `Basecolor` | `Basecolor VT` |
| `Body_Normal` | `Normal` | `Normal VT` |
| `Body_Cavity` | `Cavity` | `Cavity VT` |
| `Body_Underwear_Basecolor` | `Underwear_Body_BaseColor` | — |
| `Body_Underwear_Normal` | `Underwear_Body_Normal` | — |
| `Body_Underwear_Mask` | `Underwear_Mask` | — |
| `Chest_Basecolor` | `Color_CHEST` | — |
| `Chest_Normal` | `Normal_CHEST` | — |
| `Chest_Cavity` | `Cavity_Chest` | `Cavity_Chest VT` (helper returns it) |
| `Chest_Underwear_Basecolor` | `Underwear_Chest_BaseColor` | — |
| `Chest_Underwear_Normal` | `Underwear_Chest_Normal` | — |

The live `MI_Skin_Head_UI_LOD0` reflection contains **all** of these texture
parameter names except `Cavity_Chest VT` (the 80-name list has `Cavity_Chest`
but no VT sibling); every other Face/Body map target is present. The JSON
`runtime_skin_materials.assets[...].texture_parameter_names` arrays are the
reflection proof. `Basecolor Original`, `Basecolor Baked`, `SRMF Baked`,
`Scatter Baked`, etc are also among the 80 parameters of the base UI
material, but the C++ runtime setter never writes those names for the
character source maps: it writes `Basecolor`/`Normal`/`Cavity` (plus the
animated delta names). `Basecolor Original` is a separate function parameter
consumed by the UI animation graph; `Basecolor Baked` belongs to the
`Use Baked Material=true` branch used by the baked pipeline.

`ApplyTextureOverrideParameterToMaterials` (336-360) is what activates the
override inputs: when `bEnableTextureOverrides` is true and
`TextureOverrides.Body[Body_Basecolor]` is non-null it computes
`EnableTextureOverridesParam=1.0` and calls
`Material->SetScalarParameterValue("Use Texture Override", 1.0)` on all face
MIDs and the body MID (lines 355/359; otherwise 0.0). MC Tina has
`enable_texture_overrides=true` and that body basecolor override set, so the
runtime UI MIDs get `Use Texture Override=1.0`. The saved base MI value 0.0
is only the uncooked/base default. This is the missing link between the look
settings and the UI graph's override inputs.

#### The final actual set and what remains per-generation

Source `GetFinalSkinTextureSet` (MetaHumanCharacterSkin.cpp 93-104) copies the
input set and, because `bEnableTextureOverrides` is true, `Append`s the five
loaded override textures (same-key TMap replacement, `Append` at 78-82). The
saved MC Tina has high-resolution payloads, not direct UTexture2D maps:
`has_high_resolution_textures=true`, `synthesized_face_textures_info` has
**9 face keys** and `high_res_body_textures_info` has **11 body keys**; the
serialized `synthesized_face_textures`/`body_textures` maps are empty and
`GenerateCharacterTextures` (MetaHumanCharacterEditorSubsystem.cpp 774-817)
turns the stored high-res data into transient textures at editor load
(`GetSynthesizedFaceTextureDataAsync` / `GetHighResBodyTextureDataAsync`,
then `WaitForSynthesizedTextures`). Thus the final logical set is known:

- Face: all 9 source types; `Basecolor` replaces `Tex/head/Head`, `Normal`
  replaces `Tex/head/2`; the other seven (Cavity + cm1-3 + wm1-3) are the
  stored high-res payloads.
- Body: all 11 source types; `Body_Basecolor` replaces `Tex/Body/Body`,
  `Chest_Normal` replaces `Tex/Body/2`, `Body_Underwear_Mask` replaces
  `EngineResources/Black`; the other eight are stored high-res payloads.
- Parameter names for those writes are the tables above. The actual transient
  UTexture2D object pointers/bytes after `WaitForSynthesizedTextures` were not
  materialized by this non-editor Python probe; the keys and override source
  paths are the observable set, and the pixels are generated at load.

#### Which graph is which

- **Editable preview (MC Tina's saved `preview_material_type`):** transient
  MIDs created from `/MetaHumanCharacter/Materials/MI_Skin_Head_UI_LOD0` /
  `MI_Skin_Body_MHC` -> `M_skin_unified_UI` (147 expressions; Use Baked
  Material false). `GetFaceTextureParameterName` and
  `GetBodyTextureParameterName` target this family's 80-parameter table.
  This is the material the character receives texture overrides on.
- **Baked generation:** the `/Game/.../Lookdev_UHM` `M_skin_unified_baked`
  graph we described in §§1-2 is the post-bake family with
  `Basecolor Baked`/`SRMF Baked`/`Normal Baked`/`Scatter Baked` parameters
  and 60 expressions. `MetaHumanDefaultEditorPipelineBase::ProcessBakedMaterials`
  writes animated maps to baked face MICs with the same
  `GetFaceTextureParameterName` map (those animated delta names exist in both
  families; lines 1140-1161) and can set `Use Scalable Normals=true` /
  `Use Micro Skin Details=false` on a baked face MIC (819-820). It also
  uses `Basecolor Baked` / `SRMF Baked` / `Normal Baked` names for baked
  texture downsizing (858-863). The saved baked graph is a real authored
  asset, not generated at runtime; only the preview MIDs are transient.
  We did not run the build pipeline or observe a built character's final
  serialized material-slot assignment, so whether a *particular* MC Tina
  output references this `/Game/...` baked copy remains a build-time question;
  the source path itself is established.

## 4. Resolver summary: what Persona should sample

| Authored surface | Final maps / channels to sample | Status in saved Tina |
| --- | --- | --- |
| **Head basecolor** | Character override `Tex/head/Head` (RGBA/sRGB color). Fallback inside the material is `Basecolor Baked` (placeholder `T_Flat_Grey_C`); head also has `Use Animated Maps` true, which blends `Basecolor Animated cm1/2/3` with the `T_head_wm_msk_Array` weights through `MF_AnimatedMaps`. | Override final; animated weights all 0 and map params placeholders, so no delta currently. |
| **Head normal** | Character override `Tex/head/2` (RGB normal; sRGB false per texture report). Fallback `Normal Baked` (placeholder `T_Flat_N`); normal animation uses `Normal Animated wm1/2/3` plus the same array weights. Native detail layer: `T_SkinMicro3_N` RGB + `T_skinMicro3_CAV` R, tiling 44/strength 0.7. Head `Use Bent Normal`/`Use Material AO` true samples `T_MH_BentNormal_AO` RGB (bias -0.5/scale 2 decode) and its A as AO. | Override final for face normal; micro detail active; animated params placeholders/zero. |
| **Body basecolor** | Character override `Body_Basecolor` -> `Tex/Body/Body` (RGBA/sRGB) supersedes the instance's `Basecolor Baked` = `T_Body_BC`. | Overrides enabled; final. |
| **Body normal / SRMF / scatter** | `Normal Baked` = `T_Body_N` (RGB normal; the UHM graph has no `Chest_Normal` parameter — the authored `Chest_Normal` override is a separate character-look source type not represented among the 40 params). `SRMF Baked` = `T_Body_SRMF`: **R=Specular, G=Roughness, B=Metallic (constant 0), A=Fuzz**. `Scatter Baked` = `T_Body_Scatter` **RGB -> Mean Free Path** (via Opacity); `Scatter Anisotropy (PT)` = 0.0. | Active baked body path; animated/bent/AO disabled; micro mask from body texture. |
| **Body micro detail** | `T_SkinMicro3_N` RGB (strength 0.7, tiling 70), `T_skinMicro3_CAV` R, `T_Skin_Microtiling_M` **R,G** (mask strengths A=1,B=1; C=D=0) via `MF_skin_microSkinDetails`. | Active. |
| **Pores — scalable normals** | When enabled: `T_Pores_FlowMap` RG (× 0.0 strength; UV0×15 base), `T_Pores_PoreMask` R/G/B×A + A, `T_Pores_RegionMask` RGB -> **12 band weights** (4 per channel), and four `T_Pores_*_N3C` RGBA samples (RG -> signed XY -> DeriveNormalZ; A/B -> Convexity/Concavity). Exact formula: §9.3. | **Bypassed** (`UseScalable Normals=false` for material, head, body); treat as optional future tier, not current final. `Flow Map Strength` is also 0.0. |

Channel rules to carry into Persona without further guessing:

- SRMF: R specular, G roughness, **B metallic 0**, A fuzz.
- Scatter: RGB is mean-free-path data; do not use as albedo.
- `T_Skin_Microtiling_M`: R=A-weight, G=B-weight, B=C-weight, A=D-weight;
  body enables R and G only.
- `T_Pores_PoreMask`: R×A neutral, G×A vertical, 1−A nose, B×A horizontal.
- Animated masks: packed RGBA by slice, slice order table above; each channel
  is a head expression weight, weighted sum via dot product (sum>0 gate).
- Only the explicit face Normal/Basecolor and body Basecolor/underwear/chest
  normal overrides in the look JSON are final at the character level. The
  generated runtime MID binding is now resolved in §3.1: these source maps are
  written as `Basecolor`/`Normal`/`Cavity` (plus animated-delta names) on the
  transient `M_skin_unified_UI` MIDs; see the exact tables there.

## 5. What remains unknown

1. **Reduced in §9.3 (2026-12-20):** `MF_Skin_ScalableNormals` is now
   expressed as an executable pseudo-formula (coords, 12 band weights,
   sampling, normal blend and Concavity/Convexity helper). It remains untested
   on pixels and the engine-internal BlendAngleCorrectedNormals is referenced
   by name; the branch is disabled, so this does not affect the current Tina
   render.
2. **Resolved in §3.1:** the override-applying MID is a transient
   `UMaterialInstanceDynamic` built from `MI_Skin_Head_UI_LOD0`/`MI_Skin_Body_MHC`
   -> `M_skin_unified_UI`, not from `M_skin_unified_baked`; the C++ name map
   matches the UI material's 80-parameter table (only `Cavity_Chest VT` is
   absent there). What remains unobserved is the post-`GenerateCharacterTextures`
   UTexture2D object identity for non-overridden high-res slots and a full
   build-pipeline output mapping.
3. The C++ build pipeline may set `Use Scalable Normals=true` (and/or other
   switches) on generated MIDs. The saved material + both saved instances all
   have it false; any final export state must be re-read from the generated
   asset.
4. No compiled shader/bytecode or RHI sampling was inspected; only source graph
   expressions, sampler declarations, defaults and texture source values from
   the earlier pixel decode are evidence. The built GPU format/mip chain is
   still from `mhpkg-texture-findings.md` §6.
5. **Checked in §9.1 (2026-12-20):** all 41 animation weights are 0.0 in the
   saved head/base/material instances (and the 12 full runtime-UI scalar
   snapshots); the authored look JSON contains no `head_wm`/per-weight fields.
   The values during an actual AnimBP playback were not captured and are not
   serialized in the look specs.

## 9. Material residual closure — follow-up (2026-12-20)

This section replaces the earlier "not reduced" residual and adds the answers
to three remaining questions. Machine-readable version:
[persona-mc-tina-material-residuals.json](../../port_mounts/persona-mc-tina-material-residuals.json).
All probes were read-only; no assets or Rust files were changed.

### 9.1 Animated weights: no authored-look weight fields; all saved material weights are 0.0

`MhpkgLookSpec.face_evaluation_settings` (the look JSON's actual field name;
there is no top-level `face_evaluation`) is exactly:

```json
{ "global_delta": 1.0, "head_scale": 1.0, "high_frequency_delta": 0.0 }
```

`FaceEvaluationSettings` in `crates/foreplay-persona/src/mhpkg_look.rs` has
only these three floats. `global_delta` is a global face vertex-delta scale,
`high_frequency_delta` is documented in the engine header as "Texture Position
Offset" (display name) and `head_scale` is the head scale. **None is a
per-expression or per-mask weight.** The complete look JSON contains no
`head_wm` key at all. The only other animation-related values are:

- `assembly_settings.animation_system_name = "AnimBP"` (an export setting),
- `skin_settings.desired_texture_sources_resolutions.face_animated_maps =
  "Res4k"` (resolution, not a weight),
- `synthesized_face_textures_info` has the six animated map entries
  `Basecolor_Animated_CM1/2/3` and `Normal_Animated_WM1/2/3`, each
  4096×4096/slice-count 1 (metadata only).

The 41 `head_wm*` scalar **material parameters** that actually weight the
masks are not authored there. In the saved asset state all 41 are **0.0**:
`M_skin_unified_baked`, `MI_Head_Baked_LOD0`, `MI_Body_Baked`, and the 12
unique runtime UI assets with full scalar snapshots (including
`MI_Skin_Head_UI_LOD0`, `MI_Skin_Body_MHC`, `MI_skin_unified_MH_preset`,
`MI_skin_unified`, `M_skin_unified_UI`) each have `count=41, nonzero=0`.
Those 41 names equal the unique `ScalarParameter` names in
`MF_HeadMask_01A/02A/03A` exactly. The look JSON and saved weights therefore
agree on the visible authored state: **zero animation weight**.

This is not an assertion about a live AnimBP playback: animation can write
these material scalar parameters after load. The static package only shows
their initial values; runtime driver values were not captured. (The weight
names also occur as strings in the package's
`Face_ControlBoard_CtrlRig.uasset` and `Face_Archetype_Skeleton.uasset`; that
is a name occurrence, not a graph-execution observation.)

### 9.2 If a weight is nonzero: exact drive to the animated outputs

`MF_HeadMask_TexArraySample` computes, for a passed `(Weights, Index)`:

```text
w4 = saturate(Weights)
k  = dot(w4, 1)
slice = (k > 0) ? dot(w4, Texture2DArray[UV0.x, UV0.y, Index].rgba) : 0
```

`MF_HeadMask_01A` sums its slices in call order `[0,1,2,9,3]`; `02A` sums
`[4,5,6]`; `03A` sums `[7,8,9]`. Their three results are `M1, M2, M3`.
`MF_AnimatedMaps` then computes
`Out = Default + Σ_i (Map_i - Default) * M_i` (i = 1..3): a weighted
interpolative blend, not an additive normal by itself.

The head has `Use Animated Maps=true`, `Use Scalability=true`, `Use Delta
Maps=true`, `Use Delta Calculation=false`, `Use Virtual Texture=false`. On the
High/Epic quality branch this routes to `SetMaterialAttributes[55]`, which
takes **`Basecolor Animated Delta` (decl 34)** and **`Normal Animated Delta`
(decl 54)**. With `cm_i` = `Basecolor Animated Delta cm{i}` RGB sample and
`wm_i` = `Normal Animated Delta wm{i}` RGB sample:

```text
# Basecolor Animated Delta path: samples 61/62/63 -> nodes 20..33 -> call 24
Map_i(cm_i) = sRGBToLinear( LinearToSRGB(Basecolor) + 0.5 * (cm_i.rgb - 0.5) )
Basecolor Animated Delta
  = Basecolor + Σ_i M_i * (Map_i(cm_i) - Basecolor)

# Normal Animated Delta path: samples 37/38/39 -> nodes 40..60 -> call 42
Map_i(wm_i) = Normal + 2 * (2 * wm_i.rgb - 1)
Normal Animated Delta
  = Normal + Σ_i M_i * (Map_i(wm_i) - Normal)
  = Normal + 4 * Σ_i M_i * (wm_i.rgb - 0.5)
```

The `Default` of both maps is the current Basecolor/Normal from earlier in
the main chain (after global adjustments), not the `* Original` parameters.
`Normal Original` / `Basecolor Original` are used only in the alternative
`Use Delta Calculation=true` branch (e.g. `Basecolor + (cm_i - Basecolor
Original)`); that branch is inactive here. The `Use Delta Maps=false` branch
would use `Basecolor Animated`/`Normal Animated` (calls 98/141), also inactive
for MC Tina. With every `M_i = 0` (our 9.1 result) both formulas reduce
exactly to the incoming Basecolor/Normal: the active branch adds nothing.
The body has `Use Animated Maps=false`; it never enters this branch.

### 9.3 `MF_Skin_ScalableNormals`: concrete sampling formula (12 band weights, not 15)

The branch is still disabled on the material and both instances
(`Use Scalable Normals=false`) — it is *not* active on MC Tina. The following
is the source-derived implementation contract if it is enabled. It is not a
pixel-level validation. `step(y,x)` below is the UE Step node's HLSL
`step(y,x) = (x >= y)`.

```text
# 1. coordinates
uvT = UV0 * 15.0                                   # TextureCoordinate[2] tiling 15,15
flow = (sample(FlowMap, UV0).rg - 0.51) * FlowMapStrength   # RG only; Strength 0.0
uvR = CustomRotator(uvT + flow, center=(0.5,0), angle=Rotation)  # angle is 0..1 turn
coords = uvR * Scale

# 2. pore-mask weights
P = sample(T_Pores_PoreMask, UV0).rgba
wNeutral = P.r * P.a;  wVertical = P.g * P.a
wNose = 1.0 - P.a;     wHorizontal = P.b * P.a

# 3. 12 region-band weights from T_Pores_RegionMask (linear samples q = RGB)
band(q):                                            # outputs 4 scalar weights, not 5
  b0 = step(0.00025,q) * step(q,0.25)
  b1 = step(0.25,q)    * step(q,0.50)
  b2 = step(0.50,q)    * step(q,0.75)
  b3 = step(0.75,q)    * step(q,1.00)
# q.r bands -> R_R,R_G,R_B,R_A -> Glabellar,Forehead,Chin,Neck
# q.g bands -> G_R,G_G,G_B,G_A -> Eyelids,Neutral,Maxilla,Nose
# q.b bands -> B_R,B_G,B_B,B_A -> Philtrum,Body Connection,Lips,Ears
# The Step intervals are inclusive, so at an exact threshold two adjacent bands
# can both be 1. "Region 4 = 1.0" is a threshold, not a fifth output band.

Rotation_raw = Σ_T Rot_T       * W_T    # all 12 Rot_T = 0.0 in M_skin base
Scale        = Σ_T Scale_T     * W_T    # all 12 Scale_T = 1.5
Intensity    = Σ_T Intensity_T * W_T    # all 12 Intensity_T = 0.5
gate = step(UV0.x, 0.5)                  # 1 when UV0.x <= 0.5
Rotation = Rotation_raw * gate + (1 - Rotation_raw) * (1 - gate)

# 4. sample the four N3C maps; kT = (1,2,2,3), sT = (1,1,1,1.5)
A_T = sample(T_N3C, coords * kT).rgba          # LINEAR_COLOR, Mips=NONE
xy  = (A_T.rg - 0.5) * 2.0                     # ConstantBiasScale Bias=-.5 Scale=2
d_T = DeriveNormalZ(xy)                        # z=sqrt(saturate(1-x*x-y*y))
# DeriveNormalZ_Function: z sign=1 (default), Default Normalization vector=(0,0,1),
# then SafeNormalize(append(x,y,z), (0,0,1)). The RGBA input is cast to float2.
n_T = lerp((0,0,1), d_T, sT)                   # 4 scalar Strength values

# 5. normal path (nodes 1,4,12,13,14,15,343)
a=lerp((0,0,0.5),n_Neutral,wNeutral);  b=lerp((0,0,0.5),n_Vertical,wVertical)
c=lerp((0,0,0.5),n_Nose,wNose);        d=lerp((0,0,0.5),n_Horizontal,wHorizontal)
nOpt = BlendAngleCorrectedNormals(BlendAngleCorrectedNormals(a,b),
                                  BlendAngleCorrectedNormals(c,d))
nOpt = lerp((0,0,1), nOpt, Intensity)
Normal_final = BlendAngleCorrectedNormals(Normal, nOpt)   # call 0; decl 126/343

# 6. raw RGBA accumulator -> Concavity/Convexity (nodes 207..232, 260/261)
uN = A_Neutral   * (1.0/1.2);  uV = A_Vertical * (1.0/1.2)
uO = A_Nose      * (1.0/1.2);  uH = A_Horizontal * (1.5/1.2)
x0 = lerp((0,0,0,0),uN,wNeutral)
x1 = lerp(x0, x0+uO, wNose)
x2 = lerp(x1, x1+uV, wVertical)
x3 = lerp(x2, x2+uH, wHorizontal)
aux = x3 * (1 - Fresnel(Exponent=1.0, BaseReflectFraction=0.04,
                         Normal=PixelNormalWS))
Concavity = aux.b
Convexity = aux.a

# 7. channel updates (nodes 26-29,131-135,145-148,197,199,253)
BC' = lerp(BaseColor, BaseColor * BasecolorConcavityColorMultiply, Concavity)
BC' = lerp(BC', BC' * BasecolorConvexityColorMultiply, Convexity)
OptBC = lerp(BaseColor, BC', Intensity)
S'  = lerp(Specular, Specular * SpecularConcavityMultiply, Concavity)
S'' = lerp(S', S' * SpecularConvexityMultiply, Convexity)
OptS = lerp(Specular, S'', Intensity)
R'  = lerp(Roughness, Roughness * RoughnessConcavityMultiply, Concavity)
R'' = lerp(R', R' * RoughnessConvexityMultiply, Convexity)
OptR = lerp(Roughness, R'', Intensity)
# if UseScalableNormals is true: BaseColor=OptBC, Specular=OptS, Roughness=OptR,
# Normal=Normal_final in SetMaterialAttributes[157].
```

**What the current defaults mean if the switch were turned on:** all 12
`Rot_*` are 0.0 → `Rotation_raw=0`, so `gate` gives Rotation 0 for UV.x≤0.5
and 1 for the other half (CustomRotator's 0..1 turn makes 1 a full turn, so
the effective rotation is unchanged). All 12 `Scale_*=1.5`, all
`Intensity_*=0.5`; the per-type Scale is 1/2/2/3 and Strength is 1/1/1/1.5.
The four channel multipliers are 1.0 and both Basecolor concavity/convexity
colours are (1,1,1,1), so **OptBC/OptS/OptR equal the inputs**; the normal
path is the one that could change. Because `Use Scalable Normals=false`,
none of this executes in saved MC Tina.

Remaining boundary: the graph references the engine's own
`BlendAngleCorrectedNormals`/`CustomRotator`/`SafeNormalize` functions by
path rather than expanding them; no compiled-shader or UV/pixel numeric test
was done. All node ids and numeric literals needed for a byte-exact
reimplementation are in the JSON (`n3c_scalable_normal` in the residuals JSON
and full expression links in the main contract JSON).

### 9.4 Baked pipeline names confirmed from source

`MetaHumanDefaultEditorPipelineBase.cpp` (`MetaHumanDefaultEditorPipeline`,
UE 5.9):

- `ProcessBakedMaterials` loops the six animated face texture types and
  resolves `GetFaceTextureParameterName(AnimatedMapType, bUseVTParameterName)`
  then `SetTextureParameterValueEditorOnly` (lines 1140-1161): the baked
  family receives `Basecolor Animated Delta cm1/2/3` and `Normal Animated
  Delta wm1/2/3` (the same literal names exist in `M_skin_unified_baked`).
- It sets `Normal LOD Baked` on LOD3/4/5to7 (line 1183) and the optional
  scalable-normal branch sets `Use Scalable Normals=true` and
  `Use Micro Skin Details=false` (819-820).
- It references `Basecolor Baked`, `SRMF Baked`, `Normal Baked` (plus the
  optional ` VT` suffix) for the downsize probe (858-860). Those names are in
  the 40-parameter `M_skin_unified_baked` table captured in §2.
- No literal C++ assignment to `Use Baked Material` exists in the plugin
  source; that value is asset data (`true` on both saved baked MICs). The
  saved `UseScalable Normals=false` remains distinct from the optional build
  path above.

### 9.5 Closed vs inherently unavailable from the static package

| Item | Status |
| --- | --- |
| Whether authored look contains animation weights | **Closed:** it does not; exact face-evaluation values (1.0, 0.0, 1.0), resolution and animation-system string recorded above. |
| Saved head/body/runtime-UI weight scalar values | **Closed:** 41 weights per instance, all 0.0 (12 runtime UI scalar snapshots + base/head/body baked instances). |
| How nonzero weights would drive `HeadMask_0iA` and Animated Delta | **Closed symbolically:** exact sampler, summed arrays and map formulas in §9.2; all three map functions do nothing at zero weights. |
| Concrete N3C branch sampling math | **Closed to executable pseudo-formula**; corrected to 12 band weights; all effective constants captured. Pixel-level/built shader verification is **not run**. |
| Baked pipeline name evidence | **Closed from source** at the lines above; no build was executed. |
| Weight values while an actual animation plays | **Inherently unavailable from this static look JSON:** no such field; requires a runtime animation trace. The runtime control-rig graph was not executed. |
| Final compiled shader values / real GPU sampling of the disabled N3C branch | **Not available from this read-only reflection capture**; needs compiled shader inspect or live render when enabled. |
| A particular build output turns on the N3C branch | **Not observed**; pipeline source has the optional branch, saved asset has false. |
| Exact engine built-in math `BlendAngleCorrectedNormals` etc. | **Available in engine source but not expanded here**; named and referenced by path. |

## 10. Runtime consumption in code (Round 37, G4-2)

`crates/foreplay-persona/src/mhpkg_material.rs` now carries the exact channel
contract it previously only documented. Numeric tests: `cargo test --offline
--locked -p foreplay-persona --lib mhpkg_material` (**10 passed**).

- **SRMF.** `compile_baked_skin_srmf_preview` returns the Persona-layout
  `rgba` (R specular, G roughness, B neutral 255 cavity, A zero flush) **and**
  the authored per-texel planes `metallic: Vec<u8>` (source B) and
  `fuzz: Vec<u8>` (source A), plus `source_stats[4]` (min/max/mean/nonzero per
  source channel) and derived `has_metallic`/`has_fuzz`. Values are no longer
  collapsed to booleans. For `T_Body_SRMF` (R 61..255, G 78..255,
  **B 0..0**, A 0..255) `metallic` is a full all-zero plane and
  `metallic_is_zero()` is true; the zero is applied authoured data, not an
  absent channel. The preview SRMF B/A are left neutral/zero because the
  authored B/A are metallic/fuzz — they are not re-labelled as cavity/flush
  (test: `srmf_b_zero_yields_zero_metallic_channel_not_a_flag`).
- **Scatter.** `compile_baked_skin_scatter_preview` copies source RGB unchanged
  into `mfp_rgb` per texel (the graph's `Scatter RGB -> Opacity -> Mean Free
  Path`), with per-component stats and `anisotropy: 0.0`;
  `T_Body_Scatter` 512² RGB 0..169, alpha constant 255 (dropped).
  No sRGB decode is applied (sampler is data/`MASKS`); test
  `scatter_rgb_becomes_mean_free_path_without_srgb_decode`.
- **Micro masks.** `MH_SKIN_MICRO_MASK_ORDER = [MaskA, MaskB, MaskC, MaskD]`
  for `T_Skin_Microtiling_M` R,G,B,A. `compile_skin_micro_mask_preview`
  applies the effective instance strengths: body `[1,1,0,0]` (only R/G
  survive), head `[0,0,0,1]` (texture is `T_Flat_Black_M`). Disabled channels
  become zero; test `micro_mask_channels_and_effective_body_head_strengths`.
- **Head-mask array.** `MH_SKIN_HEAD_MASK_SLICES` is the exact 10-entry
  `T_head_wm_msk_Array.source_textures` order 0..9 (slice 9 is
  `T_head_wm13_msk_01`, read by both 01A and 03A);
  `head_mask_slice_index` maps a source texture stem to its slice, and
  `head_mask_weighted_contribution` implements
  `sum = dot(weights,1); sum > 0 ? dot(weights, sample) : 0`. All 41 saved
  `head_wm*` scalar weights are 0.0, so the saved look contributes zero; the
  slices are represented but no animated sampling is wired (matching the
  saved state; a nonzero animation weight needs a runtime trace).
- **Micro-skin detail scalars.** `MH_BODY_MICRO_SKIN_TILING` = 70,
  `MH_HEAD_MICRO_SKIN_TILING` = 44, `MH_MICRO_SKIN_NORMAL_STRENGTH` = 0.7 and
  `MH_MICRO_SKIN_CAVITY_SPECULAR_MULTIPLY` = 0.6 record the active
  `MF_skin_microSkinDetails` instance state (`T_SkinMicro3_N` RGB tiled detail
  normal, `T_skinMicro3_CAV` R cavity). The preview shader does not have a
  separate micro-detail texture stage, so these are recorded scalars, not
  shaded terms.
- **Names.** `MH_SKIN_UI_SETTER_TEXTURE_NAMES` (UI runtime MID names,
  including `Cavity_Chest VT`), `MH_SKIN_BAKED_MATERIAL_FAMILY`
  (`M_skin_unified_baked`, `MI_Head_Baked_LOD0`, `MI_Body_Baked`) and
  `MH_SKIN_UI_MATERIAL_FAMILY` (`M_skin_unified_UI`, `MI_skin_unified`,
  `MI_Skin_Head_UI_LOD0`, `MI_Skin_Body_MHC`) and
  `MH_SKIN_BAKED_PARAMETER_NAMES` (e.g. `SRMF Baked`, `Scatter Baked`,
  `Micro Skin Details Mask`, `Normal LOD Baked`) are represented separately;
  tests `runtime_ui_setter_names_and_baked_families_are_distinct` and
  `baked_parameter_names_are_the_baked_family_not_ui_setters` assert the
  baked names are not UI setter names.

### Exact coverage (what is shaded vs merely carried)

`MH_SKIN_SRMF_PREVIEW_COVERAGE` is the machine-readable table.

| authored channel | preview output | Persona preview consumption |
| --- | --- | --- |
| SRMF.R specular | `rgba.r` | shaded (existing specular term) |
| SRMF.G roughness | `rgba.g` | shaded (existing roughness term) |
| SRMF.B metallic | `metallic[]`, `source_stats[2]` | **carried per texel, not shaded** — Persona's preview shader has no metallic input; no fake factor is applied |
| SRMF.A fuzz | `fuzz[]`, `source_stats[3]` | **carried per texel, not shaded** — no fuzz lobe in the preview shader |
| Persona SRMF.B cavity | constant 255 | neutral; no authored cavity exists in `SRMF Baked` |
| Persona SRMF.A flush | constant 0 | zero; no authored flush exists in `SRMF Baked` |
| Scatter RGB | `mfp_rgb[]`, `stats[3]` | compiled to MFP data; the preview renderer's SSS still uses the scalar `scatter_radius_mm` (0.06), not this texture |
| Scatter Anisotropy (PT) | `anisotropy` 0.0 | constant on MC Tina |
| Microtiling R,G (MaskA/B) | `masked_rgba` via strengths | compiled only; no Persona preview shader microdetail consumer of these masks yet |
| Microtiling B,A (MaskC/D), head | strengths C=D=0 body / A only head | zeroed accordingly; head texture flat black |
| T_SkinMicro3_N RGB, T_skinMicro3_CAV R | scalar tiling/strength constants (70/44, 0.7, 0.6) | scalars recorded; no Persona preview micro-detail texture stage |
| head_wm array 0..9 | `MH_SKIN_HEAD_MASK_SLICES` | order represented; weights all 0 -> zero; no animated-map shader path |
| runtime UI setter / baked family names | name tables | name lookup only (no runtime MID setter in this engine yet) |

Not faked / not claimed: metallic shading, fuzz lobe shading, MFP-texture SSS,
authored microdetail blending, animated head-mask blending, runtime UI MID
mutation. Those remain G4-4/G4-1 work; this round consumed the channel
*contract* (decode + per-texel values + numeric stats + roles + order + names)
without re-labelling unsupported channels as cavity/flush or inventing values.

## 11. Authored channels in the Persona preview shader (Round 38)

Round 37 carried the values; Round 38 consumes them in the WGSL skin shader.

**API.** `PersonaMeshInput` has a new optional field
`authored_skin: Option<PersonaAuthoredSkinChannels>` (re-exported from
`foreplay_render`). `PersonaAuthoredSkinChannels` holds three optional linear
RGBA8 planes: `metallic_rgba` (R = `SRMF.B`), `fuzz_rgba` (R = `SRMF.A`) and
`mean_free_path_rgba` (RGB = Scatter RGB). The channel planes come from
`compile_baked_skin_srmf_preview` (`metallic_rgba8()`, `fuzz_rgba8()`) and
`compile_baked_skin_scatter_preview` (`mfp_rgba8()`). New bindings 8/9/10
(`t_authored_metallic`, `t_authored_fuzz`, `t_authored_mfp`) are uploaded
linear (`Rgba8Unorm`) and flagged by a new `authored_skin: vec4<f32>` uniform
trailer (`[has_metallic, has_fuzz, has_mfp, 0]`).

**Consumption in `fs_persona_mesh`:**
- **Metallic** (when flagged): `f0 = mix(dielectric_f0, luminance(albedo), metallic)`
  (clamped `0.004..0.16`), `spec_gain = mix(mix(0.30,1.70,srmf_spec), 1.0, metallic)`
  and the diffuse albedo is `albedo * (1 - metallic)` (both diffuse SSS and
  hemisphere ambient). Authored `T_Body_SRMF.B = 0` therefore runs the
  dielectric path through the authored channel — metallic 0 is read, not an
  absent flag; a nonzero metallic plane changes the output.
- **Fuzz** (when flagged): an extra grazing-angle sheen is added per light:
  `fuzz * pow(1 - n·v, 2.5) * (0.20 * max(n·l,0) + 0.04) * mix(albedo, 1, 0.35)`.
  It is not added to albedo. `fuzz = 0` is exactly zero.
- **Scatter MFP** (when flagged): the RGB MFP luminance scales the existing
  scalar wrap-SSS weight: `local_scatter * clamp(dot(mfp.rgb, luma), 0, 1)`.
  MFP = 1.0 scale is unchanged; MFP = 0 removes the scatter weight. The MFP
  chroma is not used yet (single scalar scatter term) — recorded as partial
  coverage, not faked.
- **Defaults unchanged:** unflagged channels compile to constant metallic 0,
  fuzz 0 and MFP scale 1.0, so the legacy path is bit-identical. An authored
  plane whose values equal those defaults (metallic 0, fuzz 0, MFP 1) is also
  exactly equal to legacy (asserted in the pixel test).

**Example wiring.** `persona_mc_tina_clay.rs` now passes the authored planes
for the body submesh of the corrected textured tiles
(`FullBodyTextures.body_authored` → `textured_full_body_submesh` →
`PersonaMeshInput.authored_skin`): metallic/fuzz from `T_Body_SRMF`, MFP from
`T_Body_Scatter`. Because Tina's metallic plane is all zero and her fuzz plane
varies, the metallic path is a consumed-but-neutral dielectric value and fuzz
changes the sheen; this is the first board that actually shades authored
channels instead of only decoding them.

**Numeric pixel/shader test** (`persona_gpu::tests::authored_metallic_fuzz_and_mfp_channels_are_consumed_by_the_skin_shader`):
renders a 96x96 UV-sphere skin patch and asserts:
`authored_skin = None` equals `Some(all None)`; authored metallic=0, fuzz=0 and
MFP=1.0 each equal legacy; authored metallic=1 changes >500 px and lowers mean
luma (diffuse lobe removed), fuzz=1 changes >200 px and raises mean luma, MFP=0
changes >100 px; the combined 3-channel case differs from each single channel.
The test also asserts the three WGSL texture declarations exist. Measured on
this run: metallic=1 changed 3,477 px (mean luma 83.32 → 34.67), fuzz=1 changed
2,939 px (83.32 → 86.66), MFP=0 changed 3,171 px.

### Coverage after Round 38

| channel | decoded | preview shader |
| --- | --- | --- |
| SRMF.R specular / G roughness | yes | shaded (existing) |
| SRMF.B metallic (0 on Tina) | yes | **shaded** — dielectric f0/diffuse path, nonzero changes output |
| SRMF.A fuzz | yes | **shaded** — grazing sheen |
| Scatter RGB MFP | yes | **shaded (luminance scale of scatter weight)**; chroma still partial |
| Scatter anisotropy 0.0 | yes | constant, no separate term |
| micro masks (T_Skin_Microtiling_M RG) | yes | still compiled only; no preview microdetail shader stage |
| micro-detail normal/cavity scalars | yes | recorded only |
| head_wm array 0..9 | yes (order) | weights all 0; no animated shader sampling |
| runtime UI setter/baked names | yes | name tables only |

## 12. Round 40: face/teeth/eye channel availability (real assets)

Inventory of the real MC Tina package (`persona-mc-tina-texture-pixels.json`,
`persona-mc-tina-textures.json`, look JSON) is encoded as
`MC_TINA_SURFACE_CHANNEL_COVERAGE` (16 rows) in `mhpkg_material.rs` and
summarised in [gates/G4-look-r40-channel-coverage.md](gates/G4-look-r40-channel-coverage.md).

- **Exists and wired:** face basecolor override `Head.png` and face normal
  override `2__5a7ff111.png` (Tex/head/2); all body channels (basecolor,
  flat normal override, `T_Body_SRMF`, `T_Body_Scatter`); default gray teeth
  albedo `T_Gray_Teeth_D`, teeth normal `T_Gray_N` (64²) and eye albedo
  `T_Gray_Eyes_D` exist as material default textures (not authored beauty
  data; not yet sampled by the textured diagnostic).
- **Missing (explicit 7 warnings, never fabricated):** face SRMF
  (`MI_Head_Baked_LOD0.SRMF Baked` is the all-zero 32² placeholder
  `T_Flat_Black_M`), face scatter (`T_Flat_White_C`), teeth SRMF, teeth
  scatter, eyes normal, eyes SRMF, eyes scatter. Only `T_Body_SRMF` and
  `T_Body_Scatter` exist among the 97 texture assets.
- `mc_tina_unbacked_channel_warnings()` emits gate-usable lines; the example
  prints the coverage table and warnings. `surface_has_authored_srmf` is true
  only for the body.

G4-4 verdict: the remaining blocker is **primarily missing source data**
(no authored face SRMF/scatter, no teeth/eye SRMF or eye normal), plus a
code slice for sampling the existing gray teeth/eye default albedo and
producing the final signed channel receipt. No face SRMF was added because
no source texture exists; the preview keeps the constant fallback.
