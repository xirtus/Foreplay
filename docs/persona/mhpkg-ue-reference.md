# MC Tina UE 5.9 in-engine reference capture

**Round 7 — matched-camera UE reference now delivered (camera-only match).**
The new [mc-tina-ue-reference-matched.png](../../port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference-matched.png)
reproduces the Persona `render_persona_comparison_rgba` camera (fixed bounds,
yaw 2°, pitch 0.5°, fit_pad_y 1.02, fit_pad_x 1.00, vertical FOV 35°,
1280×1280) through the working hair-enabled `FSceneView` path. Lighting is
the unchanged `FThumbnailPreviewScene` default rig, so this is a
**camera-only match**. See §00. The Round 6 hair-inclusive default-framing
image and the Round 5 SceneCapture baseline are preserved.

## 00. Round 7 — matched Persona comparison camera

[mc-tina-ue-reference-matched.png](../../port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference-matched.png)

- 1280×1280 RGBA PNG, **1,401,601 bytes**, sha256
  **`205714ec3a16c7dc3caea84f24bcb3824c928147935ae3626661d82f66f743cf`**.
- Pixel/format manifest: [mc-tina-ue-reference-matched-manifest.json](../../port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference-matched-manifest.json)
  (555,008 pixels with max(R,G,B)>8; bbox `(81,151)–(1211,1279)`;
  mean luma 20.47/255; max channel 232).
- [Round 7 report](../../port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference-matched-report.txt),
  [gzipped log](../../port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference-matched-run.log.gz),
  [build log](../../port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference-matched-build.txt).
- [Side-by-side parity board](../../port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference-matched-parity.png)
  (1280×640): **left** = this UE matched capture resized 640×640; **right** =
  the neutral textured Persona tile `mc-tina-textured-neutral.png`, which is
  the top-right tile from `mc-tina-textured-board.png`. Board bytes
  583,321, sha256 `c907c1d62bb7bd206c43095a764af2d3a2eba6e9e884b811341746d0577860f2`.
  The Persona tile is bald/neutral and is an older WGPU comparison tile;
  the UE tile has the selected strand hair, skin/cloth UE materials and
  default UE lights. The board makes the camera framing comparison visible; it
  is not a lighting/material parity image.

### Camera source constants (read from Rust; not guessed)

From `crates/foreplay-render/src/persona_gpu.rs:4200-4210`,
`render_persona_comparison_rgba` calls
`render_persona_scene_offscreen_rgba(... bounds, yaw=2.0, pitch=0.5,
fit_pad_y=1.02, fit_pad_x=1.00, target_y_bias=0.0, ...)` with bounds
`(-0.125,1.431,-0.072)..(0.125,1.764,0.153)`. `persona_camera_for_bounds`
(`persona_gpu.rs:2533-2577`) has the literal **`fov_y_deg = 35.0`** (vertical
FOV), so the square capture has 35° horizontal as well. `render_comparison_clay`
and `render_library_face` both enter the same comparison camera.

Computed for the 1280×1280 square (aspect ratio 1.0):

| quantity | value |
| --- | --- |
| bounds centre | `(0, 1.5975, 0.0405)` m |
| bounds extents | `(0.25, 0.333, 0.225)` m |
| target (`target_y_bias=0`) | `(0, 1.5975, 0.0405)` m |
| `cam_dir` (target→eye, normalized) | `(0.034898166, 0.008726535, 0.999352753)` |
| `fit_half_y` | `0.169829994` m |
| `fit_half_x` | `0.128850043` m |
| `tan_half_y` | `tan(17.5°) = 0.315298789` |
| `dist` | `0.574631929` m |
| `near` / `far` | `0.0287316` m / `2.7718289` m |
| derived focal length at 1280 px | `640 / tan(17.5°) = 2029.8207` px |
| opposite yaw sanity shot | camera yaw `-2°` (eye x `-2.0027`); rejected, primary is `+2°` |

The camera is not full-body: these are the fixed portrait comparison bounds.
The output is a head-and-shoulders crop, exactly as
`render_persona_comparison_rgba` frames it.

### UE axis calibration and reproduced eye/target

The Round 5 note mapped `persona=(0.01*UE.y, 0.01*UE.z+0.131, 0.01*UE.x+0.024)`
by assuming UE `+X` was the actor front. That is **not the orientation of the
spawned editor preview actor in this scene**: the `plusY` SceneCapture shows
the face and `plusX` shows the profile. For this matched capture I therefore
used the empirically correct UE frame
**Persona x (right) → UE x; Persona y (up) → UE z; Persona z (front) → UE y**.
The comparison anchor was aligned vertically from the actual preview
`FaceMesh` component bounds at capture time — origin `(0.003,-0.938,132.122)`,
box extents `(17.900,10.676,37.043)`, top `z=169.166` — to the Persona head
top `Y=1.7284`; the fixed comparison target is `1.5975`, i.e. 13.09 cm below
the actual top. This is a translation/extent calibration of the camera only;
no mesh or asset was changed. The earlier `+0.131`/`+0.024` offsets and
axis order were an alignment for the DNA input arrays, not absolute
coordinates in the spawned editor actor's world; using that axis order
unchanged gives a 90°-rotated side view. I therefore calibrated the matched
camera against the actual preview FaceMesh bounds above.

Resulting UE camera (all UE units are centimetres):

- **Target** = `(0.0027, -0.9379, 156.0756)`.
- **Eye** = target + `(0.034898166, 0.999352753, 0.008726535) * 57.463193`
  = **`(2.0080, 56.4881, 156.5771)`**.
- **Forward** = `(-0.034898166, -0.999352773, -0.008726536)`.
- **View rotation** = pitch **−0.5°**, yaw **−92.0°**, roll **0.0°**
  (`FRotationMatrix::MakeFromXZ(forward, +Z)`).
- **Vertical FOV = 35.0°**, square 1280×1280; near = 2.87316 cm,
  far = 277.18289 cm.
- **Aspect = 1.0**, effective focal length = 2029.8207 px at 1280.
- The camera is created as an ordinary `FSceneView` (`CreateMatchedPerspectiveView`)
  with the canonical UE `ViewRotationMatrix` permutation; `bIsSceneCapture`
  stays **false**, so HairStrands guide interpolation/deformation runs (see §0).
  Render flags are the same as the Round 6 hair view: Hair=1,
  DisableAdvancedFeatures, MotionBlur=0, LOD=0, ScreenPercentage=false.
- **Lighting:** no Persona studio lights were replicated. The existing
  `FThumbnailPreviewScene` defaults are unchanged (base directional
  0.2 at `(304.736,39.84,0)`, DirectionalLight2 5.0 at `(-40,-144.678,0)`,
  DirectionalLight3 1.0 at `(299.235,144.993,0)`, sky brightness 1.69, no
  sky sphere/floor/sky cubemap). That is why the left UE panel is dimmer and
  warmer than the right Persona texture board. This is a **camera-only** match.
- The opposite-yaw candidate was also rendered for a sanity check
  (`mc-tina-ue-reference-matched-opposite.png` in `/tmp`, eye x `-2.0027`,
  rotation yaw `-88.0°`); the primary `+2°` candidate is the delivered one.

The framing is close but not pixel-identical: at 640 px the UE panel's head
top is about the same position as the Persona tile, and the subject spans
roughly the same frame; the UE face reads somewhat wider/larger. The UE
`FaceMesh` bounds include different runtime geometry/cloth and the comparison
bounds are a fixed anchor, not the actual mesh AABB, so no scale tweak or
post-crop was applied to hide the difference. The source formula, FOV,
target, eye, and orientation are recorded above so the residual difference is
auditable. The side-by-side board is the comparison evidence.

Round 7 build: `Result: Succeeded`, 11.45 s. Run 6 commandlet:
`DONE ok=1 customSaved=1 hairViewSaved=1 matchedSaved=1 totalSeconds=1052.769`
(commandlet-time 1053.65 s), peak physical memory 22,554 MB. This run's
ADD_EDIT phase took 558.556 s (slower than prior runs); `UnrealEditor-Cmd`
again returned 1 only from the engine warning summary. No Rust/Cargo file was
modified. Round 7 adds 2.0 MB of artifacts (the whole visual-board directory is
24 MB because it also holds the older Round 1–6 boards).

**Round 6 hair-inclusive status: the hair-inclusive UE 5.9 in-engine reference is
achieved** (with default thumbnail framing). The MessyWavy strand groom is visibly rendered in the new
1280×1280 capture, together with the real body, face, skin textures, top,
shorts and A-pose. The earlier Round 5 SceneCapture2D image is preserved
unchanged as the non-hair baseline.

## 0. Round 6 hair-inclusive reference (default thumbnail framing)

[mc-tina-ue-reference-hair.png](../../port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference-hair.png)

- 1280×1280 RGBA PNG, **774,563 bytes**, sha256
  **`d0d2f94d91d3f0308ecf50a32f70d7c9eb1de44127c76075004128fae16218cf`**.
- Validator: 131,996 pixels with max(R,G,B)>8, subject bbox
  `(326,59)–(954,1245)`, mean luma 4.71/255, max channel 209. (The renderer
  log's any-nonzero count is 351,426 because the validator uses a >8 gate.)
- [pixel/format manifest](../../port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference-hair-manifest.json)
- [Round 6 commandlet report](../../port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference-hair-report.txt)
- [Round 6 full commandlet log, gzipped](../../port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference-hair-run.log.gz)
- [Round 6 module build log](../../port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference-hair-build.txt)

The Round 5 SceneCapture2D reference (body/face/cloth only, no visible strand
hair; sha `cd6af13d0b4ffd17b009d6a90808368a97b2ab80d2f70e3dd888faacb2096854`)
is still present at
[mc-tina-ue-reference.png](../../port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference.png)
with its own manifest/report/log; the sections below keep its full record.

### Root cause of the missing hair in SceneCapture2D

UE 5.9 gates the HairStrands guide stages on the view type, not on the asset,
in‑memory binding, show flag or HairStrands CVar:

- `FViewInfo::AllowGPUParticleUpdate()` is
  `!bIsPlanarReflection && !bIsSceneCapture && !bIsReflectionCapture`
  (UE 5.9 `Engine/Source/Runtime/Engine/Public/SceneView.h:1971`).
- In `FSceneRenderer::PreVisibilityFrameSetup`
  (`Renderer/Private/SceneVisibility.cpp:5078–5086`) the HairStrands
  `ProcessBindingSurfaceUpdate` bookmark runs, but
  `ProcessGuideInterpolation` runs and `bHasHairStrandsBookmarks` is set only
  when `Views[0].AllowGPUParticleUpdate()` is true. Later, line 5124 only runs
  `ProcessGuideDeformation` if `bHasHairStrandsBookmarks` is true.
- `SetupViewFamilyForSceneCapture` sets
  `ViewInitOptions.bIsSceneCapture = true` for every `ASceneCapture2D`/cube
  view (`Renderer/Private/SceneCaptureRendering.cpp:758`), so both guide stages
  are skipped. This is the exact reason the Round 5 captures had no hair.
- `FThumbnailPreviewScene::CreateView` builds an ordinary `FSceneView` with
  default `bIsSceneCapture=false`, so the same show flag (`Hair=1`), same
  groom binding and the same preview-actor setup now get the guide work done.

### What the Round 6 diagnostics showed

The probe logged these **before** switching view paths (run 5):

- `CUSTOM_HAIR_ENV groomEnabled=1 supportHairStrandGeometry=1 shaderPlatform=52`
  — the plugin was enabled, Metal SM6 was the platform, and project
  `DataDrivenShaderPlatformInfo` allowed strand geometry.
- `r.HairStrands.Enable`, `.Strands`, `.Cards`, `.Meshes`, `.Binding` and
  `.Simulation` were all **1 before and after** an explicit
  `IConsoleManager::FindConsoleVariable(...)->Set(1, ECVF_SetByCode)` (logged
  as `CUSTOM_HAIR_CVAR`). CVars were not the blocker.
- The component state was
  `Peachfuzz bUseCards=0 registered=1 renderState=1 groups=1`; after a
  transient in-memory `Groom->SetGroomAsset(Groom->GroomAsset,
  Groom->BindingAsset)` there was still `components=6 totalGroups=1`.
  `ShowFlags.Hair=1`, `Lighting=1`, `Atmosphere=1` were logged. No asset was
  saved.
- `Hair` is the only relevant ShowFlag (there is no 5.9 `Groom` ShowFlag).
  The 5.9 `ESceneCapturePrimitiveRenderMode` enum only has
  `PRM_LegacySceneCapture`, `PRM_RenderScenePrimitives` and
  `PRM_UseShowOnlyList`; it has no `ForceShowAll`, and neither show-only nor
  hidden lists were set by the probe. The default
  `PRM_RenderScenePrimitives` was active. Thus none of those was a fix.
- With the source gate understood, the probe added a normal-view path:
  `FMetaHumanHairViewScene : FThumbnailPreviewScene`, the same
  `CreateMetaHumanCharacterEditorActor` actor, no `ASceneCapture2D`.
  `HAIR_VIEW createView=1 showflagHair=1` and `HAIR_VIEW pixels read=1
  nonBlack=351426 maxChannel=209 ... saved=1` confirmed the hair image.

### Round 6 hair-view camera and lights

- The ordinary-view path uses `FThumbnailPreviewScene`'s standard MetaHuman
  framing: FOV **18.001738°**, body-bounds origin
  `(-0.061, 3.686, 85.661)`, body sphere radius **100.374**, `zoom factor
  0.95`, `orbit pitch 0°`, `orbit yaw 180°`. The 0.95-expanded body bounds are
  used with the standard `GetBox().GetExtent().Size() / tan(FOV/2)` orbit
  distance formula; view origin is
  `(0, 0, -85.661)` (+ the standard thumbnail rotation/zoom construction).
  This is the same formula family as the official MetaHuman thumbnail scene.
- No manually spawned key/fill/rim lights were added to this view. The
  `FThumbnailPreviewScene` defaults provide: base directional light rotation
  `(304.736, 39.84, 0)` with intensity **0.2** (sky brightness 1.69), plus
  `DirectionalLight2` rotation `(-40, -144.678, 0)` intensity **5.0** and
  `DirectionalLight3` rotation `(299.235, 144.993, 0)` intensity **1.0**.
  Sky sphere, floor plane and sky cubemap were explicitly disabled, so the
  background is black. The lit hair-inclusive image is intentionally a new
  view path with different (dimmer) default lighting from the Round 5
  SceneCapture manual rig; use the hair image as the final reference.
- The render used `FSceneViewFamilyContext` with `FEngineShowFlags(ESFIM_Game)`,
  `DisableAdvancedFeatures()`, MotionBlur=0, LOD=0, Hair=true,
  ScreenPercentage=false, `FLegacyScreenPercentageDriver(ViewFamily, 1.0f)`,
  active view-extension setup, then
  `GetRendererModule().BeginRenderingViewFamily(&Canvas, &ViewFamily)` +
  `FlushRenderingCommands()`; pixels came from the same
  `UTextureRenderTarget2D` `ReadPixels` + `PNGCompressImageArray` path.
- First-time module build after this change: `Result: Succeeded`, 8.01 s.
  Run 5 commandlet work: 432.513 s (full process 661.8 s), peak physical
  memory 21,338 MB; `DONE ok=1 customSaved=1 hairViewSaved=1`. Those CVar and
  component-state lines are in the gzipped Round 6 log.

The commandlet source is under
[scripts/ue_persona_mh_visual_probe_src/](../../scripts/ue_persona_mh_visual_probe_src/)
and the offline validator is
[scripts/ue_persona_mc_tina_ue_reference.py](../../scripts/ue_persona_mc_tina_ue_reference.py).
The validator accepts `--image`, `--manifest` and `--method`; the source README
includes the full Round 6 build/run instructions and exact source-line
citations.

## 1. Round 5 SceneCapture2D reference — method (preserved baseline)

The temporary editor module `MetaHumanVisualProbe` ran inside:

`UnrealEditor-Cmd mc_tina.uproject -run=MetaHumanVisualProbe -unattended
-nop4 -nosplash -stdout -FullStdOutLogOutput -AllowCommandletRendering
-DDC-ForceMemoryCache -Out=… -Report=…`

No `-nullrhi` was used. The probe logged
`canEverRender=1 allowCommandletRendering=1 rhiInitialized=1 geditor=1`
and used the real Metal editor RHI.

1. `LoadObject<UMetaHumanCharacter>(nullptr, "/Game/Tina/MC_Tina.MC_Tina")`
   loaded the character; `UMetaHumanCharacterEditorSubsystem::Get()` succeeded.
2. `TryAddObjectToEdit(character)` succeeded (177.266 s in run 4).
   `TryGetCharacterPreviewAssets` before/after returned the same real preview
   assets: face `/Engine/Transient/FaceMesh_0.FaceMesh_0`, body
   `/Engine/Transient/EditorEngine_0:MetaHumanCharacterEditorSubsystem_0.BodyMesh_1`,
   merged head/body `null`.
3. The probe pumped `Subsystem->Tick` while `IsTickable` (0 iterations: no
   pending synthesized-texture futures at that point), then called
   `RunCharacterEditorPipelineForPreview(character)` (77.496 s). This is the
   actual editor preview-quality pipeline, not a mesh export.
4. A real preview actor was created in the editor world
   `/Temp/Untitled_0.Untitled` with
   `CreateMetaHumanCharacterEditorActor(character, world)` — the same routine
   used inside `SpawnMetaHumanActor` — yielding
   `MetaHumanDefaultEditorPipelineActor_0` (class
   `MetaHumanDefaultEditorPipelineActor`). It was placed at the origin and
   given `SetForcedLOD(0)` and `SetHairVisibilityState(Shown)`.
5. After `World->SendAllEndOfFrameUpdates()` and `FlushRenderingCommands()`,
   the actor had two visible skeletal components:
   Body (`BodyMesh_1`, bounds origin (-0.06, 3.69, 85.66), radius 100.37) and
   Face (`FaceMesh_0`, bounds origin (0.00, -0.94, 128.12), radius 46.04).
   Its full actor bounds (used for framing) were origin
   `(-0.061, 0.658, 88.897)`, extent `(47.694, 21.586, 89.583)`.
6. Before the candidate shots the probe blocked on the asset and shader
   compilers after the actor existed, forced texture streaming, sent
   end-of-frame updates, and did a warm-up capture followed by another
   compile/streaming wait. (The log still shows the real compile text:
   `CUSTOM_COMPILE_WAIT end seconds=2.779`.)
7. `ASceneCapture2D` rendered into a fresh 1280×1280 `UTextureRenderTarget2D`
   (`RTF_RGBA8`, `SCS_FinalColorLDR`). Pixels were read with
   `FTextureRenderTargetResource::ReadPixels` and encoded with
   `FImageUtils::PNGCompressImageArray` (real PNG, not a renamed JPEG).
   The Round 5 baseline file is the `plusY` candidate; four orthogonal candidate
   directions plus an unlit diagnostic were written to `/tmp` during the run.

## 2. Round 5 camera and focal parameters (baseline `plusY` shot)

- Camera: `ASceneCapture2D` (`USceneCaptureComponent2D`) at
  `center + (0, +1, 0) * distance = (-0.061, 688.516, 88.897)`.
- Target: actor bounds centre `(-0.061, 0.658, 88.897)`. The camera rotation is
  the look-at rotation from the camera position to that target; +Y is the
  character's front (confirmed by inspecting the four candidates).
- Horizontal FOV: **18.0°**; square 1280×1280 render target. Derived focal
  length in pixels: `640 / tan(9°) = 4040.80 px`. No lens shift or roll; no
  explicit focal-length property was set (FOV is the engine control).
- Framing radius: `extent.Size() = 103.758`; camera distance
  `= radius * 1.05 / tan(9°) = 687.858` Unreal units. These are the values
  logged by `CUSTOM_CAMERA`.
- Render target clear colour: `FLinearColor(0.015, 0.015, 0.02, 1.0)`.
- `bCaptureEveryFrame=false`, `bCaptureOnMovement=false`,
  `bAlwaysPersistRenderingState=true`.
- No explicit exposure, bloom, DOF or tonemapper override; the SceneCapture2D
  defaults were used. `CUSTOM_CAPTURE_SHOWFLAG` logged Hair=1, Lighting=1,
  Atmosphere=1.

The four candidate labels describe camera offsets from the actor centre:
`plusX`, `minusX`, `plusY`, `minusY`. The front shot is `plusY` because it
shows the face, while `minusY` shows the back, and ±X are the two profiles.
The unlit diagnostic only disables Lighting/Atmosphere/Fog on the same
SceneCapture2D for troubleshooting.

## 3. Lighting (manual, set in the same editor world)

All three lights are `ADirectionalLight` at movable mobility, in exactly
these properties:

| Light | Rotation (Pitch,Yaw,Roll) | Intensity | Colour | Shadows |
| --- | --- | ---: | --- | --- |
| key | `(-25°, 225°, 0°)` | 5.0 | white `(1,1,1)` | on |
| fill | `(-15°, -45°, 0°)` | 2.5 | `(0.85, 0.90, 1.0)` | off |
| rim | `(-10°, 90°, 0°)` | 4.0 | `(1.0, 0.95, 0.9)` | off |

An `ASkyLight` was spawned as `SLS_SpecifiedCubemap`, `RecaptureSky()`, with
intensity 0.6, but `UThumbnailManager::Get().AmbientCubemap` was **null** in
this commandlet, so it contributed no useful ambient cubemap. No floor plane,
sky atmosphere, post-process volume or environment was added; the character
is lit on the black background.

The image has hard, visibly directional lighting (the chosen key is a
three-quarter frontal light). It is a rendering reference with recorded
lights, not a claim of matching any studio/renderer light rig.

## 4. What failed before this succeeded

1. **Official `UMetaHumanCharacterThumbnailRenderer` / `ThumbnailTools` path
   was all black.** The probe found the registered renderer and called
   `ThumbnailTools::RenderThumbnail(character, 1280, 1280,
   AlwaysFlush, nullptr, &thumbnail)` with `CameraPosition=Character_Body`.
   Every run produced a well-formed 1280×1280 RGBA PNG of **31,394 bytes
   whose every RGB pixel was 0 (alpha 255)**. That black file is not the
   delivered reference. This path uses
   `FMetaHumanCharacterThumbnailScene` (official studio lighting levels,
   FOV 18.001738°, orbit yaw 180°). For `Character_Body`/`Character_Face`
   `CreatePreview` returns before its clay-material compile/world-flush block;
   the scene-local actor is created immediately before the view is drawn in a
   commandlet. This is the likely cause of the black thumbnail, although the
   atomic cause was not proven. The working path explicitly sends end-of-frame
   updates and waits for compiles.
2. **First custom captures (without compile waits) showed the body but no
   groom.** Waiting for `FAssetCompilingManager` / shader compilation after
   creating the actor made no visual difference for hair (see below).
3. **The Round 5 image lacks visible strand hair.** This was resolved in
   Round 6 by the non-scene-capture `FSceneView` path described in §0; the old
   `mc-tina-ue-reference.png` is kept as the baseline.

## 5. Round 5 limitation: MessyWavy strand groom missing from SceneCapture2D (resolved in Round 6)

The selected groom is stored under the character's **`Peachfuzz` slot**
(already recorded in [mhpkg-visual-board.md](mhpkg-visual-board.md)), not the
`Hair` slot. The run-4 log confirms all six `UGroomComponent`s on the preview
actor:

- `Hair`, `Eyebrows`, `Beard`, `Mustache`, `Eyelashes`: `visible=1`,
  `compiling=0`, `groom=null`.
- `Peachfuzz`: `visible=1`, `compiling=0`, `forcedLOD=0`, `numLODs=8`,
  `groom=/Game/Fab/Ponytail_MessyWavy_Hair_-_MetaHuman_Groom_HairCard_00/G_Hair_F_Ponytail_MessyWavy_01.G_Hair_F_Ponytail_MessyWavy_01`,
  `binding=/Engine/Transient/EditorEngine_0:MetaHumanCharacterEditorSubsystem_0.InternalCollection.GB_Hair_F_Ponytail_MessyWavy_01`.

`ViewportSettings.always_use_hair_cards` is `false` and
`G_Hair_F_Ponytail_MessyWavy_01` has no usable cards (the earlier study found
all its card/imported-mesh slots null), so the hair needs the HairStrands
strand path. The probe calls `SetHairVisibilityState(Shown)`, logs
`CUSTOM_CAPTURE_SHOWFLAG ... Hair=1`, forces texture streaming, blocks on
compilers, and does a warm-up capture; the candidate images still show no
strand hair. **This is the Round 5 baseline, not a blank claim that the groom
is absent from the asset. It was resolved in Round 6: SceneCapture views set
`bIsSceneCapture=true`, which makes `FViewInfo::AllowGPUParticleUpdate()`
false and skips HairStrands guide interpolation/deformation. The successful
`FSceneView` path is documented in §0 and its output is
`mc-tina-ue-reference-hair.png`.**

The two optional eyebrow/eyelash selections were already known missing from
the package (`WI_Eyebrows_M_Shaded`, `WI_Eyelashes_L_Curl`) and are not in
this capture. They are different from the strand-hair limitation.

## 6. Run/build facts and reproducibility

- Module: `MetaHumanVisualProbe`, Type `Editor`, LoadingPhase
  **`PostDefault`**. Earlier rounds showed Default project modules load before
  MetaHuman editor plugin modules; PostDefault works.
- Round 5 build: `Result: Succeeded`, 8.51 s (UBT local executor, 2 actions),
  one warning from an unrelated Fab/ToolsetRegistry dependency.
- Round 5 run (run 4): commandlet work 401.497 s (the whole command including
  startup/shutdown 633.9 s), peak physical memory 22,915 MB. It logged
  `DONE ok=1 customSaved=1`. `UnrealEditor-Cmd` returned 1 only because the
  editor warning summary reports 6 errors / 21 warnings; those are the
  local-DDC cache error, skeletal-mesh 12-bone-influence warnings, and
  MetaHuman optional-content texture warnings already seen in earlier
  rounds. The commandlet itself returned 0 and wrote the PNG.
- The build/run used `-AllowCommandletRendering`, `-DDC-ForceMemoryCache`, no
  `-nullrhi`, and the same `.NET` startup-hook/UBT sandbox workaround as the
  groom and cloth rounds.
- Reproduce with the source and command in
  [scripts/ue_persona_mh_visual_probe_src/README.md](../../scripts/ue_persona_mh_visual_probe_src/README.md),
  then run `python3 scripts/ue_persona_mc_tina_ue_reference.py` to regenerate
  the pixel/format manifest.

## 7. Scope and outputs

New files for this round are only the source directory, the capture PNG and
its manifest/report/gzipped-log/build-log in the ignored visual-board
directory, the validator script, and this document. No Rust/Cargo file, no
asset or package, and no prior groom/cloth output was edited. The visual-board
directory already contains the earlier Rust/DNA boards; this new PNG is an
additive, separate real-UE capture.
