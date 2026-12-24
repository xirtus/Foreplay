# MetaHumanVisualProbe — temporary UE 5.9 MC Tina capture commandlet

This is the source of the editor commandlet that produced the real in-engine
MC Tina reference capture:

- `port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference.png`
  (Round 5 SceneCapture2D baseline, 1280×1280 RGBA PNG, no strand hair)
- `port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference-hair.png`
  (Round 6 hair-inclusive 1280×1280 RGBA PNG, default thumbnail framing)
- `port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference-matched.png`
  (**Round 7**, hair-inclusive, matched Persona comparison camera, 1280×1280)
- `docs/persona/mhpkg-ue-reference.md`

It is a temporary module for `/tmp/mc_tina_ue` only. It does not modify any
asset, Rust file or manifest. It is separate from the earlier GroomCppProbe /
ClothCppProbe modules.

## Files

| File | Purpose |
| --- | --- |
| `MetaHumanVisualProbe.cpp` / `.h` | `UMetaHumanVisualProbeCommandlet`; loads `/Game/Tina/MC_Tina.MC_Tina`, invokes the MetaHuman editor preview pipeline, spawns the real editor preview actor. Writes Round 5 SceneCapture2D candidates, then the Round 6 `FThumbnailPreviewScene`/`FSceneView` hair-inclusive capture, and a report. |
| `MetaHumanVisualProbe.Build.cs` | Core/CoreUObject/Engine/UnrealEd, MetaHumanCharacter(+Editor), MetaHumanCharacterPaletteEditor, MetaHumanDefaultEditorPipeline, HairStrandsCore, RenderCore, Renderer, RHI, ImageCore. |
| `mc_tinaEditor.Target.cs` / `mc_tina.Target.cs` | Temp project targets as used: GroomCppProbe + ClothCppProbe + MetaHumanVisualProbe. Remove the earlier modules if they are not present. |

## Project setup

In `/tmp/mc_tina_ue/mc_tina.uproject`, keep the plugins already used by the
groom/cloth rounds (`MetaHumanCharacter`, `PythonScriptPlugin`,
`EditorScriptingUtilities`, `HairStrands`, `ChaosClothAsset`, `ChaosOutfitAsset`)
and the modules GroomCppProbe / ClothCppProbe, then add:

```json
{
  "Name": "MetaHumanVisualProbe",
  "Type": "Editor",
  "LoadingPhase": "PostDefault"
}
```

`PostDefault` is deliberate: this module links MetaHuman editor plugins whose
Default-phase modules are loaded after project Default modules. Earlier
rounds found the same load-order issue with ClothCppProbe.

## Build

The build used the same sandbox workarounds as the groom/cloth rounds:

```sh
DOTNET_STARTUP_HOOKS=/tmp/mhpkg_ubt_hook/UbtTraceHook.dll \
/Users/Shared/Epic\ Games/UE_5.9/Engine/Build/BatchFiles/Mac/Build.sh \
  mc_tinaEditor Mac Development -Project=/tmp/mc_tina_ue/mc_tina.uproject \
  -WaitMutex -FromMsBuild -NoLog -Session=local \
  -UBARootDir=/tmp/mhpkg_uba_root -NoUBA
```

The final build was `Result: Succeeded` (8.51 s in the UBT local executor).
The final `mc_tinaEditor.target` build log is copied to
`port_mounts/persona-mc-tina-visual-board/mc-tina-ue-reference-build.txt`.

## Run

```sh
cd /tmp/mc_tina_ue
"/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/Mac/UnrealEditor-Cmd" \
  /tmp/mc_tina_ue/mc_tina.uproject -run=MetaHumanVisualProbe \
  -Out=/tmp/mhpkg_visual_out/mc-tina-ue-reference.png \
  -Report=/tmp/mhpkg_visual_out/visual-report4.txt \
  -unattended -nop4 -nosplash -stdout -FullStdOutLogOutput \
  -AllowCommandletRendering -DDC-ForceMemoryCache
```

`-AllowCommandletRendering` is required; **do not** pass `-nullrhi`.
`-DDC-ForceMemoryCache` is the same local-DDC workaround used in prior rounds.
The commandlet prints `DONE ok=1` and returns 0; `UnrealEditor-Cmd` still ends
with exit 1 because the engine's warning summary includes the local-DDC and
skeletal-mesh influence warnings. Run 4 completed its commandlet work in
401.5 s (peak about 29 GB physical memory during the editor load/build).

The captured report and a gzipped full run log are next to the PNG:

- `mc-tina-ue-reference-report.txt`
- `mc-tina-ue-reference-run.log.gz`

## What the commandlet does

1. `LoadObject<UMetaHumanCharacter>` for `/Game/Tina/MC_Tina.MC_Tina`, then
   `UMetaHumanCharacterEditorSubsystem::Get()`.
2. `TryAddObjectToEdit(Character)` (roughly 177–200 s in these runs), logs
   `TryGetCharacterPreviewAssets` before/after, pumps `Subsystem->Tick` while
   it reports `IsTickable`, then calls
   `RunCharacterEditorPipelineForPreview(Character)` (~44–77 s). Preview assets
   observed: `FaceMesh_0.FaceMesh_0` and `BodyMesh_1`; `MergedHeadAndBodyMesh`
   was null.
3. First attempts the registered official
   `UMetaHumanCharacterThumbnailRenderer` through
   `ThumbnailTools::RenderThumbnail(..., 1280, 1280, ..., Character_Body)`.
   That produced a valid 1280×1280 RGBA image that was **all black**. The code
   logs it and keeps going; it is not the delivered reference image.
4. Then creates a real preview actor in the editor world with
   `CreateMetaHumanCharacterEditorActor(Character, World)` — the same call
   behind `SpawnMetaHumanActor` — and calls `SetForcedLOD(0)` and
   `SetHairVisibilityState(Shown)`. The actor was
   `MetaHumanDefaultEditorPipelineActor_0` in `/Temp/Untitled_0.Untitled`.
5. Calls `World->SendAllEndOfFrameUpdates()`, `FlushRenderingCommands()`,
   `FAssetCompilingManager::FinishAllCompilation()`,
   `GShaderCompilingManager->FinishAllCompilation()`,
   `UTexture::ForceUpdateTextureStreaming()` and
   `IStreamingManager::StreamAllResources()`. It queries `GetActorBounds` after
   these waits and uses that as the camera target.
6. Spawns the manual lighting below, then an `ASceneCapture2D` with a
   1280×1280 `RTF_RGBA8` render target and `CaptureSource=SCS_FinalColorLDR`,
   `FOVAngle=18.0`, `bCaptureEveryFrame=false`, `bCaptureOnMovement=false`,
   `bAlwaysPersistRenderingState=true`. It captures four orthogonal candidate
   views (`plusX`, `minusX`, `plusY`, `minusY`) and one ShowFlags unlit
   diagnostic; the `plusY` view is the delivered front reference.
   It performs a warm-up capture plus another compiler/texture-streaming wait
   before the candidate shots.
7. Reads `FColor` pixels through `GameThread_GetRenderTargetResource()->ReadPixels`,
   writes real PNGs via `FImageUtils::PNGCompressImageArray`, and writes a
   report through `-Report=`.

## Final camera and lighting parameters (run 4)

The final PNG is the `plusY` candidate: `plusY` means the camera position is
`center + (0, +1, 0) * distance`, looking back toward the center. After
inspecting the four candidates, +Y is the character's front.

- Actor bounds: origin `(-0.061, 0.658, 88.897)`, extent
  `(47.694, 21.586, 89.583)`.
- Camera target: actor origin.
- Camera center for `plusY`:
  `(-0.061, 0.658+687.858, 88.897)` = `(-0.061, 688.516, 88.897)`.
- Camera rotation: look-at from that position toward the target.
  Horizontal FOV: **18.0°** (square 1280×1280 output).
- Radius used for framing: `extent.Size() = 103.758`; distance
  `= radius*1.05 / tan(9°) = 687.858` Unreal units.
- No lens shift, no roll; camera at actor-center height.
- Lighting (all `ADirectionalLight`, mobility Movable):
  - key: rotation `(-25°, 225°, 0°)`, intensity **5.0**, white, shadows on;
  - fill: rotation `(-15°, -45°, 0°)`, intensity **2.5**, colour
    `(0.85, 0.90, 1.0)`, shadows off;
  - rim: rotation `(-10°, 90°, 0°)`, intensity **4.0**, colour
    `(1.0, 0.95, 0.9)`, shadows off.
- `ASkyLight` was spawned with `SourceType=SLS_SpecifiedCubemap` and
  `RecaptureSky()`, intensity 0.6, but `UThumbnailManager::Get().AmbientCubemap`
  was null in this commandlet, so there was no meaningful ambient cubemap
  contribution. The background is the render target/world black (the lit
  subject is what matters).
- Capture settings: `SCS_FinalColorLDR`, RT `RTF_RGBA8`,
  `ClearColor=(0.015, 0.015, 0.02, 1)`, no capture every frame/movement,
  persistent render state, show flags Hair=1 Lighting=1 Atmosphere=1.

Pixel facts for the delivered PNG: 1280×1280 RGBA, 772,042 bytes, SHA-256
`cd6af13d0b4ffd17b009d6a90808368a97b2ab80d2f70e3dd888faacb2096854`;
120,601 pixels have max(R,G,B)>8, subject bbox `(374,170)-(906,1171)`, mean
luma 7.96/255. Use `scripts/ue_persona_mc_tina_ue_reference.py` to regenerate
the manifest.

## Important caveat: missing strand hair in the SceneCapture2D image

The selected groom is stored under the character's `Peachfuzz` slot (recorded
in prior findings), and the log confirms that `Peachfuzz` is the one
non-null `UGroomComponent`: `G_Hair_F_Ponytail_MessyWavy_01` with the
`GB_Hair_F_Ponytail_MessyWavy_01` binding, `visible=1`, `compiling=0`,
`numLODs=8` after the compile wait. The other five groom components had
`groom=null`. `ViewportSettings.always_use_hair_cards` is false and
MessyWavy has no hair cards, so it depends on the HairStrands path. The
SceneCapture2D candidates (including after the compile wait, texture
streaming force, and a warm-up capture) still show no strand hair. This is a
known limitation of this delivered capture; its exact root cause was not
established. The body, face, skin textures, top, shorts and A-pose are real
UE 5.9 preview rendering. A hair-inclusive reference still needs an editor
viewport/FSceneView capture path (or a later HairStrands-in-SceneCapture fix).
The two optional eyebrow/eyelash selections were already documented missing
from the package; they are not in this capture either.

The commandlet also did not touch any asset: it uses `LoadObject`, preview API
calls and temporary actors/render targets only.


## Round 6: hair-inclusive capture path (final)

Round 6 closes the missing-strand-hair caveat. The commandlet now creates a
second preview actor in a temporary `FMetaHumanHairViewScene` —
`FThumbnailPreviewScene`-based — and renders with the ordinary
`FSceneViewFamily`/`BeginRenderingViewFamily` path, *not* an
`ASceneCapture2D`.

### Why the SceneCapture2D image had no hair

- `FViewInfo::AllowGPUParticleUpdate()` is
  `!bIsPlanarReflection && !bIsSceneCapture && !bIsReflectionCapture`
  (`Engine/Source/Runtime/Engine/Public/SceneView.h:1971`).
- `FSceneRenderer::PreVisibilityFrameSetup`
  (`Renderer/Private/SceneVisibility.cpp:5078–5086`) runs the HairStrands
  `ProcessBindingSurfaceUpdate` bookmark, but runs
  `ProcessGuideInterpolation` and sets `bHasHairStrandsBookmarks = true` only
  if `Views[0].AllowGPUParticleUpdate()` is true. Later, line 5124 gates
  `ProcessGuideDeformation` on that bookmark.
- `SetupViewFamilyForSceneCapture` sets `ViewInitOptions.bIsSceneCapture = true`
  for every SceneCapture2D/cube (`Renderer/Private/SceneCaptureRendering.cpp:758`).
  So guide interpolation/deformation is explicitly skipped for the
  SceneCapture2D path.
- `FThumbnailPreviewScene::CreateView` creates an ordinary `FSceneView` with
  `bIsSceneCapture=false`, so the same Hair=1 flag, same groom binding and same
  preview-actor setup get the guide work. The new route produced the visible
  MessyWavy hair in `mc-tina-ue-reference-hair.png`.

### Additional diagnostics (run 5; all no-op because everything was already enabled)

- `CUSTOM_HAIR_ENV groomEnabled=1 supportHairStrandGeometry=1 shaderPlatform=52`.
- Explicit `IConsoleManager::FindConsoleVariable(...)->Set(1, ECVF_SetByCode)`
  for `r.HairStrands.Enable`, `.Strands`, `.Cards`, `.Meshes`, `.Binding`,
  `.Simulation`; all were already 1 and stayed 1. Values logged as
  `CUSTOM_HAIR_CVAR <name> before=1 after=1`.
- `CUSTOM_GROOM_STATE Peachfuzz bUseCards=0 registered=1 renderState=1 groups=1`;
  in-memory `Groom->SetGroomAsset(Groom->GroomAsset, Groom->BindingAsset)`
  left `components=6 totalGroups=1`. Nothing was saved.
- `ShowFlags.Hair=1` was logged. There is no 5.9 `Groom` ShowFlag.
  `ESceneCapturePrimitiveRenderMode` has only `PRM_LegacySceneCapture`,
  `PRM_RenderScenePrimitives`, `PRM_UseShowOnlyList` (no `ForceShowAll`);
  default `PRM_RenderScenePrimitives` was used, and no show-only/hidden list
  was set.

### Round 6 camera and lighting (hair image)

- FOV `18.001738°`, body-bounds origin `(-0.061, 3.686, 85.661)`, body sphere
  radius `100.374`; `zoom factor 0.95`; `orbit pitch 0°`; `orbit yaw 180°`;
  `ViewOrigin = (0,0,-85.661)`. Distance is
  `afterExpand(BodyBounds).GetBox().GetExtent().Size() / tan(FOV/2)` inside
  `FThumbnailPreviewScene::CreateView`.
- No manual key/fill/rim lights in this view. `FThumbnailPreviewScene` defaults:
  base directional light rotation `(304.736, 39.84, 0)` intensity 0.2 and
  sky brightness 1.69; `DirectionalLight2` rotation `(-40,-144.678,0)`
  intensity 5.0; `DirectionalLight3` rotation `(299.235,144.993,0)`
  intensity 1.0. `bCreateSkySphere=false`, `bSetSkyCubeMap=false`,
  `bCreateFloorPlane=false` (black background).
- The path uses `FSceneViewFamilyContext` with `FEngineShowFlags(ESFIM_Game)`,
  `DisableAdvancedFeatures()`, MotionBlur=0, LOD=0, Hair=true,
  ScreenPercentage=false, `FLegacyScreenPercentageDriver(ViewFamily, 1.0f)`,
  active view-extension setup, `GetRendererModule().BeginRenderingViewFamily`,
  `FlushRenderingCommands()`, and the same RGBA8 RT `ReadPixels` +
  `PNGCompressImageArray` writer.
- Round 6 module build: `Result: Succeeded`, 8.01 s. Run 5 commandlet:
  `DONE ok=1 customSaved=1 hairViewSaved=1 totalSeconds=432.513`
  (commandlet-time 432.96 s), full process 661.8 s, peak memory 21,338 MB.
- Hair image: 774,563 bytes, SHA-256
  `d0d2f94d91d3f0308ecf50a32f70d7c9eb1de44127c76075004128fae16218cf`;
  validator 131,996 pixels >8, bbox `(326,59)–(954,1245)`, max channel 209.
  Its report/log/pixel manifest and build log sit next to it in the visual
  board directory with the `-hair` suffix.

The Round 5 files are untouched; Round 6 uses new `-hair` output names. An
`ASceneCapture2D` remains in the code because the old reference and its
diagnostics are retained, but the final hair-inclusive file comes from the
`FSceneView` path.


## Round 7: matched Persona comparison camera

`CreateMatchedPerspectiveView` now renders a second ordinary `FSceneView` on
the same `FMetaHumanHairViewScene` actor/world after the Round 6 capture.
It follows the exact comparison camera from Rust:
`persona_gpu.rs:4200-4210` (`render_persona_comparison_rgba`:
bounds `(-0.125,1.431,-0.072)..(0.125,1.764,0.153)`, yaw 2°, pitch 0.5°,
fit_pad_y 1.02, fit_pad_x 1.00, target_y_bias 0.0) and
`persona_gpu.rs:2533-2577` (`persona_camera_for_bounds`; literal
`fov_y_deg=35.0`, vertical FOV). Computed: center `(0,1.5975,0.0405)`,
extent `(0.25,0.333,0.225)`, cam_dir
`(0.034898166,0.008726535,0.999352753)`, fit_half_y 0.169829994,
fit_half_x 0.128850043, dist 0.574631929 m, near 0.0287316 m,
far 2.7718289 m, focal 2029.8207 px at 1280.

### UE coordinate calibration

The Round 5 formula assumed UE +X was front. The actual spawned MetaHuman
preview actor faces +Y (`plusY` SceneCapture is the face; `plusX` is a
profile), so the camera uses Persona x(right)→UE x, Persona y(up)→UE z,
Persona z(front)→UE y. The target is the actual UE face component bound center
`(0.0027,-0.9379,156.0756)`; vertical alignment uses the preview FaceMesh
top Z=169.166 and persona head top 1.7284 -> target 1.5975 difference
(13.09 cm). Face bounds logged: origin `(0.003,-0.938,132.122)`, box extent
`(17.900,10.676,37.043)`, sphere radius 42.504.

### Resulting camera (UE cm)

- target `(0.0027,-0.9379,156.0756)`;
- eye `(2.0080,56.4881,156.5771)`;
- forward `(-0.034898166,-0.999352773,-0.008726536)`;
- rotation pitch −0.5°, yaw −92.0°, roll 0°;
- vertical FOV 35.0°, aspect 1.0, near 2.87316, far 277.18289;
- `FSceneView` constructed with canonical UE `ViewRotationMatrix`;
  `bIsSceneCapture=false`, Hair=1, DisableAdvancedFeatures, MotionBlur=0,
  LOD=0, ScreenPercentage=false, `FLegacyScreenPercentageDriver(1.0)`.
- Lighting is unchanged `FThumbnailPreviewScene` defaults (camera-only match;
  no Persona studio lights replicated). The opposite-yaw candidate (-2°) was
  rendered to `/tmp` as a sanity check, not delivered.

Files: `mc-tina-ue-reference-matched.png` (1280×1280, 1,401,601 B,
sha256 `205714ec3a16c7dc3caea84f24bcb3824c928147935ae3626661d82f66f743cf`),
`-matched-manifest.json`, `-matched-report.txt`, `-matched-run.log.gz`,
`-matched-build.txt`, and the 1280×640 `-matched-parity.png` board (left UE
matched, right `mc-tina-textured-neutral.png`). Round 7 run 6:
`DONE ok=1 customSaved=1 hairViewSaved=1 matchedSaved=1 totalSeconds=1052.769`;
full process was slow (the ADD_EDIT phase took 558.556 s) but completed.
The matched framing is close to the Persona tile, not pixel-identical; no
scale/crop tweak was applied.
