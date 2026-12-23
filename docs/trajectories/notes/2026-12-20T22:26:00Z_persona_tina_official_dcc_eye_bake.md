# 2026-12-20T22:26:00Z_persona_tina_official_dcc_eye_bake

- **Timestamp:** `2026-12-20T22:26:00Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona-native-import`
- **Verifier:** `PASS` via `UnrealEditor-Cmd -run=PersonaEyeBake with TextureGraph.AllowCommandlets=1, zsh /tmp/persona-tina-authored-eyes.rrq3iB/integrate_verified_bake.sh, GLB/PNG/groom byte comparisons, Studio pose landmark check, and Lacrimal Prep Receipt.json` (repaired=True)

## Task
Diagnose Unreal Texture Graph initialisation during the official Tina eye bake, verify the official image outputs and native Studio captures, and prepare authentic tear-line source data.

## Context
Local Unreal Engine 5.9 MetaHuman Character and Texture Graph, installed arm64 Mac Metal Editor, and local Tina Creator and Persona documents.

## Trajectory
### Turn 1
**Action:**
```
Inspect the failed eye-bake.log and the installed UE TextureGraphEngine InitEngineInternal, BlockCommandlets, and TG_AsyncExportTask code.
```
**Observation:**
```
Earlier run instantiated the editor engine object but had no Blobber and exited 1. The supported TextureGraph.AllowCommandlets setting defaults false. Rendering RHI alone did not allocate the guarded subsystems.
```

### Turn 2
**Action:**
```
Set TextureGraph.AllowCommandlets=1 under [ConsoleVariables] in the isolated DefaultEngine.ini and add public TextureGraph update/run preflight before TryAddObjectToEdit. Rebuild with UE 5.9 Build.sh PersonaGroomEditor Mac Development -NoHotReload -NoUBTMakefiles -NoUBA.
```
**Observation:**
```
UnrealBuildTool compiled and linked the isolated module. Configuration log set the CVar and commandlet explicitly verified live Blobber before opening Tina.
```

### Turn 3
**Action:**
```
Run UnrealEditor-Cmd /tmp/persona-tina-authored-eyes.rrq3iB/PersonaGroom.uproject -run=PersonaEyeBake -Character=/Game/Tina/MC_Tina.MC_Tina -Out=/tmp/persona-tina-authored-eyes.rrq3iB/output-enabled -AllowCommandletRendering -RenderOffScreen -unattended -nosplash -nop4 -stdout -FullStdOutLogOutput.
```
**Observation:**
```
The engine baked both actual MID_MI_Eye_*_MHC_Editable_0 materials to 2048×2048 PNGs and logged result 0, 0 errors.
```

### Turn 4
**Action:**
```
Run zsh /tmp/persona-tina-authored-eyes.rrq3iB/integrate_verified_bake.sh from fp-engine, which calls attach_persona_dcc_eyes.py and the normal foreplay-editor --persona-source entrypoint for front, profile, left gaze and blink.
```
**Observation:**
```
All four views passed. The normal viewer kept 2 skins, 2 authoring clips, 6 editable controls and 68,005 pinned groom roots. Visually measured exact pupils moved left 13.31 and 11.45 px at gaze 0.7 and both vanished at full blink.
```

### Turn 5
**Action:**
```
Compare encoded input/output GLB buffer prefixes, existing accessors/materials, embedded official PNG byte streams, and exact pose-take and groom payload bytes after their header. Stage native screenshots under the separate local Official DCC Eye Bake study.
```
**Observation:**
```
Only eye assignments and appended material maps differ. All original geometry, UV, skeleton, morph, source animation and groom payload bytes agree. Both baked eye maps are embedded byte-for-byte.
```

### Turn 6
**Action:**
```
Compile /tmp/persona-tina-lacrimal.c8U801/extract.rs from exact native DNA source modules and verify against studio eye-study GLB. Extract the original mask and normal maps with the previously verified UE asset exporter.
```
**Observation:**
```
21 eye-part weighted head joints match Studio joint ordering. Exact data contains 276 eye-edge and 552 eye-shell vertices. Existing fitted head vertex layout error tops out at 0.00052604 mm. Eyelid pose data is ready for later transparent optics integration.
```

## Verifier Notes
Actual official DCC eye base maps now render in native Studio. The prior source-map approximation stays separate. Dedicated tear-line opacity/transmittance/refraction rendering remains open.
