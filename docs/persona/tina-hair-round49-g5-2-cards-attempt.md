# Round 49 — timeboxed G5-2 cards attempt (blocked before compile)

**Result: no card data dumped; no `GroomCardsAsset` receipt created.** The UE
5.9 restage got as far as staging + extending the C++ probe + building the UBT
trace hook, then UBT failed on a missing **engine** precompiled-rules
assembly. That is an environment blocker (engine Intermediate gone), not a
probe-code error. Stopped there; no fake placeholder pass, no endless restage.

## What was done
- Restaged `/tmp/mc_tina_ue` from the surviving symlinked `/tmp/mc_tina_look_ue`
  (Content → `/tmp/mc_tina_stage/MC_Tina/...`) + the three source files under
  `Source/GroomCppProbe/` + `Source/mc_tina{,Editor}.Target.cs`; uproject got
  `Modules:[GroomCppProbe]` and `HairStrands` plugin.
- Extended `scripts/ue_persona_groom_cpp_probe_src/GroomCppProbe.cpp` to read
  the card source description (`GroomAssetCards.h` +
  `FHairGroupsCardsSourceDescription` / `UHairGroupsCards…`):
  per card entry: GroupIndex, LODIndex, GuideType, bInvertUV, CardsInfo
  (`NumCards`, `NumCardVertices`), ImportedMesh path; per texture: path, sizeX,
  sizeY, layout; and for the ImportedMesh's `FStaticMeshRenderData::LODResources`:
  vertex count, index count, section count, vertex-position FNV-1a hash and
  index-buffer FNV-1a hash (`CARDS_COUNT`, `CARD_ENTRY`, `CARD_TEXTURES`,
  `CARD_TEXTURE`, `CARD_MESH`, `CARD_LOD`).
- Built the UBT dotnet trace hook `/tmp/mhpkg_ubt_hook/UbtTraceHook.dll` OK.

## Exact blocker
```
Running dotnet .../UnrealBuildTool.dll mc_tinaEditor Mac Development -Project=/tmp/mc_tina_ue/mc_tina.uproject -WaitMutex -FromMsBuild -NoLog -Session=local -UBARootDir=/tmp/mhpkg_uba_root -NoUBA
Failed to start FileMapping fd server - readers may fail to attach mappings
Unhandled 1 aggregate exceptions
Precompiled rules assembly '/Users/Shared/Epic Games/UE_5.9/Engine/Intermediate/Build/BuildRules/UE5Rules.dll' does not exist.

Result: Failed (OtherCompilationError)   EXIT=6
```
`/Users/Shared/Epic Games/UE_5.9/Engine/Intermediate/Build` is essentially
empty (no `UE5Rules.dll` anywhere under Engine/tmp/home). A previous
successful probe build (Dec 20) only ran 2 compile actions from that rules
assembly, so this looks like the engine Intermediate was cleaned since.
`GroomCppProbe.cpp` was not compiled, so its card-dump code remains unverified.
No UBT help option found quickly to rebuild the rules assembly (timeboxed).

## Next step when engine rules are restored
1. Re-run the UBT command above (log `/tmp/mhpkg_groom_card_build.log`).
2. Run UnrealEditor-Cmd `-run=GroomCppProbe -Out=/tmp/mhpkg_groom_card_raw.txt`
   with the 3 asset paths (Updo, High, Messy order) + `-unattended -nullrhi
   -nop4 -nosplash -stdout -FullStdOutLogOutput -DDC-ForceMemoryCache`.
3. Parse `CARDS_COUNT/CARD_ENTRY/CARD_TEXTURE/CARD_LOD` into a persisted
   `GroomCardsAsset` receipt (label provenance `source-recovered`; atlas
   sha256 from the actual CardsAtlas uasset/PNG bytes) — only if the dump
   really contains card mesh buffers. Until then `cards_enabled=false`
   remains an authored placeholder and G5-2 stays FAIL.
