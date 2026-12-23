# GroomCppProbe — temporary UE 5.9 editor module for HairDescription access

This directory is the source for the C++ probe that produced
`port_mounts/persona-mc-tina-groom-cpp.json` and the guide-vertex binary.
The measured findings are in `docs/persona/mhpkg-groom-cpp-findings.md`.

It is **not** a game module and is not wired into the repository build. Copy
it into the staged `/tmp/mc_tina_ue` project for a run; the repo's Rust/Cargo
files are not touched.

## Files

| File | Purpose |
| --- | --- |
| `GroomCppProbe.cpp` / `.h` | `UGroomCppProbeCommandlet`; calls `UGroomAsset::LoadHairDescription(EHairDescriptionType::Source)`, reads `FHairDescription` attributes, reports counts/bounds/samples/FNV hashes and writes the guide binary. |
| `GroomCppProbe.Build.cs` | Module rule: `Core`, `CoreUObject`, `Engine`, `HairStrandsCore`. |
| `mc_tinaEditor.Target.cs` / `mc_tina.Target.cs` | Project targets. `ExtraModuleNames.Add("GroomCppProbe")`. |
| `ubt_trace_hook.cs` / `UbtTraceHook.csproj` | Only needed for this host's read-only `~/Library/Application Support/Epic/UnrealBuildTool` sandbox restriction. See "Build workarounds" below. |

## Setup in `/tmp/mc_tina_ue`

1. Create `Source/GroomCppProbe/` and copy the three module files there.
2. Copy `mc_tinaEditor.Target.cs` and `mc_tina.Target.cs` to `Source/`.
3. Add to `mc_tina.uproject`:
   ```json
   "Modules": [
     { "Name": "GroomCppProbe", "Type": "Runtime", "LoadingPhase": "Default" }
   ],
   "Plugins": [
     { "Name": "HairStrands", "Enabled": true }
   ]
   ```
   (append to the existing Plugins array; keep the original MetaHumanCharacter,
   PythonScriptPlugin and EditorScriptingUtilities entries).

### Build workarounds observed in this sandboxed session

A plain `Build.sh` invocation did not get as far as compiling:

- `UnrealBuildTool` tried to back up
  `/Users/xmacbookm5/Library/Application Support/Epic/UnrealBuildTool/Trace-backup-...uba`
  and failed with `UnauthorizedAccessException ... Operation not permitted`.
- `-Session=local` skips that trace backup, but normally leaves
  `EpicGames.UBA.ITrace.GlobalTrace.Path` null, so UBA then dies with
  `Exception: UBA executor is not expected to be invoked from a recursive UBT call.`
- The UBA default root is `~/.epic/UnrealBuildAccelerator`, which was also not
  writable from this session; one retry spammed
  `UbaStorageServer - Failed to create directory ...` (the 913 MB temp log was
  truncated and the retry was stopped). Use `-UBARootDir=/tmp/mhpkg_uba_root`.
- UBA's file-write detour then refused to register the PCH write
  (`UbaSessionServer - Refusing to register create-for-write ... dir not populated`,
  followed by missing `SharedPCH...h.gch`). Passing `-NoUBA` makes UBA run
  without the detour (`[NoUba]` action labels) and the compile/link succeeds.

The smallest working combination was:

1. Build `ubt_trace_hook.cs` into a .NET library using the engine's bundled
   `dotnet` (or any net10.0 SDK):
   ```sh
   mkdir -p /tmp/mhpkg_ubt_hookproj /tmp/mhpkg_ubt_trace
   cp ubt_trace_hook.cs /tmp/mhpkg_ubt_hookproj/StartupHook.cs
   cp UbtTraceHook.csproj /tmp/mhpkg_ubt_hookproj/UbtTraceHook.csproj
   cd /tmp/mhpkg_ubt_hookproj
   DOTNET_CLI_HOME=/tmp/mhpkg_ubt_home \
   HOME=/tmp/mhpkg_ubt_home \
     "/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/ThirdParty/DotNet/10.0/mac-arm64/dotnet" \
     build -c Release -o /tmp/mhpkg_ubt_hook
   ```
   The hook registers a global UBA trace at `/tmp/mhpkg_ubt_trace/Trace.uba`
   when the UBA assembly loads. That satisfies UBA's path check while
   `-Session=local` avoids the unwritable backup directory.
2. Build the editor target:
   ```sh
   DOTNET_STARTUP_HOOKS=/tmp/mhpkg_ubt_hook/UbtTraceHook.dll \
   "/Users/Shared/Epic Games/UE_5.9/Engine/Build/BatchFiles/Mac/Build.sh" \
     mc_tinaEditor Mac Development \
     -Project=/tmp/mc_tina_ue/mc_tina.uproject \
     -WaitMutex -FromMsBuild -NoLog -Session=local \
     -UBARootDir=/tmp/mhpkg_uba_root -NoUBA
   ```
   Keep stdout in a file and cap/kill it if it exceeds a few MB. On this
   machine the successful build took ~6 s after the first pass and ended in
   `Result: Succeeded`.

If the process has normal write access to the user Application Support
directory, none of the hook/Session/no-detour workarounds should be needed.
They are recorded because they were required here.

### Source-level details that required a fix

- `UGroomAsset::GetHairDescriptionType()` is private in 5.9 (compiler error if
  used); call `LoadHairDescription(EHairDescriptionType::Source)` explicitly.
- `FHairDescriptionGroups::IsValid()` is declared in `GroomAsset.h` but is not
  exported from the module on Mac (`ld: symbol(s) not found`). The probe uses
  `HairGroups.Num() > 0` instead. `FHairDescription::IsValid()` is exported
  and was called.

## Run

Write the three asset paths in this working order (see the load-order note):

```text
/Game/Fab/MetaHuman_Updo_Dutch_Braid_Groom_00/Hair_M_UpdoDutchBraid/Hair_M_UpdoDutchBraid
/Game/Fab/MetaHuman_Long_High_Ponytail_Groom/Hair_L_HighPonytail/Hair_L_HighPonytail
/Game/Fab/Ponytail_MessyWavy_Hair_-_MetaHuman_Groom_HairCard_00/G_Hair_F_Ponytail_MessyWavy_01
```

Then:

```sh
cd /tmp/mc_tina_ue
"/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/Mac/UnrealEditor-Cmd" \
  /tmp/mc_tina_ue/mc_tina.uproject -run=GroomCppProbe \
  -Out=/tmp/mhpkg_groom_cpp_raw.txt \
  -AssetList=/tmp/mc_tina_ue/groom_cpp_assets.txt \
  -GuideBin=/tmp/mhpkg_groom_cpp_guides.bin \
  -FullVertexBin=/tmp/mhpkg_groom_cpp_full_vertices.bin \
  -StrandMetaBin=/tmp/mhpkg_groom_cpp_strand_meta.bin \
  -unattended -nullrhi -nop4 -nosplash -stdout -FullStdOutLogOutput \
  -DDC-ForceMemoryCache
```

The commandlet returns result 0 and prints `DONE 1`. `UnrealEditor-Cmd`
itself exits 1 in this environment because the engine's warning/error summary
sets the process exit code after the commandlet completes. Check the
`GroomCppProbe` log lines / raw `DONE 1` for success.

The `-DDC-ForceMemoryCache` flag is required here because the local Zen DDC is
not writable (same reason as the previous Python probes).

### Load-order note

With the original manifest order (`Hair_L_HighPonytail` first), the **first**
`LoadObject<UGroomAsset>` returned null and the probe's
`FPackageName::DoesPackageExist` / `IFileManager::FileExists` checks returned 0
although the file existed and was readable from Python. The same path then
loaded normally once `Hair_M_UpdoDutchBraid` had loaded first. This was
reproduced with Python `unreal.load_asset`, with the module removed from the
uproject, and in a real-content project copy (no symlink), so it is not a
C++ API issue; the cause is unresolved. The list above (Updo first) is the
validated order for this host.

## Output schema (commandlet raw TSV)

The commandlet writes `#MC_TINA_GROOM_CPP_PROBE_V1` followed by tab-separated
records. `scripts/ue_persona_groom_cpp_probe.py` converts these into the
ignored JSON/TXT under `port_mounts/`. The important records are:

- `HGINFO` rows: `GetHairGroupsInfo()` fields (metadata; excludes guide curves
  from `NumCurves`, as before).
- `DESC`: `FHairDescription::GetNumStrands()` / `GetNumVertices()`.
- `COUNTS`: total strands, vertices, summed strand vertex counts, guide
  strands, guide vertices, out-of-range count, non-finite count, and whether
  the sum matches.
- `BOUNDS_ALL` / `BOUNDS_GUIDES`: actual source-vertex minima/maxima.
- `HASH_ALL` / `HASH_GUIDES`: 64-bit FNV-1a over the raw FVector3f bytes.
- `STRANDGROUP`: per-GroupID strand/vertex totals, split into guide/non-guide.
- `DGROUP`: `GetHairDescriptionGroups()` Info and raw builder counts.
- `PLATFORM_GROUPS`: `GetHairGroupsPlatformData().Num()`.
- `GUIDEBIN`: guide-vertex triple count, byte count and asset order.
- `FULLSEGMENT_VERTEX` / `FULLSEGMENT_STRAND`: per-groom start/count/byte
  offsets into the two full-geometry files.
- `FULLBIN_VERTEX` / `FULLBIN_STRAND` and their `_OK` rows: full-file byte
  counts, element counts and write success.

The guide binary is exactly the concatenation of `FVector3f` triples for
guide-flagged strands (`Strand::Guide == 1`) in asset-list order (Updo, High,
Messy), ascending strand index, then vertex order. `scripts/ue_persona_groom_cpp_probe.py`
recomputes each segment's bounds and FNV hash from the binary and asserts they
match the raw output.

## Full strand bundle (all vertices)

The optional `-FullVertexBin` and `-StrandMetaBin` arguments produce the full
geometry for Persona consumption:

- `persona-mc-tina-groom-cpp-strand-vertices.bin`: 137,704,536 bytes =
  11,475,378 little-endian float32 `x,y,z` triples. No header. Groom order
  is raw asset order (Updo, High, Messy), then VertexID ascending inside each
  groom. VertexID order is strand order concatenated.
- `persona-mc-tina-groom-cpp-strand-meta.bin`: 3,382,404 bytes = 281,867
  records × 12 bytes, one record per strand. Record layout (little-endian):
  `int32 vertex_count` at offset 0, `int32 guide_flag` at 4
  (0 ordinary, 1 guide = `Strand::Guide == 1`), `int32 group_index` at 8
  (raw `Strand::GroupID`, matching `groups[].group_index`).
- `persona-mc-tina-groom-cpp-strand-manifest.json`: the compact manifest with
  file sha256, per-groom vertex/strand start indices and byte offsets, counts,
  guide counts, group totals, bounds, and per-groom FNV hashes.

To use the vertex buffer: for groom `g`, take its `vertex_start_index` /
`strand_start_index`; iterate its `strand_count` metadata records; maintain
a running `vertex_cursor = vertex_start_index + sum(earlier vertex_count)`; the
strand's vertices are the next `vertex_count` float32 triples at
`vertex_cursor * 12`. Guide vertices are those in records with
`guide_flag == 1`; their concatenation matches the earlier guide-only binary
byte-for-byte. There are no per-strand start offsets stored separately because
they follow from the prefix sum of `vertex_count`.

`scripts/ue_persona_groom_cpp_probe.py --full-vertices ... --strand-meta ...`
reads both files, checks the per-groom FNV/bounds, checks strand length sums,
guide counts, group totals, and rebuilds the guide-only file from the full
buffer; it reports `full_strand_bundle.verified`. Both files are explicitly little-endian; on a big-endian host use struct/int.from_bytes rather than `array('f')`/`memoryview.cast('f')` without a byteswap.

## Round 8 additions: attribute census, binding root data, texture platform data

The extended `GroomCppProbe.cpp` accepts these optional arguments without
changing the Round 5–7 output contract:

- `-AttrOutDir=<dir>` — writes raw little-endian float32 arrays for all three
  grooms (vertex width, vertex RGB, computed root direction; MessyWavy also has
  a strand-width array) and adds Round 8 `ATTR_*` records to the TSV. Output
  filenames use the slugs `updo-dutch-braid`, `high-ponytail`, `messy`; the
  initial round dumped only MessyWavy, the follow-up added all three (also
  recorded in `port_mounts/persona-mc-tina-groom-attrs-all-grooms.json`).
- `-BindingList=<file>` — one `UGroomBindingAsset` object path per asset line
  (same order as `-AssetList`). The commandlet waits for the async binding
  build with `FGroomBindingCompilingManager::FinishCompilation`, then records
  group/header counts. For MessyWavy it decodes the binding root triangles and
  computes source-root-to-bound-triangle distances. Render roots are mapped
  through the deterministic `GroomBuilder` curve shuffle before comparison.
- `-TextureList=<file>` — one `UTexture2D` package/object path per line. Under a
  real RHI run (no `-nullrhi`), the probe calls
  `UpdateResourceWithParams(Synchronous)`, `BlockOnAnyAsyncBuild`,
  `FTextureCompilingManager::FinishCompilation`,
  `WaitForPendingInitOrStreaming`, then logs `GetPlatformData()` (PixelFormat,
  dimensions, mips) and `GetCPUCopy()` state. There is no
  `TryGetPlatformData`/`GetCachedCPUCopy` API in UE 5.9.

The Round 8 lists and results are in `port_mounts/persona-mc-tina-groom-attrs-*`.
Use [scripts/ue_persona_groom_attr_probe.py](../../scripts/ue_persona_groom_attr_probe.py)
to normalize the original raw TSV and verify its four gzip-compressed
MessyWavy arrays against C++ FNV-1a64, uncompressed SHA-256 and gzip
round-trip (`persona-mc-tina-groom-attrs-all-grooms.json` has all ten canonical
arrays after the all-groom follow-up). Full findings:
[docs/persona/mhpkg-groom-attrs-round8.md](../../docs/persona/mhpkg-groom-attrs-round8.md);
renderer follow-up:
[docs/persona/mhpkg-visual-board.md](../../docs/persona/mhpkg-visual-board.md#round-8-corrected-hair-source-attributes-replace-all-earlier-hair-heuristics).

Two read-order pitfalls matter for anyone extending this probe: wait for the
binding `FinishCompilation` before reading `GetHairGroupsPlatformData()`, and
remember that the render strand array is shuffled by `GroomBuilder` while the
guide/sim array is not. A direct render-root pairing is wrong (mean 10.737 cm);
after the exact shuffle it is mean 0.00665 cm for MessyWavy.
