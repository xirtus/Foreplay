# MC Tina `.mhpkg` groom C++ probe: actual HairDescription vertices

**Status: success for all three grooms.** A temporary UE 5.9 editor module
loaded the real `GroomAsset` objects and called the C++ hair-description API
directly. It read non-empty strand and guide vertex data from the asset (not
from a render, and not synthetic).

> Round 8 follow-up (width/color/root-direction attributes, GroomBinding seat data, built texture formats): [mhpkg-groom-attrs-round8.md](mhpkg-groom-attrs-round8.md).

This is the C++ follow-up to
[mhpkg-groom-export-findings.md](mhpkg-groom-export-findings.md) and
[mhpkg-groom-outfit-findings.md](mhpkg-groom-outfit-findings.md). The previous
Python/export round could only reach metadata; the C++ route now yields the
source vertex positions.

- Engine: `5.9.0-61469031+++UE5+Release-5.9`, editor commandlet
  `GroomCppProbe`, target `mc_tinaEditor Mac Development`.
- Result JSON: [persona-mc-tina-groom-cpp.json](../../port_mounts/persona-mc-tina-groom-cpp.json)
- Text view: [persona-mc-tina-groom-cpp.txt](../../port_mounts/persona-mc-tina-groom-cpp.txt)
- Raw commandlet TSV: [persona-mc-tina-groom-cpp-raw.txt](../../port_mounts/persona-mc-tina-groom-cpp-raw.txt)
- Guide vertices: [persona-mc-tina-groom-cpp-guides.bin](../../port_mounts/persona-mc-tina-groom-cpp-guides.bin)
- Full strand vertices (all 11,475,378 points):
  [persona-mc-tina-groom-cpp-strand-vertices.bin](../../port_mounts/persona-mc-tina-groom-cpp-strand-vertices.bin)
- Per-strand lengths / guide flags / group indices:
  [persona-mc-tina-groom-cpp-strand-meta.bin](../../port_mounts/persona-mc-tina-groom-cpp-strand-meta.bin)
- Compact loader manifest:
  [persona-mc-tina-groom-cpp-strand-manifest.json](../../port_mounts/persona-mc-tina-groom-cpp-strand-manifest.json)
- Final UBT build log: [persona-mc-tina-groom-cpp-build.txt](../../port_mounts/persona-mc-tina-groom-cpp-build.txt),
  and the full commandlet stdout log:
  [persona-mc-tina-groom-cpp-run.txt](../../port_mounts/persona-mc-tina-groom-cpp-run.txt).
- C++ module and build recipe:
  [scripts/ue_persona_groom_cpp_probe_src/README.md](../../scripts/ue_persona_groom_cpp_probe_src/README.md)
- Result normalizer and binary verifier:
  [scripts/ue_persona_groom_cpp_probe.py](../../scripts/ue_persona_groom_cpp_probe.py)

The source module is a temporary project module under `/tmp/mc_tina_ue`; no
repository Rust/Cargo file or prior-round file was changed. The deliverables
in the repository are new files only.

## 1. What was read

For each asset the commandlet called
`UGroomAsset::LoadHairDescription(EHairDescriptionType::Source)`, then read
`FHairDescription`'s `VertexAttributes`, `StrandAttributes` and `GroupID`
attributes:

- `TVertexAttributesConstRef<FVector3f> Position = ...GetAttributesRef<FVector3f>(HairAttribute::Vertex::Position)`
- `TStrandAttributesConstRef<int> VertexCount = ...GetAttributesRef<int>(HairAttribute::Strand::VertexCount)`
- `TStrandAttributesConstRef<int> Guide = ...GetAttributesRef<int>(HairAttribute::Strand::Guide)`

`Strand::Guide == 1` identifies guide curves. Vertices are laid out by
strand in strand order (the same cumulative layout `FGroomBuilder` uses).
`GetNumStrands()` counts guide curves as strands; `GetNumVertices()` counts
their vertices too. The raw commandlet output records
`sum_strand_vertex_counts == NumVertices` for all three.

| Groom | desc strands (incl. guides) | guide strands | desc vertices | guide vertices | non-guide strands | non-guide vertices |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Hair_M_UpdoDutchBraid` | 112,791 | 1,087 | 5,702,644 | 54,911 | 111,704 | 5,647,733 |
| `Hair_L_HighPonytail` | 101,071 | 1,578 | 2,657,543 | 34,991 | 99,493 | 2,622,552 |
| `G_Hair_F_Ponytail_MessyWavy_01` | 68,005 | 715 | 3,115,191 | 9,279 | 67,290 | 3,105,912 |
| **Total** | **281,867** | **3,380** | **11,475,378** | **99,181** | **278,487** | **11,376,197** |

These are source-description numbers, read directly from the asset. The
previous round's `HairGroupsInfo` values line up exactly:

- `HairGroupsInfo.NumCurves` total = **278,487** = non-guide strands.
- `HairGroupsInfo.NumGuides` total = **3,380** = guide strands.
- `HairGroupsInfo.NumGuideVertices` total = **99,181** = guide vertices.
- `HairGroupsInfo.NumCurveVertices` total = **11,654,684**, which is the
  builder's curve-point count, not the source `FHairDescription` vertex
  count. The difference is exactly **one ending control point per
  non-guide curve**:
  `11,654,684 - 11,376,197 = 278,487`.
  This holds per groom too (e.g. Updo `5,759,437 - 5,647,733 = 111,704`).
  Guides receive no extra endpoint.

So the apparent mismatch between the older 11,654,684 and the real
`FHairDescription` 11,475,378 is a builder convention, not missing data.

### Per-group counts

The commandlet also read `GetHairGroupsInfo()` and `GetHairDescriptionGroups()`.
`HairGroupsInfo.LODInfos` was empty in this run (`.Num()==0` for all five
groups). Group names below come from the metadata.

| Groom / group | `HairGroupsInfo` curves | metadata guides | metadata guide vertices | desc strands incl. guides | desc vertices | desc guide vertices |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Updo `0_braid` | 20,675 | 200 | 27,803 | 20,875 | 2,926,083 | 27,803 |
| Updo `1_pulled_hair` | 91,029 | 887 | 27,108 | 91,916 | 2,776,561 | 27,108 |
| HighPonytail group `0` | 80,506 | 1,207 | 28,575 | 81,713 | 1,936,282 | 28,575 |
| HighPonytail group `1` | 18,987 | 371 | 6,416 | 19,358 | 721,261 | 6,416 |
| MessyWavy `Group_0` | 67,290 | 715 | 9,279 | 68,005 | 3,115,191 | 9,279 |

`GetHairDescriptionGroups()` returned the same five groups. Its
`Info.NumCurves`, `NumGuides`, `NumCurveVertices` and `NumGuideVertices` equal
`HairGroupsInfo`'s values (the curve-vertex count is the builder count with the
extra endpoints). `GetHairGroupsPlatformData().Num()` returned 2, 2 and 1
respectively (matching the group count); the platform-data bulk payloads were
not read or dumped.

### Actual bounds

All coordinates are UE-space (`FVector3f`), computed directly over the source
vertices in the `FHairDescription`. Full precision is in the JSON.

| Groom | all-vertex bounds min → max | guide-vertex bounds min → max |
| --- | --- | --- |
| `Hair_M_UpdoDutchBraid` | `[-9.127771, -12.915150, 136.598923]` → `[8.878062, 9.927741, 162.424530]` | `[-8.489655, -12.915150, 137.676590]` → `[8.416870, 9.092977, 161.794464]` |
| `Hair_L_HighPonytail` | `[-9.722539, -20.055431, 121.205696]` → `[10.283129, 10.286425, 162.078430]` | `[-8.481236, -19.985405, 121.205696]` → `[9.531169, 9.015714, 161.555725]` |
| `G_Hair_F_Ponytail_MessyWavy_01` | `[-10.540361, -17.578939, 150.112244]` → `[10.634261, 11.993297, 178.016647]` | `[-10.468934, -16.874859, 150.112244]` → `[10.634261, 11.295316, 177.854065]` |
| **Union of all 3** | `[-10.540361, -20.055431, 121.205696]` → `[10.634261, 11.993297, 178.016647]` | `[-10.468934, -19.985405, 121.205696]` → `[10.634261, 11.295316, 177.854065]` |

### Samples and hashes

`HASH_ALL` / `HASH_GUIDES` are **64-bit FNV-1a** over the raw in-memory
little-endian `FVector3f` bytes (x,y,z float32 per vertex) in vertex order.
They are integrity/identity checks, not cryptographic hashes. Out-of-range and
non-finite vertex counts were 0 for every groom.

| Groom | first all-vertex sample `[x,y,z]` | first guide-vertex sample `[x,y,z]` | FNV all | FNV guides |
| --- | --- | --- | --- | --- |
| `Hair_M_UpdoDutchBraid` | `[-1.690670, -5.169322, 143.096298]` (strand 0, vertex 0; guide flag 1) | same vertex (strand 0 is a guide) | `ce68684ae59c9107` | `0d86c0d978a91a34` |
| `Hair_L_HighPonytail` | `[-0.725192, 8.404694, 156.664688]` (strand 0, vertex 0; guide flag 1) | same vertex (strand 0 is a guide) | `93e69713b37ee404` | `dc11563446c71360` |
| `G_Hair_F_Ponytail_MessyWavy_01` | `[0.959429, 6.647098, 172.781967]` (strand 0, vertex 0; guide flag 0) | `[0.597486, 6.716272, 172.803940]` (strand 60,025, vertex 0) | `2bd161b83bec789a` | `76a49406611db6b7` |

Five "all" and five "guide" samples per groom are stored in the JSON. The
first-strand records show the guide flag and group id as well (Updo strand 0:
143 vertices, guide flag 1, group 0; High strand 0: 35 vertices, guide flag 1,
group 0; Messy strand 0: 30 vertices, guide flag 0, group 0).

## 2. Guide vertex binary dump

[persona-mc-tina-groom-cpp-guides.bin](../../port_mounts/persona-mc-tina-groom-cpp-guides.bin)
contains the **actual guide vertices**, 1,190,172 bytes = 99,181 float32
triples × 12 bytes. Layout: flat little-endian `x,y,z` `float32` triples, no
header; order is asset order in the raw file
(`Hair_M_UpdoDutchBraid`, `Hair_L_HighPonytail`,
`G_Hair_F_Ponytail_MessyWavy_01`), then ascending guide strand index, then
vertex order within the strand. The file's sha256 is
`0cf5d59d99736e3fea024209351577f29d7e3803835051aa0dd3f5e735c21c74`.

| Segment | Byte offset | Guide vertices | Bytes | FNV-1a 64 of segment |
| --- | ---: | ---: | ---: | --- |
| `Hair_M_UpdoDutchBraid` | 0 | 54,911 | 658,932 | `0d86c0d978a91a34` |
| `Hair_L_HighPonytail` | 658,932 | 34,991 | 419,892 | `dc11563446c71360` |
| `G_Hair_F_Ponytail_MessyWavy_01` | 1,078,824 | 9,279 | 111,348 | `76a49406611db6b7` |

`scripts/ue_persona_groom_cpp_probe.py` independently parsed the binary,
recomputed each segment's min/max and FNV hash, and matched both to the
commandlet's `BOUNDS_GUIDES` and `HASH_GUIDES` exactly. The first 5 guide
samples also match positions printed in the raw file. This confirms the file
contains the measured guide point data, not an empty or placeholder dump.

## 2a. Full strand bundle (all 11,475,378 vertices)

The C++ probe was extended with `-FullVertexBin=` and `-StrandMetaBin=` and
rerun on the same three grooms. The three new outputs are:

| File | Size | Contents |
| --- | ---: | --- |
| `persona-mc-tina-groom-cpp-strand-vertices.bin` | 137,704,536 B | all 11,475,378 source vertices as little-endian float32 `x,y,z` triples |
| `persona-mc-tina-groom-cpp-strand-meta.bin` | 3,382,404 B | 281,867 records × 12 B: `int32 vertex_count`, `int32 guide_flag`, `int32 group_index` |
| `persona-mc-tina-groom-cpp-strand-manifest.json` | compact JSON | file sha256, per-groom offsets/counts, group totals, bounds, FNV hashes, verification scope |

`strand-vertices.bin` has no header. Coordinates are little-endian float32 and
the file order is grooms in raw asset order (Updo, High, Messy), then
`VertexID` ascending within each groom (strand order concatenated). Its sha256
is `5fce6f92c467fa24aa30fbbeb8a2b3e4fb09d9527d0f9cdaaa675dd96430c978`.
`strand-meta.bin` is a flat array of 12-byte little-endian records, one per
strand, in the same groom order. Its sha256 is
`e31de655f208a17a2796be4356b99486268169fec5608aded4449b16d15f8a69`.

The record layout is:

| Byte offset in record | Field | Type | Meaning |
| ---: | --- | --- | --- |
| 0 | `vertex_count` | int32 | number of vertices in this strand |
| 4 | `guide_flag` | int32 | `1` for a guide strand (`Strand::Guide == 1`), `0` for an ordinary strand; only 0/1 occur |
| 8 | `group_index` | int32 | raw `Strand::GroupID`; this equals `groups[].group_index` in the manifest in this dataset |

| Groom | vertex start index | vertices | vertex start byte | bytes | strand start index | strands | strand start byte | bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Hair_M_UpdoDutchBraid` | 0 | 5,702,644 | 0 | 68,431,728 | 0 | 112,791 | 0 | 1,353,492 |
| `Hair_L_HighPonytail` | 5,702,644 | 2,657,543 | 68,431,728 | 31,890,516 | 112,791 | 101,071 | 1,353,492 | 1,212,852 |
| `G_Hair_F_Ponytail_MessyWavy_01` | 8,360,187 | 3,115,191 | 100,322,244 | 37,382,292 | 213,862 | 68,005 | 2,566,344 | 816,060 |

To consume the bundle: for groom `g`, start at `g["vertex_start_index"]` in
the vertex file and `g["strand_start_index"]` in the metadata file. Walk the
groom's `strand_count` records while maintaining a running vertex cursor.
For record `i`, read `(vertex_count, guide_flag, group_index) =
struct.unpack_from("<iii", meta, (strand_start_index + i) * 12)`, and the
strand's positions are the next `vertex_count` triples starting at
`vertex_cursor * 12` in the vertex file; advance `vertex_cursor +=
vertex_count`. The per-group totals in the manifest can be used to select a
group; guide vertices are those in records with `guide_flag == 1`.

Minimal Python loader sketch (little-endian host):

```python
import json, struct
m = json.load(open("port_mounts/persona-mc-tina-groom-cpp-strand-manifest.json"))
vb = open("port_mounts/persona-mc-tina-groom-cpp-strand-vertices.bin", "rb").read()
mb = open("port_mounts/persona-mc-tina-groom-cpp-strand-meta.bin", "rb").read()
for g in m["grooms"]:
    cursor = g["vertex_start_index"]
    for i in range(g["strand_count"]):
        off = (g["strand_start_index"] + i) * 12
        vertex_count, guide_flag, group_index = struct.unpack_from("<iii", mb, off)
        positions = struct.unpack_from("<%df" % (vertex_count * 3), vb, cursor * 12)
        # positions is (x0,y0,z0, x1,y1,z1, ...); use guide_flag/group_index here.
        cursor += vertex_count
    assert cursor == g["vertex_start_index"] + g["vertex_count"]
```

The parser re-read both files and verified, for every groom:

- each vertex slice's bounds and FNV-1a exactly equal the raw
  `BOUNDS_ALL` / `HASH_ALL`;
- strand records equal `GetNumStrands()`, their `vertex_count` sum equals
  `GetNumVertices()`, and guide-flag counts/sums equal
  `NumGuides` / `NumGuideVertices`;
- concatenating the guide-flagged strands from the full vertex file equals
  the earlier 1,190,172-byte guide binary **byte-for-byte** and reproduces
  its hash;
- per-group strand/vertex/guide totals recovered from the metadata equal the
  raw `STRANDGROUP` rows;
- all segments are contiguous and the total file sizes are exact.

`full_strand_bundle.verified` and each per-groom check are `true` in the JSON;
the manifest is generated from the same verified data. The 1.19 MB guide-only
binary is retained for compatibility; it is a strict subset of the new
137.7 MB vertex file.

## 3. Build and run facts / blockers

The module compiled with the installed UE 5.9 UBT and Apple clang 21.1.6
(Mac SDK 27.3, min target macOS 14). The final incremental build was
`Result: Succeeded` in 6.52 s with 2 actions (`GroomCppProbe.cpp` compile and
`libUnrealEditor-GroomCppProbe.dylib` link). `UnrealEditor-Cmd` loaded the
module, executed `/Script/GroomCppProbe.GroomCppProbeCommandlet`, and reported
`Execution of commandlet took: 17.40 seconds, PeakPhysMemoryMB=3221` for the
full-geometry run.

**This sandbox makes UBT awkward, and the working invocation is not the plain
one.** The exact blockers seen and the workaround used:

1. Plain `Build.sh` tried to back up
   `~/Library/Application Support/Epic/UnrealBuildTool/Trace-backup-....uba`
   and crashed with `System.UnauthorizedAccessException ... Operation not permitted`.
   The sandbox did not allow that directory write.
2. `-Session=local` skips the trace backup, but UBA then throws
   `UBA executor is not expected to be invoked from a recursive UBT call`
   because `ITrace.GlobalTrace?.Path` is null. A small .NET startup hook
   (`ubt_trace_hook.cs`) created a global UBA trace at
   `/tmp/mhpkg_ubt_trace/Trace.uba` before UBT used it; with
   `DOTNET_STARTUP_HOOKS=<hook>` plus `-Session=local`, UBT advanced.
3. UBA's default data root (`~/.epic/UnrealBuildAccelerator`) was also
   unwritable and spammed repeated
   `UbaStorageServer - Failed to create directory ...` messages (one attempt
   produced a 913 MB temp log, which was stopped, truncated, and not kept).
   `-UBARootDir=/tmp/mhpkg_uba_root` redirects it; logs should always be
   size-capped.
4. With detours enabled UBA refused to register the shared-PCH writes
   (`UbaSessionServer - Refusing to register create-for-write ... dir not
   populated`) and the compiles failed with missing `SharedPCH...gch`.
   Adding `-NoUBA` runs UBA's executor without detour (actions appear as
   `[NoUba]`); the build then succeeds.

Final working build command shape:

```sh
DOTNET_STARTUP_HOOKS=/tmp/mhpkg_ubt_hook/UbtTraceHook.dll \
/Users/Shared/Epic\ Games/UE_5.9/Engine/Build/BatchFiles/Mac/Build.sh \
  mc_tinaEditor Mac Development -Project=/tmp/mc_tina_ue/mc_tina.uproject \
  -WaitMutex -FromMsBuild -NoLog -Session=local \
  -UBARootDir=/tmp/mhpkg_uba_root -NoUBA
```

The full recipe, source files and the startup-hook source are under
[scripts/ue_persona_groom_cpp_probe_src/](../../scripts/ue_persona_groom_cpp_probe_src/README.md).
This was an environment workaround for this sandbox; it is not a claim that
normal UE builds need it.

Two source-level API issues were encountered:

- `UGroomAsset::GetHairDescriptionType()` is private in 5.9 (compile error);
  the probe calls `LoadHairDescription(EHairDescriptionType::Source)` explicitly.
- `FHairDescriptionGroups::IsValid()` is declared in the public header but is
  not exported on Mac (linker `undefined symbols`). The probe uses
  `HairGroups.Num() > 0` instead. `FHairDescription::IsValid()` is exported
  and was called successfully.

The commandlet itself returned result 0 and printed `DONE 1`. The editor
process still exited 1 because its `Warning/Error Summary` had 1 error and
6 warnings; the single error was `LogDerivedDataCache: Error: Unable to use
cache graph 'Installed' because it has no writable nodes available` (the
local Zen DDC path issue, not a probe error). `-DDC-ForceMemoryCache` and the
other nullRHI/unattended flags were the same ones used by the earlier Python
probe.

## 4. Load-order anomaly (observed, cause unresolved)

With the original manifest order (HighPonytail first), the **first**
`LoadObject<UGroomAsset>` returned null:

- `FPackageName::DoesPackageExist` returned 0;
- `TryConvertLongPackageNameToFilename` returned the correct file
  (`../../../../../../../tmp/mc_tina_ue/Content/Fab/.../Hair_L_HighPonytail.uasset`),
  but both `IFileManager::FileExists` and the platform file's `FileExists`
  returned 0 on the resolved absolute path;
- Python `unreal.load_asset` / `EditorAssetLibrary.does_asset_exist` also
  returned false for that path at the same time, though shell `stat`/`open`
  and `os.listdir` succeeded.

After `Hair_M_UpdoDutchBraid` was loaded first, the same HighPonytail path
loaded normally. The failure reproduced with the probe module removed from
the `.uproject` and with a real-content project copy (no `Content/Fab`
symlink). It is therefore not caused by this module or by the C++ load call,
and the cause remains unknown. The validated asset order for the run is:

1. `Hair_M_UpdoDutchBraid`
2. `Hair_L_HighPonytail`
3. `G_Hair_F_Ponytail_MessyWavy_01`

The raw JSON/TXT and the binary use that order; this is noted in
`build.load_order_note`. This is a loader/environment quirk, not a hair-data
result. A later inspector should re-test the manifest order before treating
it as a permanent property.

## 5. What remains unavailable / not done

- We read the **source `FHairDescription`** path (`HairDescriptionBulkData[Source]`),
  not the cooked `FHairGroupPlatformData` bulk payloads. The latter count
  matched (2/2/1) but its internal arrays were deliberately not read.
- Per-group `HairGroupsInfo.LODInfos` was empty, so no per-LOD point counts.
- No render, no Persona import, no runtime groom playback; the point data is
  static asset data.
- The full 11,475,378 source vertices are now in
  `strand-vertices.bin`; per-strand `vertex_count` / `guide_flag` /
  `group_index` are in `strand-meta.bin`. Only positions and those three
  per-strand fields are dumped (no widths/colors/UVs/per-vertex attributes).
- The optional representative card LOD0 OBJ was not re-dumped this round;
  its earlier export measurements and auxiliary OBJ detail remain in
  [mhpkg-groom-export-findings.md](mhpkg-groom-export-findings.md).
- The first-load lookup anomaly above needs a clean-environment
  re-test.

## 6. Disk / temp cleanup

- Repo outputs: main JSON 38,845 B, manifest JSON 8,786 B, TXT 5,339 B, raw TSV
  5,324 B, guide binary 1,190,172 B, strand metadata 3,382,404 B, full
  vertices 137,704,536 B; source and docs are small text files. All C++ probe
  outputs together are ~142 MB (<200 MB).
- A separate experimental 1.0 GB real-content project copy
  (`/tmp/mc_tina_cpp_ue`) created to chase the load anomaly was deleted after
  the test. The 4.8 KB raw TSV and 1.19 MB guide binary are also kept at their
  `/tmp/mhpkg_groom_cpp_*_reordered.*` working paths alongside the copies in
  `port_mounts`; only logs and the temporary project remain otherwise.
- The temporary module build left `/tmp/mc_tina_ue/Intermediate` at ~455 MB
  (already existed/expanded by this build) and the project's `Binaries` at
  ~0.8 MB. `/tmp` free space was ~40 GB at the start of the C++ round and
  ~30 GB at the end; other agents and the system were also changing /tmp.
  The 913 MB UBA spam log was truncated/stopped; final build log is 2.1 KB.
- The full-vertex binary is 137.7 MB and the metadata file is 3.38 MB; the two
  together plus the old guide binary stay under the 200 MB bound.

## 7. Reproduction

1. Copy the source files under
   [scripts/ue_persona_groom_cpp_probe_src/](../../scripts/ue_persona_groom_cpp_probe_src/README.md)
   into the staged `/tmp/mc_tina_ue` project, add the `GroomCppProbe` module
   and enable the `HairStrands` plugin as described in that README.
2. Build the module with the hook/`-Session`/`-UBARootDir`/`-NoUBA` command
   above, capping the log.
3. Run the `GroomCppProbe` commandlet with the three asset paths in the
   validated order and `-Out`, `-GuideBin`, `-FullVertexBin`, `-StrandMetaBin`
   pointing at temp files. See the README for the exact command. The
   full-vertex output is written only when both `-FullVertexBin` and
   `-StrandMetaBin` are non-empty.
4. Run:
   ```sh
   python3 scripts/ue_persona_groom_cpp_probe.py \
     --raw port_mounts/persona-mc-tina-groom-cpp-raw.txt \
     --guides port_mounts/persona-mc-tina-groom-cpp-guides.bin \
     --full-vertices port_mounts/persona-mc-tina-groom-cpp-strand-vertices.bin \
     --strand-meta port_mounts/persona-mc-tina-groom-cpp-strand-meta.bin
   ```
   The script re-parses the TSV, re-checks every count equality, verifies the
   guide binary's bounds/FNV hashes, re-reads the full vertex and strand
   metadata files, rebuilds the guide binary from them, and writes
   `persona-mc-tina-groom-cpp-strand-manifest.json`.

The C++ probe uses only read APIs (`LoadObject`, `LoadHairDescription`,
`GetHairDescriptionGroups`, `GetHairGroupsPlatformData` and attribute refs).
It did not save or modify the source assets.
