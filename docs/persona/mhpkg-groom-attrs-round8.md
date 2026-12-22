# MC Tina `.mhpkg` Round 8: hair widths/colors/root directions, binding seat data, built texture formats

> **Round 9 retraction (2026-12-20).** The root→target distance result below is
> valid only inside the binding's own `SKM_MH_Groom_Head` triangle space. The
> raw target triangles are NOT in the decoded MC Tina DNA head frame: their
> top is Y=1.8668 m vs decoded head top 1.7284 m. The Round‑8 "no shift"
> conclusion applied that binding-internal result to the wrong head and made
> the all-followers diagnostic float. The authoritative comparison is the
> pinned authored Wardrobe Fit Study (`Character.glb` + `.pgbind` + `.pgdraw`);
> its roots use actual head triangles + sub-mm rest offsets. For unbound clay
> diagnostics only, the measured MessyWavy seat is `MESSY_WAVY_SEAT_M =
> (-0.0175,-0.1416,+0.0031) m`, applied after the guide mapping (Updo/High need
> zero). See [the Round‑9 seat report](tina-hair-round9.md) for raw target
> triangle comparison and new captures.

**Status: succeeded on all targeted probes.** A single C++ commandlet extension
(`GroomCppProbe`, UE `5.9.0-61469031+++UE5+Release-5.9`) read the source
`FHairDescription` width/color attributes and checked the binding's root
attachment. It also read built `UTexture2D` platform data under the real
macOS **Metal SM6** editor RHI (no `-nullrhi`).

- Structured result:
  [persona-mc-tina-groom-attrs.json](../../port_mounts/persona-mc-tina-groom-attrs.json)
- Raw TSV, all three grooms + texture probe:
  [persona-mc-tina-groom-attrs-raw.txt](../../port_mounts/persona-mc-tina-groom-attrs-raw.txt)
- Corrected root-shuffle raw TSV (MessyWavy):
  [persona-mc-tina-groom-attrs-binding-raw.txt](../../port_mounts/persona-mc-tina-groom-attrs-binding-raw.txt)
- Run logs:
  [base run gz](../../port_mounts/persona-mc-tina-groom-attrs-run.txt.gz),
  [binding run gz](../../port_mounts/persona-mc-tina-groom-attrs-binding-run.txt.gz);
  [UBT log](../../port_mounts/persona-mc-tina-groom-attrs-build.txt)
- Extended C++ source:
  [GroomCppProbe.cpp](../../scripts/ue_persona_groom_cpp_probe_src/GroomCppProbe.cpp)
  and [Build.cs](../../scripts/ue_persona_groom_cpp_probe_src/GroomCppProbe.Build.cs)
- Raw-TSV normalizer / verifier:
  [scripts/ue_persona_groom_attr_probe.py](../../scripts/ue_persona_groom_attr_probe.py)
- **Renderer follow-up (all-groom arrays):**
  [persona-mc-tina-groom-attrs-all-grooms.json](../../port_mounts/persona-mc-tina-groom-attrs-all-grooms.json),
  [all-groom raw TSV](../../port_mounts/persona-mc-tina-groom-attrs-all-raw.txt),
  [all-groom run log](../../port_mounts/persona-mc-tina-groom-attrs-all-run.txt.gz),
  and the [corrected visual board section](mhpkg-visual-board.md#round-8-corrected-hair-source-attributes-replace-all-earlier-hair-heuristics).

The new source is a strict extension of the Round 5–7 probe; the initial probe
did not modify other source/rendered artifacts. The same-day renderer follow-up
did edit `crates/foreplay-render/examples/persona_mc_tina_clay.rs` (not Cargo),
decompressed the attribute arrays to `port_mounts/...-f32.bin`, and re-rendered
the corrected hair boards.

## 1. Source `FHairDescription` attributes

`FHairDescription::VertexAttributes()`, `StrandAttributes()` and
`GroomAttributes()` were enumerated with `GetAttributeNames()`, then read with
the typed `GetAttributesRef<T>` accessors. Every `GetNumElements()` matched the
description (`vertices` for vertex attributes, `strands` for strand attributes;
all listed hashes are FNV-1a 64 over the raw little-endian float arrays in
`FVertexID`/`FStrandID` order).

| Groom | source vertices | source strands | vertex `Width` valid | `Strand::Width` valid | vertex `Color` valid |
| --- | ---: | ---: | --- | --- | --- |
| `Hair_M_UpdoDutchBraid` | 5,702,644 | 112,791 | yes | no | yes |
| `Hair_L_HighPonytail` | 2,657,543 | 101,071 | yes | no | yes |
| `G_Hair_F_Ponytail_MessyWavy_01` | 3,115,191 | 68,005 | yes | yes (68,005) | yes |

`Groom::Width` is **not present** on any of the three. `Roughness`, `AO`,
`ClumpID` and precomputed-guide weights are not present. `RootUV` is present on
all three. `StrandID` is present only on Updo. Actual attribute names:

- Vertex, all three: `groom_color`, `groom_width`, `position`.
- Updo strand: `groom_basis_type`, `groom_curve_type`, `groom_group_id`,
  `groom_group_name`, `groom_guide`, `groom_id`, `groom_root_uv`,
  `vertexcount`.
- High strand: `groom_group_id`, `groom_group_name`, `groom_guide`,
  `groom_root_uv`, `vertexcount`.
- MessyWavy strand: `groom_basis_type`, `groom_curve_type`, `groom_group_id`,
  `groom_guide`, `groom_knots`, `groom_root_uv`, `groom_width`, `vertexcount`.
- Groom-level set: empty for all three.

`HasAttribute(EHairAttribute::Width)` returns true if **any** of Vertex/Strand/
Groom Width exists (`HairDescription.cpp:87`), so it is not evidence of a
groom-level width. The accessor results above are the authoritative detail.

### 1.1 Actual per-vertex width (diameter)

These are source `float` values in **UE cm**. `GroomBuilder.cpp:2379-2395`
reads `Vertex::Width`, uses it before any strand fallback, and stores
`PointsRadius = VertexWidth * 0.5` — so the attribute is a **diameter**, not a
radius. Values below are untouched source data; no `HairWidth` material
override is applied here.

| Groom | count | min (cm) | max (cm) | mean (cm) | zero | non-finite | FNV-1a64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Updo | 5,702,644 | 0.000125021499 | 0.0100008063 | 0.00681587865 | 0 | 0 | `ab3dbc78eb35d9bf` |
| HighPonytail | 2,657,543 | 0 | 0.0438237749 | 0.0202468623 | 34,991 | 0 | `369dbece261998e9` |
| MessyWavy | 3,115,191 | 0 | 0.0109999999 | 0.00653512914 | 9,279 | 0 | `96e238a1f15f0898` |

- Updo minimum/maximum = **0.001250 / 0.100008 mm diameter**; mean 0.068159 mm.
- HighPonytail mean = 0.202469 mm; max = 0.438238 mm. Its 34,991 zero-width
  vertices **equal the guide-vertex count** (34,991), so the zero-width rows
  are the guide set. Excluding zeros gives mean 0.0205170 cm.
- MessyWavy mean = 0.065351 mm; max = 0.110000 mm. Its 9,279 zero-width
  vertices are exactly the 9,279 guide vertices (verified against the Round 6
  per-strand guide metadata). Excluding zeros gives mean 0.006554653 cm.
- Applying the `GroomBuilder.cpp:2390` rule for a zero-width guide
  (`if (bIsGuide && VertexWidth == 0) VertexWidth = 0.01`) gives effective
  all-vertex means of 0.00681588 cm (Updo, no zeros), 0.0203785 cm (High),
  0.00656492 cm (Messy). Those are derived from source logic, not a second
  attribute read.

MessyWavy is the only groom with a strand-level `Strand::Width`:
**68,005 values, min 0, max 0.1 cm, mean 0.0010513933 cm, 67,290 zeros**,
FNV `b871c4105f02badb`. Its 715 guides are all exactly **0.1 cm**; all 67,290
render strands are zero. This strand width does **not** become the rendered
guide width because `VertexWidths` is valid for the whole group, so the
per-vertex branch runs and the zero guide width is forced to 0.01 by the code
above. Per-vertex width is therefore the primary source width on all three
assets. (The material's `HairWidth` setting can still affect shading in other
stages and is outside this probe.)

### 1.2 Actual per-vertex color (`FVector3f`)

| Groom | count | min RGB | max RGB | mean RGB | FNV-1a64 |
| --- | ---: | --- | --- | --- | --- |
| Updo | 5,702,644 | (0, 0, 0) | (1, 1, 0) | (0.757735874, 0.250024351, 0) | `62281d312b1bc9e7` |
| HighPonytail | 2,657,543 | (0, 0, 0) | (1, 1, 0) | (0.226947847, 0.187706466, 0) | `bbb255a3d899a84b` |
| MessyWavy | 3,115,191 | (0, 0, 0) | (1, 1, 1) | (0.481617341, 0.481617341, 0.481617341) | `7dd1aa75e99586c0` |

MessyWavy's entire 3,115,191-vertex color array is grayscale on all three
channels, with 192 distinct channel values (full raw array checked). Updo and
High have different R/G means, so they are not the same grayscale ramp. No
alpha channel is stored (`FVector3f`). No non-finite values.

### 1.3 Root direction: no stored "root normal" attribute

Neither the observed attribute-name lists nor `EHairAttribute` contain a
Normal/RootNormal entry; there is no stored per-root normal in
`FHairDescription`. The engine's `HairInterpolationBuilder::ExtractRoots`
(`GroomBuilder.cpp:1457-1470`) derives a struct field called `Normal` as
`normalize(P1 - P0)` (fallback `(0,0,1)` on a zero first segment). That is a
**root tangent**, not a radial-from-head-centre normal.

Using exactly that formula on the source positions for every strand:

| Groom | count | mean direction (x,y,z) | min N.z | max N.z | degenerate | FNV-1a64 |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| Updo | 112,791 | (-0.0144903, -0.670805, -0.0289743) | -0.999606 | 0.999957 | 0 | `0d2acb7517a1c502` |
| HighPonytail | 101,071 | (0.0252025, -0.739070, 0.231557) | -0.999894 | 0.999884 | 0 | `aee2dac22fe98022` |
| MessyWavy | 68,005 | (-0.00260082, -0.705779, 0.233261) | -0.999967 | 0.999386 | 0 | `4f84c2671747ee58` |

All vertices are covered (`sum(vertex_count) == NumVertices`); no invalid
vertex count. These are derived directions, explicitly not a measured
exported normal. A renderer that needs a radial/frame normal must decide that
separately.

## 2. `UGroomBindingAsset` and the −0.1382 m "seat shift"

### 2.1 Wait for the async binding build first

Immediately after `LoadObject<UGroomBindingAsset>`, `GetHairGroupsPlatformData()`
was **empty** (`platformGroups=0`, `isValid=0`) while `PostLoad` had started
`BeginCacheDerivedDatas()` asynchronously. After calling
`FGroomBindingCompilingManager::Get().FinishCompilation({Binding})`, all three
were valid and returned platform groups: Updo 2, High 2, Messy 1. Reading the
platform arrays before that would falsely make it look like there was no binding
data. (The probe also calls `StreamInForCPUAccess(true)` after the compile.)

The binding metadata is `groom_binding_type=SkeletalMesh` (enum 0),
`numberOfInterpolationPoints=100`, `matchingSection=0`,
`targetBindingAttribute=None`, and source = target = that style's
`GroomMesh/SKM_MH_Groom_Head`. The binding source/target is the actual groom
head mesh, not the separate FaceMesh overlay.

### 2.2 What the binding stores and how it attaches roots

The inspected `UGroomBindingAsset` has no global bind matrix. Its per-root
platform data is:

- `RootToUniqueTriangleIndexBuffer` (one `uint32` unique-triangle index per root),
- `RootBarycentricBuffer` (one packed `uint32`, two `FFloat16` values; b2 = 1−b0−b1),
- `RestUniqueTrianglePositionBuffer` (3 `FVector4f` positions per unique triangle; xyz used here),
- `UniqueTriangleIndexBuffer` and interpolation weights/samples.

For MessyWavy group 0 the fixed-up platform data has `RootCount=67290` render
roots and `715` sim/guide roots. Render LOD0: pointCount 3,173,202, sampleCount
0, uniqueTriangles 3,927, flags 384 (0x180 = shuffled curves + extra ending
points). Sim LOD0: pointCount 9,279, sampleCount 100, uniqueTriangles 599,
flags 0.

The source has no root-to-surface snap: `GroomRBFDeformer.cpp:186-187` computes
`RestOffset = Rest_Position − Rest_RootPosition` and adds it to the deformed
bound root. Therefore the binding preserves the authored root offset; a large
rest distance would remain a real authored offset, not something the binding
quietly corrects.

### 2.3 The critical order detail — render roots are shuffled

`GroomAsset.cpp:631` calls `FGroomBuilder::BuildData(...,
bAllowCurveReordering=true, ...)`. That shuffles the **render** strand data with
`GetCurveShuffleIndices` (`GroomBuilder.cpp:2825-2845`), seeded
`0xdeedbeed`; `i` in binding order corresponds to original render-strand
`CurveRandomizedIndex[i]` (`GroomBuilder.cpp:2890-2945`). Guide/sim data is
unshuffled (Flags=0).

A naïve one-to-one pairing of `RenRootBulkDatas[0]` with the source render roots
produced mean 10.737 cm, min 0.059 cm, max 20.508 cm over 67,290 roots. **That
number is an ordering artifact and must not be used as a seat offset.** After
reproducing the exact shuffle (`CurveRandomizedIndex` first entries:
8466, 65715, 35287, 9425, 37820, 30729, 7063, 61809), the same 67,290
source-root-to-bound-root distances are:

| Root set | n | min (cm) | mean (cm) | p50 (cm) | p95 (cm) | p99 (cm) | max (cm) | >10 cm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MessyWavy render, shuffled order | 67,290 | 0.000005437 | 0.0066518 | 0.0053214 | 0.0169449 | 0.0226875 | 0.0362233 | 0 |
| MessyWavy guides (unshuffled) | 715 | 0.000009925 | 0.0052423 | 0.0038908 | 0.0147725 | 0.0201936 | 0.0304370 | 0 |

(The distance is from the source root to the barycentric point on the root's
closest triangle from the binding asset. Units are centimetres; multiply by 10
for mm. The fitted barycentric positions hash to FNV `0944888d2777be97` for
render and `2eff1de2dcc33d9e` for guides.)

> **ROUND 9 RETRACTION:** The following paragraph is a statement about the
> target groom-head mesh only. It is not a statement that the unbound source
> roots are already in the decoded MC Tina DNA head frame. The raw target
> triangles were later compared with the decoded head and required a fitted
> seat translation. See [Round 9](tina-hair-round9.md). For comparisons use the
> pinned authored Wardrobe Fit Study; for the unbound diagnostic use
> `MESSY_WAVY_SEAT_M = (-0.0175,-0.1416,+0.0031) m`.

**Conclusion:** the `GroomBindingAsset` data says the MessyWavy roots are
already on (within **0.0665 mm mean, 0.362 mm max** for render roots, and
0.0524 mm mean / 0.304 mm max for guides) the target head mesh. The source root
max Z 173.56749 cm and bound root max Z 173.57962 cm agree to 0.0121 cm. There
is no 13.82 cm rest-seat discrepancy in this binding. The prior −0.1382 m shift
was derived from comparing guide root max to a legacy decoded "head top"
(1.7284 m), not from the actual groom target mesh's closest-triangle data. Do
**not** apply that shift to UE-facing source data or to a binding-authored
groom; doing so would move the roots 13.82 cm off the surface the binding
attaches them to. This is a root-attachment (closest-surface) statement, not a
claim that all hair-to-head collisions, card UVs, or style fit are resolved.

## 3. Built `UTexture2D` platform data (GPU format gap closed for these three)

Probe path: `LoadObject<UTexture2D>` → `UpdateResourceWithParams(Synchronous)`
→ `BlockOnAnyAsyncBuild` → `FTextureCompilingManager::FinishCompilation` →
`WaitForPendingInitOrStreaming` → `GetPlatformData()`. The commandlet ran
without `-nullrhi` on the Apple M5 Metal SM6 editor RHI (logged
`shaderplatform="METAL_SM6"`). The UE 5.9 API has no `TryGetPlatformData`
symbol in `Engine/Source` and no `GetCachedCPUCopy`; the available calls are
`GetPlatformData()` and `GetCPUCopy()`, both attempted.

| Texture | purpose | SRGB | CompressionSettings | built PixelFormat | built Size | API num mips / Mips.Num | GetCPUCopy |
| --- | --- | ---: | --- | --- | --- | --- | --- |
| `/Game/Fab/MetaHuman_Casual_Shorts_01/OA_ARCJ_SHORTS/MetaHumans/Alina/Body/Baked/T_Body_SRMF` | body SRMF mask | 0 | TC_MASKS (2) | **PF_DXT5** (7) | 4096×4096 | 13 / 13 | invalid |
| `/Game/Tina/Tex/head/Head` | face-overlay albedo | 1 | TC_DEFAULT (0) | **PF_DXT1** (5) | 4096×4096 | 13 / 13 | invalid |
| `/Game/Tina/Tex/head/2` | face-overlay normal | 0 | TC_NORMALMAP (1) | **PF_BC5** (23) | 4096×4096 | 13 / 13 | invalid |

All three had `platformData=1`, `asyncComplete=0` before the synchronous wait and
`asyncComplete=1` after it; the PixelFormat was already the same in the
pre-wait platform data (PixelFormat 7/5/23) but the completion state was not.
Availability reads as 0 = `ETextureAvailability::GPU`; NeverStream=false,
VirtualTextureStreaming=false for all three. Every built mip array is the full
13-entry chain 4096→2048→…→1 with SizeZ 1 (4096,2048,1024,512,256,128,64,32,16,8,4,2,1). For
each texture, the first six mip entries (4096…128) have `BulkData` byte size 0
and loaded=0, while mip 6 onward (64…1) are loaded; that is a CPU-bulk-data
observation only and not evidence of missing GPU mips. `UTexture2D::GetCPUCopy()`
returned invalid for all three, and `FTexturePlatformData::CPUCopy` was also null.

This verifies the previously open built GPU format/mip question for these
representative assets on the Metal SM6 editor target. It is not a cooked
Windows/D3D or game-platform claim.

## 4. Compact binaries and independent verification

The initial probe emitted only the selected MessyWavy arrays; all four are
compressed raw little-endian float32 binaries (no header), less than 1 MB
compressed. **The renderer follow-up then re-ran the attribute probe for all
three grooms** (asset-only, no binding/texture wait) and added canonical
vertex-width, vertex-color and derived root-direction arrays for Updo and
HighPonytail too; all 10 canonical arrays (with gzip siblings) are checked in
[persona-mc-tina-groom-attrs-all-grooms.json](../../port_mounts/persona-mc-tina-groom-attrs-all-grooms.json).
Its `records[]` has element count, byte size, uncompressed SHA-256, FNV-1a64,
gzip size/hash and gzip round-trip. The JSON here records uncompressed SHA-256
and FNV-1a64 for the initial four; the Python normalizer re-reads the
uncompressed arrays, recomputes both, verifies byte counts and gzip round-trip,
and matches the C++ FNV values.

| Array | record layout | count | raw bytes | gzip bytes | SHA-256 (uncompressed) |
| --- | --- | ---: | ---: | ---: | --- |
| [vertex width](../../port_mounts/persona-mc-tina-groom-attrs-messy-vertex-width-f32.bin.gz) | float32, one per vertex | 3,115,191 | 12,460,764 | 50,353 | `95607a6a7ee98ba5d1c4622f94412656ecbff33359d66474460baddd7e642434` |
| [strand width](../../port_mounts/persona-mc-tina-groom-attrs-messy-strand-width-f32.bin.gz) | float32, one per strand | 68,005 | 272,020 | 318 | `7afdb5b907d95f519b5c2016adc1d60ba6746f9ca39ddcb96d789cd03ea8613d` |
| [vertex color](../../port_mounts/persona-mc-tina-groom-attrs-messy-vertex-color-f32.bin.gz) | float32×3 RGB, vertex order | 3,115,191 | 37,382,292 | 176,928 | `36918e4046ecf7c90a9f762c4e1393ef58c5d93e82445aba9f444ae0a83a13d8` |
| [root direction](../../port_mounts/persona-mc-tina-groom-attrs-messy-strand-root-direction-f32.bin.gz) | float32×3 normalized direction, strand order | 68,005 | 816,060 | 748,058 | `60a06278e14e17d5433f66d24898d982609c177403a126d879e3e3b84f03a86a` |

FNV-1a64: width `96e238a1f15f0898`, strand width `b871c4105f02badb`, color
`7dd1aa75e99586c0`, root direction `4f84c2671747ee58`. The gzip filenames are
the four prefixed deliverables in `port_mounts/`; all names/sizes/hashes are
in the JSON `binary_validation` block. Note the raw TSV lines include temporary
`/tmp/mhpkg_groom_attrs_out*/...` paths; the JSON's `gzip_path` is canonical.

## 5. Limitations / not claimed

- Root distance for detailed shuffle verification was computed only for the
  selected MessyWavy; Updo and HighPonytail received the same width/color/root
  direction attribute census and binding group/header readback but no root
  distance statistic. They were not shifted previously.
- Root distance is against the binding's closest head triangle, not a general
  collision/penetration or styling-quality metric.
- The texture result is for the host editor's macOS Metal SM6 target;
  other cook/platform pixel formats are not inferred.
- The probe round itself changed no Rust/Cargo source or prior recorded
  artifact. The follow-up renderer application edited only
  `crates/foreplay-render/examples/persona_mc_tina_clay.rs` (not Cargo) and
  added corrected-page files. See the visual-board doc for the source-driven
  width/tint/root-normal mapping, old-vs-new metrics, and the explicit
  retractions of the earlier hair heuristics.
- Both reader bugs were handled in the probe output, not hidden: the binding
  must be compiled before reading platform groups, and the render strand array
  is shuffled relative to `FHairDescription` strand order. The raw all-asset TSV
  deliberately retains the pre-shuffle `ren` line as an audit trail; the JSON
  uses the corrected `ren_shuffled` result from the separate binding raw TSV.
