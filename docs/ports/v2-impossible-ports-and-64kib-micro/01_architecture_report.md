# V2 Moonshot Architecture Report: `.fpck-v2` Zero-Parse Cartridge, `64 KiB` Micro-Build & "Impossible Ports" `200 GB -> 2 GB` Transcoder

> **Track:** 24A — Waves 21 & 24 (`#184`, `#193–#213`, `#241–#252`, `#314`)  
> **Runtime Crate (`MPL-2.0`):** [`crates/foreplay-player/src/fpck_v2_micro.rs`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-player/src/fpck_v2_micro.rs)  
> **Exporter Crate (`GPL-3.0-only`):** [`crates/foreplay-export/src/impossible_port_transcoder.rs`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-export/src/impossible_port_transcoder.rs)  
> **Zero `unsafe` code** across both modules; strict `MPL-2.0` vs. `GPL-3.0-only` dependency separation preserved.

---

## 1. Executive Summary & Dual-Scale Architecture

Traditional game engines force developers into a single binary distribution compromise: either ship `100–250 GB` of uncompressed/lightly-compressed media blobs locked to high-end desktop GPUs, or manually strip a game to a toy prototype for browser/handheld targets.

Foreplay's **V2 Dual-Scale Architecture** unifies both ends of the hardware spectrum around **one 64-byte-aligned binary format (`.fpck-v2`)** and **one semantic transcoder (`ImpossiblePortTranscoder`)**:

1. **Bottom-End Moonshot (`<= 64 KiB` Procedural WebGPU/Native Cartridge):** Packs an entire playable scene hierarchy, procedural SDF/extruded geometry recipes, `Substrate`-compatible analytic PBR palettes (`0` texture bytes), zero-sample [`ModalResonatorBank`] / [`WaveguideStringVoice`] physical-modeling audio patches (`0` `.wav` bytes), and `FeelSpec` overrides into **`< 4–16 KiB`** (`<= 65,536` bytes total `.fpck-v2` container) and hydrates cleanly to [`IrScene`].
2. **Top-End Moonshot (`200 GB+` Out-of-Core Streaming & `200 GB -> 2 GB` Transcoding):** Addresses `200 GB+` (`>= 214,748,364,800` bytes) virtual archives using full 64-bit offsets (`u64`) without 32-bit overflow, streams `64 KiB` / `256 KiB` pages under strict physical RAM/VRAM caps via camera-velocity & FOV cone prediction, and transcodes `204 GiB` / `24 GiB`-VRAM AAA manifests down to `<= 2 GiB` (`SteamDeck_2GB`), `<= 128 MiB` (`BrowserWebGpu_128MB`), or `<= 64 KiB` (`MicroDemo_64KiB`) at **`>= 120 FPS` (`<= 8.33 ms/frame`)**.

```
                   ┌──────────────────────────────────────────┐
                   │   Source AAA Manifest (200 GB+ / 24 GB)   │
                   │  4K/8K PBR · 2M-Tri · WAV · VDB · Crowds  │
                   └────────────────────┬─────────────────────┘
                                        │
                    ImpossiblePortTranscoder::transcode_manifest
                    (5 Coordinated Transforms + Iterative Step-Down)
          ┌─────────────────────────────┼─────────────────────────────┐
          ▼                             ▼                             ▼
  SteamDeck_2GB                BrowserWebGpu_128MB            MicroDemo_64KiB
  <= 2 GiB Disk / 1.5 GiB VRAM <= 128 MiB Stream / VRAM       <= 65,536 B (.fpck-v2)
  .fntc + QEM 12B + Impostors  Hero .fntc + Analytic Math     0 Tex B / 0 WAV B
  VisBuffer + VRS + SR 67%     VisBuffer + VRS + SR 58%       SDF + Modal/Waveguide
          │                             │                             │
          └─────────────────────────────┼─────────────────────────────┘
                                        ▼
                       FpckV2ZeroCopyView::mount_borrowed
                 (64B Cache-Line Aligned · FNV-1a + CRC64 · u64)
                                        │
                        OutOfCore200GbDirector (64KiB/256KiB)
                    Pinned BootCritical/Horizon + Velocity Prefetch
```

---

## 2. `.fpck-v2` 64-Byte Cache-Line Aligned Zero-Parse Container (`MPL-2.0`)

Implemented in [`crates/foreplay-player/src/fpck_v2_micro.rs`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-player/src/fpck_v2_micro.rs), `.fpck-v2` complements [`zero_parse_pack.rs`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-player/src/zero_parse_pack.rs) and [`zero_parse_boot.rs`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-player/src/zero_parse_boot.rs) with a unified 64-byte-aligned container scaling from `<= 64 KiB` to `200 GB+`.

### 2.1 Binary Layout & Alignment Invariants

- **Fixed 64-Byte Header (`FPCK_V2_HEADER_BYTES = 64`):**
  - `[0..8]`: `FPCK_V2_MAGIC` (`b"FPCKV2\0\0"`)
  - `[8..12]`: `FPCK_V2_VERSION` (`2u32`)
  - `[12..16]`: `flags` (`FPCK_V2_FLAG_MICRO_64KIB`, `FPCK_V2_FLAG_VIRTUAL_200GB_TOC`)
  - `[16..20]`: `toc_entry_count: u32`
  - `[20..24]`: `alignment_bytes: u32` (`>= 64`, power of two, multiple of `64`)
  - `[24..32]`: `toc_offset: u64` (64-byte aligned)
  - `[32..40]`: `total_archive_bytes: u64` (full 64-bit byte span for `200 GB+` images)
  - `[40..48]`: `virtual_address_space_bytes: u64`
  - `[48..56]`: `header_crc64: u64` (`crc64_ecma` over header with `[48..56]` zeroed)
  - `[56..64]`: `toc_fnv1a_64: u64` (`fnv1a_64` over the entire TOC byte slice)
- **Fixed 64-Byte TOC Directory Entries (`FpckV2TocEntry`, `FPCK_V2_TOC_ENTRY_BYTES = 64`):**
  - `kind: FpckV2SlabKind` (`SceneSoaColumn`, `MeshletPage`, `Cwbvh8Blas`, `FntcMaterialWeights`, `WgslShaderMicro`, `BobbinSm86Kernel`, `MicroCartridgeScene`, `ModalAudioPatchBank`, `AnalyticPbrPalette`, `OctahedralImpostorAtlas`, `AclAnimationBank`, `VatCrowdAtlas`, `FeelSpecTable`, `Custom`)
  - `offset: u64`, `length: u64`, `uncompressed_length: u64`, `virtual_offset: u64`
  - Dual integrity digests per slab: `fnv1a_64: u64` + `crc64: u64`
  - Strictly enforces `offset % 64 == 0` (`FPCK_V2_ALIGNMENT = 64`) and higher power-of-two alignments (e.g. `4 KiB` / `64 KiB` BAR1 DMA pages) on encode and mount.

### 2.2 Zero-Copy Mount & Integrity Verification

- `FpckV2ZeroCopyView::mount_borrowed(bytes: &[u8])`:
  - Performs **zero heap allocations** and **zero slab payload copies**.
  - Validates magic, version, header alignment, `header_crc64`, `toc_fnv1a_64`, every entry's `offset % 64 == 0`, and checked 64-bit `offset + length` bounds.
  - `slab_bytes_by_index` / `slab_bytes_verified` return direct `&'a [u8]` pointers into the borrowed backing slice (verified by pointer offset identity in unit tests).
- `encode_fpck_v2_virtual_toc` & `FpckV2ZeroCopyView::mount_virtual_toc`:
  - Encodes and mounts virtual `.fpck-v2` directory manifests whose `u64` offsets exceed `250 GiB` (`250 * 1024^3` bytes) without allocating 250 GiB of RAM or overflowing 32-bit counters.

---

## 3. `64 KiB` Micro-Cartridge Procedural Scene Expander (`Micro64KiBCartridge`)

`Micro64KiBCartridge` (`MICRO_64KIB_MAX_BYTES = 65_536`) collapses all asset domains into compact binary slabs inside `.fpck-v2`:

| Slab Kind | Payload Contents | Sample Playable Cartridge Footprint |
| :--- | :--- | :--- |
| `MicroCartridgeScene` | Node hierarchy (`MicroSceneNode` with parent indices, TRS, class tag, short UTF-8 names) | ~500 B (7 nodes) |
| `MeshletPage` | Procedural SDF / extrusion recipes (`MicroGeometryRecipe`: `SdfSphere`, `SdfRoundedBox`, `SdfCapsule`, `SdfTorus`, `ExtrudedRailSpline`, `AnalyticTerrainGrid`) | ~100 B (4 recipes) |
| `AnalyticPbrPalette` | Zero-VRAM `Substrate`-compatible PBR palette (`MicroAnalyticPbrEntry` wrapping `foreplay_render::AnalyticMaterialPreset`) | ~106 B (4 materials) |
| `ModalAudioPatchBank` | Zero-sample physical-modeling audio (`MicroAudioPatch` hydrating `foreplay_audio::ModalResonatorBank` & `WaveguideStringVoice`) | ~62 B (3 patches) |
| `FeelSpecTable` | Compact binary `FeelSpec` overrides (`skate.pop_impulse`, `physics.gravity`, `camera.fov_deg`, `render.vrs_scale`) | ~116 B (4 knobs) |

With the 64-byte `.fpck-v2` header, 5×64-byte TOC entries, and 64-byte inter-slab alignment padding, a complete playable scene (`MicroCyberPlaza`) packs into **`< 2 KiB` (`< 8 KiB` ceiling, `<= 65,536` bytes)**, mounts via `FpckV2ZeroCopyView::mount_borrowed`, instantiates live DSP audio voices with `0` `.wav` bytes, and hydrates directly into a canonical `foreplay_ir::IrScene`.

---

## 4. `200 GB+` Out-of-Core Virtual Page Residency Director (`OutOfCore200GbDirector`)

`OutOfCore200GbDirector` manages `64 KiB` / `256 KiB` virtual pages (`VirtualAssetPageId`, `VirtualPageDescriptor`) across a `200 GiB+` (`DEFAULT_200GB_VIRTUAL_BYTES = 214_748_364_800`) virtual address space within strict physical RAM and VRAM caps (`OutOfCoreResidencyBudget::steam_deck_2gb`, `thin_laptop_4gb`, `webgpu_128mb`):

- **Pinning Immunity (`PageResidencyTier`):** `BootCritical` and `HorizonImpostor` pages are pinned permanently (`pinned = true`) and are never evicted under memory pressure. Oversized pin requests fail cleanly with `FpckV2Error::PinnedBudgetExceeded`.
- **Camera Velocity & FOV Cone Prediction:** `step_camera_streaming` extrapolates `predicted_camera_pos = camera_pos + camera_velocity * lookahead_seconds` (`1.5 s` default on handheld/laptop), boosts pages inside the camera's forward FOV cone and near-field radius, and scores cold rear-hemisphere pages lower.
- **Bounded LRU / Cold Eviction:** Before admitting any newly streamed `NearField` or `MidField` page, `evict_cold_until_fits` evicts the coldest non-pinned resident pages by `(last_used_tick, priority_score)` until both `resident_ram_bytes <= physical_ram_budget_bytes` and `resident_vram_bytes <= physical_vram_budget_bytes` hold.

---

## 5. "Impossible Ports" `200 GB -> 2 GB` Consumer-Hardware Transcoder (`GPL-3.0-only`)

Implemented in [`crates/foreplay-export/src/impossible_port_transcoder.rs`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-export/src/impossible_port_transcoder.rs), `ImpossiblePortTranscoder::transcode_manifest` transforms raw `200 GB+` AAA manifests (`SourceAaaManifest`) across five coordinated subsystems:

1. **Textures (`TextureSet4K_8K`):**
   - `HeroCritical` -> `.fntc` Neural Texture Set (`18x–36x` compression, retaining inline `var<workgroup>` neural material fidelity).
   - `WorldArchitecture` -> hybrid `.fntc` + procedural `AnalyticMathPbrPalette` material deduplication (`60%–85%` substitution).
   - `FoliageProp` & `DistantVista` -> `AnalyticMathPbrPalette` (`0` texture bytes on handheld/web/micro tiers).
2. **Geometry (`HighPolyStaticMesh`, `SkinnedHeroCharacter`):**
   - Near-field & hero characters -> `QemMeshletDag12B` (`12-byte` quantized vertices + QEM cluster simplification).
   - Foliage & distant skylines beyond `cutoff_m` -> `OctahedralImpostor8x8Only` (`50x–500x+` reduction).
3. **Audio (`UncompressedWavFoleyBank`):**
   - Replaced with `ZeroSampleModalWaveguidePatch` referencing `SurfaceMaterialModalPreset` (`TemperedSteel`, `WetConcrete`, `HollowWood`, `ShatteredGlass`, `CeramicTile`, `CarbonFiberBoard`), delivering **`> 1,000x`** compression and **`0` WAV sample bytes**.
4. **Animations & Volumetrics (`CrowdAnimationBank`, `VolumetricVdbCache`):**
   - `AclVariableBitrate` (`10x–14x`) + `64-byte` `VatCrowd` impostors (`64x–200x+`).
   - VDB caches -> quantized sparse froxels or analytical height-fog/billboard recipes.
5. **Render Pipeline Auto-Config (`TranscodedRenderPipelineConfig`):**
   - Always enables `VisBuffer` zero-overdraw, peripheral `VRS` (`VrsTileRate::R2x2` / `R4x4`), `ForeplaySR` (`50%–77%` internal resolution scale, `67%` canonical handheld), and micro-frame extrapolation targeting `<= 8.33 ms` (`>= 120 FPS`).

### 5.1 Iterative Step-Down Convergence & Target Profiles

`ImpossiblePortTranscoder::transcode_manifest` begins at the profile's initial quality tier (`Tier0UltraPort` for desktop/console/handheld) and automatically steps down through `TranscodeQualityTier`s whenever disk, peak VRAM, or `8.33 ms` frame-time budgets are exceeded, recording each evaluated attempt in `step_down_history`:

| Target Profile | Disk Budget | Peak VRAM Budget | Target Cadence | Key Strategy |
| :--- | :--- | :--- | :--- | :--- |
| `Console_8GB` | `<= 8 GiB` | `<= 6 GiB` | `<= 8.33 ms` (`>= 120 FPS`) | `.fntc` (`24x–32x`) + `QemMeshletDag12B` + `OctahedralImpostor8x8` + `ForeplaySR 67%` |
| `ThinLaptop_4GB` | `<= 4 GiB` | `<= 3 GiB` | `<= 8.33 ms` (`>= 120 FPS`) | Hero `.fntc` + hybrid world `AnalyticMathPbrPalette` + `VatCrowd64B` + `VRS 2x2/4x4` |
| `SteamDeck_2GB` | `<= 2 GiB` | `<= 1.5 GiB` | `<= 8.33 ms` (`>= 120 FPS`) | `>= 90x` total compression (`~132x` on `204 GiB` sample), Hero `.fntc` (`36x`) + `QemMeshletDag12B` preserved, `0` WAV sample bytes |
| `BrowserWebGpu_128MB` | `<= 128 MiB` | `<= 128 MiB` | `<= 8.33 ms` (`>= 120 FPS`) | Hero mip-capped `.fntc` + zero-byte world `AnalyticMathPbrPalette` + `OctahedralImpostor8x8` + `ForeplaySR 58%` |
| `MicroDemo_64KiB` | `<= 65,536 B` | `<= 16 MiB` | `<= 8.33 ms` (`>= 120 FPS`) | Compiles manifest directly into verified `.fpck-v2` `Micro64KiBCartridge` (`0` texture bytes, `0` WAV sample bytes) |

---

## 6. Licensing & Verification Boundary

- `foreplay-player` (`MPL-2.0`) has **zero** `GPL-3.0-only` dependencies and cleanly hosts `.fpck-v2`, `Micro64KiBCartridge`, and `OutOfCore200GbDirector`.
- `foreplay-export` (`GPL-3.0-only`) consumes `foreplay-player`'s `MPL-2.0` cartridge primitives without leaking GPL dependencies back into runtime crates.
- **Verified Tests:**
  - `cargo test -p foreplay-player -p foreplay-export`: **104 tests passed, 0 failed** (`53` in `foreplay-export` lib including `11` in `impossible_port_transcoder`; `50` in `foreplay-player` lib including `12` in `fpck_v2_micro` + `1` in `foreplay-player` bin).
  - `cargo clippy --no-deps -p foreplay-player -p foreplay-export --all-targets -- -D warnings`: **passed with 0 warnings** on both `foreplay-player` and `foreplay-export`.
  - Note: Running `cargo clippy -p foreplay-player -p foreplay-export --all-targets -- -D warnings` (without `--no-deps`) additionally checks sibling dependency `foreplay-core`, where `crates/foreplay-core/src/simd_multiverse_cow.rs:618` (`fn plane_pass_4wide`, outside Track 24A file ownership) triggers `clippy::too_many_arguments`.
