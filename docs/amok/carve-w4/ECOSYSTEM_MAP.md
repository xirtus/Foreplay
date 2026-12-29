# `#1053` `carve_live` — Ecosystem Integration Map

Every visual and physical primitive in `carve_live` reuses an authoritative crate or module across the `fp-engine` workspace rather than inventing throwaway local math.

---

## 1. Wired Authority Matrix

| Crate / Module | Exact Symbols / Constants | Key Measured / Spec Values | Role in `carve_live` |
|---|---|---|---|
| `foreplay-flora` | `grow::grow(&species::SPRUCE, 31)`<br>`grow::grow(&species::FIR, 32)`<br>`splat::{oct_decode_cpu, ImpostorOutlineLutTreeExt}` | `SPRUCE`: `35,174` bark tris / `44,350` leaves<br>`FIR`: `30,200` bark tris / `39,556` leaves<br>`1,013` trees placed via `beside(&slope)` | Grows exact `ski_stills.rs` conifer archetypes and bakes 16-azimuth impostor atlas rows (`2048×256` albedo + normal + snow mask) |
| `foreplay-core::omm_impostor` | `ImpostorOutlineLut`<br>`ImpostorOutlineLut::bake_from_tree_model` | `73,728 B` combined (`36,864 B` per species)<br>Silhouette fill: **`73.2%`** (`SPRUCE`) / **`71.5%`** (`FIR`) | Tightens quad width to eliminate empty-sky padding in W3; feeds W4 Bet `#9` 8-strip triangle ribbon trimming |
| `matsynth::snow::SNOW_WGSL` | `SNOW_WGSL`, `snow_glint`, `SWALLOWS`, `ICE`, `look(&At::groomed())` | `rho = 560 kg/m³`, `grain = 0.0002 m`<br>`512²` periodic snow tile × 7 mip levels | Exact Warren–Brandt snow optics for `64×64` Delta-Eddington SSS LUT and exact WGSL crystal glint matching `common/photo.rs:984` |
| `foreplay-powder` | `slope::Slope::groomed(20.0)` | `20.0°` groomed pitch, `depth = 0.6 m`, `rho = 560 kg/m³` | Single source of truth for slope geometry, corduroy pitch, and deterministic `beside(&slope)` forest grounding |
| `foreplay-render::rays_house::denoiser` | `PixSomaV2SurfaceCompact`<br>`SURFACE_FLAG_SSS_SNOW` | `16 B/px` compact surface struct<br>`SURFACE_FLAG_SSS_SNOW = 512` (`1 << 9`) | Linear `Rgba16Float` HDR + `PixSoma-Cine v2` surface contract linking `#1053` directly to `#1054` |
| `foreplay-showcase` (`common/photo.rs`, `ski_stills.rs`) | ACES Filmic curve<br>`LIGHT = 0.42` default exposure | `common/photo.rs:1253` (current shifted line `:1430`)<br>`ski_stills.rs:2439` (current shifted line `:3168`) | Ensures tonemap curve and exposure match the CPU path-traced `ski_stills.rs` oracle |

---

## 2. Dataflow Across Passes (Wave 3 Architecture)

```text
Startup Bakes (CPU, once)
  foreplay-powder::Slope::groomed(20.0) ──► deterministic 1,013-tree beside(&slope) buffer
  foreplay-flora (SPRUCE 31, FIR 32)    ──► 2048×256 albedo/normal atlas + ImpostorOutlineLut (73,728 B)
  matsynth::snow::{SWALLOWS, ICE}       ──► 64×64 Delta-Eddington SSS LUT + 512² periodic tile (7 mips)

Per-Frame GPU Pipeline (3 passes, 24 moving frames @ 1920×1080)
  Pass 1 [shadow]  1024² Depth32Float alpha-tested conifer shadow map (sun ortho)
  Pass 2 [scene]   Linear Rgba16Float HDR: analytic corduroy + 512² mip + matsynth::snow_glint
                   + 4-tap rotated PCF shadow + instanced SPRUCE/FIR impostors
                   (+ W4 #5: live Rgba32Uint PixSomaV2SurfaceCompact MRT, SURFACE_FLAG_SSS_SNOW=512)
  Pass 3 [tonemap] Hardware Rgba8UnormSrgb ACES Filmic blit (EXPOSURE = 0.42, zero SW pow(1/2.2))
```

---

## 3. Shared Reuse Opportunities Flagged for Follow-Up

- **Consolidate Impostor Baking:** `carve_live.rs` still bakes a 2D CPU impostor row from `TreeModel`; promoting `bake_tree_impostor_row` into `foreplay-flora::render` unifies `carve_live` and Fernbank on the existing `8.9 ms` GPU hemi-octahedral baker.
- **Unify `PixSoma-Cine v2` Live Denoising:** Passing Pass 2's `Rgba16Float` HDR target and `16 B/px` `PixSomaV2SurfaceCompact` buffer directly into `PixSomaV2GpuRunner` (`var<workgroup> C_hid=16`) closes the `#1053 × #1054` loop without copies.
- **Standalone Harness Extraction:** Pulling `carve_live` out of 60-dep `foreplay-showcase` into a minimal `foreplay-snow + foreplay-flora + foreplay-powder + matsynth` binary target cuts cold edit→render iteration from ~61 min to seconds.
