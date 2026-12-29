# `#1053` `carve_live` — AMOK Execution State & DAG

**Run Slug:** `carve-w4`  
**Branch Base:** `7a3001dd0` (`#1161`, open, shards 4/5 green; Wave 4 stacked on `#1161`)  
**Target Resolution:** `1920×1080` GPU timestamp benchmark (24 consecutive moving frames; PNG review captures rendered at `1280×720` RGBA8)  
**Headline Progression (Apple M5 Metal):** `24.999 ms` → `8.838 ms` → `4.124 ms` (256² Sharp) → `1.778 ms` (128² Fast) — **`14.0×` peak speedup** (`4.0×`–`9.4×` under 60 fps budget)

---

## 1. Serial Spine & Critical Path

The critical path is gated strictly by shared contracts, Metal build serialization, and visual verification before stacking the next wave:

1. **Contract Freeze (`#1085`):** Establish standalone live `wgpu` parity example `crates/foreplay-showcase/examples/carve_live.rs` with 24-frame moving camera and `TIMESTAMP_QUERY` telemetry.
2. **Physics & Forest Culling Spine (`#1117`):** Bind `matsynth::snow::{SWALLOWS, ICE}` Delta-Eddington SSS LUT, `512²` periodic snow tile, ACES Filmic tonemap, and culled `beside(&slope)` forest placement — cutting GPU time from `24.999 ms` to `8.838 ms` p50 (`9.286 ms` max).
3. **Receipt Honesty Gate (`#1119`):** Parallel sibling fix for `#1080` deriving `mapsynth_rev` from `Cargo.lock` and labeling unisolated timings explicitly.
4. **Hardware Flora + Shadow + `SNOW_WGSL` Rewrite (`#1161`):** Replace brute-force ray-coned zebra proxies with real `foreplay_flora` `SPRUCE`/`FIR` 16-view impostor atlases, `1024²` alpha-tested sun shadow map with 4-tap PCF, closed-form corduroy gradient, linear `Rgba16Float` HDR target, and hardware `Rgba8UnormSrgb` ACES blit — cutting GPU time to `4.124 ms` (256² Sharp) / `1.778 ms` (128² Fast).
5. **Fresh Adversarial Audit & Visual Inspection (`0aee5ff8`):** Audit Wave 3 (`0 P0 / 3 P1 / 6 P2`) and inspect `f0`/`f12` captures directly, folding all fixes into `#1161`.
6. **Wave 4 Stacked 150% Portfolio (stacked on `#1161`):** Execute the 4 selected moonshot bets (`#9` 8-strip `ImpostorOutlineLut` trimming, `#2` texel-snapped sun ortho, `#1` LEADR/LEAN slope-variance roughness, `#5` live `Rgba32Uint` `PixSomaV2SurfaceCompact` MRT attachment) plus this standalone offline review suite.

> **Fleet Contention Note:** On the 16 GiB Mac, cold `--release` `foreplay-showcase` builds serialize behind `/tmp/foreplay_cargo.lock`, making disjoint doc/audit/shader-prep slices critical for keeping wall-clock time low.

---

## 2. Disjoint Wave 0..4 DAG

```text
Wave 0 (Baseline)     Wave 1 (Optics/Cull)    Wave 2 (Audit/Fix)      Wave 3 (Real Flora/PCF)   Wave 4 (Stacked on #1161)
─────────────────     ────────────────────    ──────────────────      ───────────────────────   ─────────────────────────
[#1085 ed18bfc40] ──► [#1117 0a870600e]  ──► [W2 Audit: 12 closed] ──► [#1161 7a3001dd0]     ──► [W4 #9: 8-strip OutlineLut]
  carve_live.rs         matsynth SSS LUT       (folded into #1161/      SPRUCE/FIR 16-view        [W4 #2: texel-snapped sun]
  24.999 ms W2          512² periodic tile      #1117 baseline)         1024² PCF shadow map      [W4 #1: LEADR/LEAN mip var]
  pre-cull              culled beside()                                 SNOW_WGSL + hw sRGB       [W4 #5: Rgba32Uint MRT]
                        8.838 ms p50                                    4.124 ms / 1.778 ms       [docs/amok/carve-w4/*]
                                                                        open · shards 4/5 green
                        [#1119 b668fb668]
                        (merged · #1080 receipt
                         honesty fix, disjoint)
```

---

## 3. PR & Commit Ledger

| Wave | PR / Ref | Commit SHA | Status | Owned Scope | Measured Impact |
|---|---|---|---|---|---|
| W0 / W1 | `#1085` | `ed18bfc40` | Merged | `crates/foreplay-showcase/examples/carve_live.rs` (558 ins) | Live `wgpu` `#1053` parity bench established (`24.999 ms` pre-cull W2 baseline) |
| W2 | `#1117` | `0a870600e` | Merged | `crates/foreplay-showcase/examples/carve_live.rs` (+880 / -277) | `matsynth` optics SSS LUT, `512²` periodic tile, ACES Filmic, culled `beside()` forest; `8.838 ms` p50 / `9.286 ms` max; 12 audit findings closed |
| W2 (Sibling) | `#1119` | `b668fb668` | Merged | `grist_crystal_live.rs`, `docs/design/grist-crystal-live/receipt.json` | Fixes `#1080` receipt: derives `mapsynth_rev` from `Cargo.lock` and labels unisolated timings honestly |
| W3 | `#1161` | `7a3001dd0` | Open (shards 4/5 green) | `carve_live.rs` (+1,361 / -711), `docs/moonshots/carve-w3/*` | Real `SPRUCE`/`FIR` impostors, `1024²` PCF sun shadow, `matsynth::snow::SNOW_WGSL`, hw sRGB; `4.124 ms` (256²) / `1.778 ms` (128²); `0 P0 / 3 P1 / 6 P2` + 3 visual fixes closed |
| W4 | Stacked on `#1161` | — | Review Suite Complete | `docs/amok/carve-w4/*` (docs only in this slice) | W4 bets `#9`, `#2`, `#1`, `#5` scoped & tracked; standalone offline review generated |

---

## 4. Benchmark Progression (`1920×1080`, Apple M5 Metal)

| Stage | GPU Pass (ms) | Speedup vs Pre-cull W2 | Headroom vs 60 fps (`16.67 ms`) | Headroom vs 120 fps (`8.33 ms`) | Notes |
|---|---|---|---|---|---|
| Pre-cull W2 | `24.999` | `1.00×` | `0.67×` (over budget) | `0.33×` (over budget) | Unculled ray-cone forest baseline |
| Culled W2 (`#1117`) | `8.838` | `2.83×` | `1.89×` under budget | `0.94×` (near budget) | p50 (`9.286 ms` max); zebra two-cone proxies |
| W3 `256²` Sharp (`#1161`) | `4.124` | `6.06×` | `4.04×` under budget | `2.02×` under budget | Real `SPRUCE`/`FIR` impostors + PCF shadows + `SNOW_WGSL` |
| W3 `128²` Fast (`#1161`) | `1.778` | `14.06×` | `9.37×` under budget | `4.69×` under budget | Fast impostor atlas tier; `14.0×` headline peak speedup |

*Physics bandwidth floor:* `8.29 MB` RGBA8 output at `120–150 GB/s` Apple M5 memory bandwidth = `0.055–0.069 ms`.
