# Gaps Audit, Kintsugi Receipts & Cynic Verdict — `crowd-1056-r3`

**Branch:** `gemini/crowd-1056-r3-skinned` off `origin/master` @ `a6ccb5423` (Apple M5 Metal, `1280×720`, `--release`, `CARGO_BUILD_JOBS=2`).  
**Scope:** `crates/foreplay-render/src/{crowd_impostor.rs,crowd_renderer.rs}`, `crates/foreplay-render/examples/ten_thousand_people_gate.rs` (`0` `Cargo.toml` edits, `0` `foreplay-motion` / `play/render.rs` edits, `0` `unsafe`, `0` 3D sculpting).  
**Verdict:** **0 open P0 · 0 open P1** on touched scope (`8/8` Metal `crowd_` tests PASS + `ten_thousand_people_gate` PASS).

## 1. Full 3-Round Trajectory (`R1 → R2 (#1113) → R3`)

| Metric (Apple M5 Metal, `1280×720`) | R1 (`29ca769db`) | R2 (`#1113` merged) | **R3 (`M4+M5`)** | Cumulative Gain |
|---|---:|---:|---:|---|
| `[Sweep N=10,000]` Fast GPU | `8.11 ms` | `5.45 ms` | **`4.55 ms`** (`5.13 ms` tot) | **`1.78×` faster (`195.1 FPS`)** |
| `[10k Overview]` (`9,372` impostors) | `8.50 ms` | **`2.46 ms`** | `2.74 ms` (`cull=23 µs`) | **`3.10–3.46×` faster (`365–406 FPS`)** |
| `[10k Street]` (`20/128/316/2298`) | `5.97 ms` | `5.71 ms` | **`4.82 ms`** (`3d: 3.70 ms`) | **`1.24×` faster (`207.5 FPS`)** |
| `[10k Close-Up]` (`25/144/429/1623`) | `6.12 ms` | `6.08 ms` | **`5.08 ms`** (`3d: 3.99 ms`) | **`1.20×` faster (`196.9 FPS`)** |
| `3D Meshes` (unified VBO+IBO, `K=4`) | `30.28 MiB` | `30.28 MiB` | **`18.20 MiB`** | **`-12.08 MiB` (`-39.9%` / `-50%` VBO)** |
| `InstanceBufs` (`80 B → 48 B` `fp16`) | `10.40 MiB` | **`5.95 MiB`** | **`5.95 MiB`** | **`-42.8%` VRAM & BW** |
| `ImpostorAtlas` bake (`K=4`) | `692.6 ms` | **`160.7 ms`** | `181.3 ms` | **`3.82–4.31×` faster** |
| `Fill-vs-Vert tripwire` (`closeup`) | Unmeasured | Unmeasured | **`1280×720=5.08 ms` vs `640×360=4.05 ms` (`1.25×`)** | **PROVES `~73%` vertex/tri-bound!** |
| `[Parity N=64]` | `0.165%`, `SSIM 0.9840` | `0.167%`, `SSIM 0.9840` | `0.174%`, `SSIM 0.9840` | PASS |
| `[Parity N=256]` (`108` impostors) | `0.199%`, `SSIM 0.9768` | `0.199%`, `SSIM 0.9768` | `0.215%`, `SSIM 0.9764` | PASS (`fg_core 3.218%`) |
| `[Walk-In 24]` max adj lum jump | `2.01%` | `2.00%` | **`2.00%`** | PASS |

*(Note: Total persistent VRAM @ 10,000 finished `GENNY` people dropped **`73.3 MiB → 56.8 MiB` (`-22.5%`)** across `R1 → R3`!)*

## 2. Kintsugi Receipts

```text
CRACK: CrowdSkinnedVertexGpu used 64 B/vert (1 vert/cache line, linear RGB f32x3, u16x4 joints, f32x4 weights) -> 30.28 MiB & 2x vertex fetch BW.
INVARIANT: Vertex layout must fit silicon-native formats with zero dark-tone banding and no silent bone-index truncation.
PUTTY_REJECTED: Storing raw linear RGB in Unorm8 (causes dark hair/skin banding) or truncating u16->u8 joints unchecked.
GOLD_SEAM: crowd_renderer.rs:119-195,1128-1158 — 32 B vertex (Float32x3 + Float16x4 + IEC sRGB Unorm8x4 + Uint8x4 + exact-sum-255 Unorm8x4) + Err() if bone_count > 255.
TWINS_CHECKED: Checked CrowdImpostorInstanceGpu & CrowdSkinnedInstanceGpu (already 48 B fp16 in #1113); reused pub(crate) f32_to_f16_bits.
VERIFIER: `cargo test --release -p foreplay-render --lib crowd_` & `ten_thousand_people_gate` -> BEFORE: 30.28 MiB, street 5.71 ms / closeup 6.08 ms | AFTER: 18.20 MiB (-39.9%), street 4.82 ms (-15.6%) / closeup 5.08 ms (-16.4%), 8/8 PASS.
CLASS_PREVENTED: const _: () = assert!(size_of::<CrowdSkinnedVertexGpu>() == 32) + runtime bone_count <= 255 guard.
```

```text
CRACK: vs_skinned_3d ran a 4-iter dynamic loop with j_arr/w_arr arrays and 2 bone matrix reads/weight on rigid 1-bone hair/eyes (~70-80% of HeroLod0 tris) and on far CrowdLod2 (26..52 m).
INVARIANT: Rigid 1-bone vertices and far quantized LOD tiers must not pay dynamic multi-bone + dual-frame matrix fetch costs.
PUTTY_REJECTED: Downgrading hero_max_m < 10 m or lowering HeroLod0 hair quality (violates #1056 close-up rule).
GOLD_SEAM: crowd_renderer.rs:2610-2700 — unrolled w0 >= 0.996 rigid fast path + ft < 0.004 / > 0.996 single-tap + CrowdLod2 (u_bucket.pad0 >= 2u) nearest-frame snap.
TWINS_CHECKED: Checked HeroLod0/NearLod1/CrowdLod2 bucket uniforms (updated both initial and resize/grow paths).
VERIFIER: `ten_thousand_people_gate` -> BEFORE: 3d=4.76 ms (street) / 5.13 ms (closeup) | AFTER: 3d=3.70 ms (-22.3%) / 3.99 ms (-22.2%), N=64 SSIM=0.9840.
CLASS_PREVENTED: Parity gate asserts < 1.0% lum delta & SSIM > 0.90 across N=64/256; all 4 azimuths @ 55 m < 0.84%.
```

## 3. Cynic Closing Verdict & Next Moonshots

```text
VERDICT: HeroLod0 triangle count (97k-171k tris x 25 heroes = ~3.2M tris, cull_mode: None) is the real remaining ceiling — 4x fewer pixels only dropped closeup 1.25x (5.08 -> 4.05 ms).
PREMORTEM_TOP_KILLER: Optimizing fragment shaders on closeup/street wastes effort; the next wave must cut transformed vertices/triangles on HeroLod0 before vs_skinned_3d runs.
COMPETITOR_KILL_SHOT: Rival ships K=16 diverse crowds with zero outfit twinning and < 3 ms on integrated GPUs via disk-cached archetypes + backface cluster-culled hair + 2-zone cloth tint.
OWN_CUTS_MADE: 2 major bottlenecks cut (64 B->32 B vertices + rigid-bone fast path & CrowdLod2 snap), saving 12.08 MiB VRAM (-39.9%) and ~1.0 ms (16%-22% 3D pass) at 10k people.
INCUMBENT_MOATS: Unreal MassEntity/MetaHuman carries Blueprint VM + string GameplayTags + 300+ MiB skeletal caches; we stay pure MPL-2.0 GPU-indirect at 56.8 MiB / 4.55-5.08 ms.
STILL_BLOCKED: x17 RTX 3070 Vulkan run (no hardware locally); Fernbank play/render.rs integration (separate PR after #1122); 3D sculpting (Claude Dec 31).
NEXT_BEST_MOVE: moonshot -> M-OUT-2 (64-tri backface cluster-cone culling on HeroLod0 hair) + M8 (O(N) 1-wg prefix-sum instances_3d_buf, -83.3% @ K=4 / -99.2% @ K=82) + M-OUT-6 (2-zone cloth tint).
```
