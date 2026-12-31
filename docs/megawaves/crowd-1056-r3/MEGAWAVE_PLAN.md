# Megawave Plan + Cynic Trial — `crowd-1056-r3` (`skinned_3d` 87% Attack)

**Date:** 2026-12-27  
**Branch:** `gemini/crowd-1056-r3-skinned` off `origin/master` @ `a6ccb5423` (includes merged `#1080`, `#1113`, `#1122`, `#1130`, `#1133`).  
**Constraints:** Zero AI attribution, zero `Cargo.toml` edits, zero `foreplay-motion` (`#1045`) or `play/render.rs` (`#1055`) edits, zero 3D sculpting, Colab `pixsoma-cine-t4` untouched.

---

## 1. Cynic 8-Lens Structural Indictment Sheet

| # | Lens | Blocker (`file:line` / measured fact) | Own vs. MOAT | What It Keeps Impossible | Exact Unblocking Cut | Proof / Metric |
|---:|---|---|---|---|---|---|
| 1 | **Hardware Betrayal** | `crowd_renderer.rs:119-128`: `CrowdSkinnedVertexGpu` is `64 B` (1 vert / 64 B cache line) storing `f32x3` normal, `f32x3` color, `u32` mat, `u16x4` joints (`bone_count=222`), `f32x4` weights. | Own | `-50%` vertex cache efficiency & `2×` VBO VRAM (`30.28 MiB` for `K=4`). | **`M4`:** `32 B` silicon-native layout (`Float32x3` pos + `Float16x4` nrm + sRGB `Unorm8x4` color+mat + `Uint8x4` joints + `Unorm8x4` weights) + `bone_count <= 255` boundary check. | `size_of == 32`, `3D Meshes` drops `30.28 → ~18.5 MiB`, `< 1%` parity. |
| 2 | **Hardware Betrayal** | `crowd_renderer.rs:2600-2645`: `~70%–80%` of `HeroLod0` tris (`Imani = 170,752`) are `1`-bone rigid `skull` hair/eyes (`w=[1,0,0,0]`), yet `vs_skinned_3d` runs a 4-iter dynamic loop with `j_arr`/`w_arr` arrays + `2` matrix reads/weight even on `CrowdLod2` (`26–52 m`). | Own | `85%–87%` of `street`/`closeup` (`4.76–5.13 ms`) stuck in `skinned_3d`. | **`M5`:** unrolled `w0 >= 0.996` rigid-bone fast path + `ft < 0.004` single-frame skip + `CrowdLod2` nearest-frame snap (`tier == 2` reads `1` matrix instead of `2`). | Isolated `skinned_3d` ms delta (`street` & `closeup`) + `N=64/256` parity. |
| 3 | **Escapeless-Looking Myth** | `crowd_renderer.rs:1718`: `instances_3d_buf` allocates `O(K × N)` sparse bucket slots (`K=4`: `5.76 MiB`; `K=16`: `23.0 MiB`; `K=82`: `118 MiB`) even though at most `2N` (`0.96 MiB`) can ever exist live. | Own | Blocks scaling finished crowd diversity from `K=4 → K=16..82` on tight VRAM. | **`M8`:** 3-stage `cull_count → prefix_sum (1 wg) → scatter` packing into **`2N` (`0.92 MiB`)** for *any* `K` (or keep tight `O(N)` buffer + `b_bucket_offsets`). | `InstanceBufs` drops **`5.95 → ~1.4 MiB` (`-76%` @ `K=4`, `-99%` @ `K=82`)**. |
| 4 | **Sacred Cow** | `crowd_renderer.rs:1012`: `cull_mode: None` rasterizes backfaces of closed `Skin` / `EyeOrDetail` geometry on `~3M` hero tris. | Own | Doubles fragment/triangle rasterization on closed body meshes. | Documented next cut: split `index_buf` into `solid_closed` (`Back`) vs `double_sided_ribbon` (`None`). | Measure `closeup` `1280×720` vs `640×360` first to prove fill-vs-vertex bound. |
| 5 | **Competitor Incumbent Trap** | Unreal `MassEntity` + `MetaHuman` crowds carry Blueprint VM/actor UObject graphs, string `GameplayTags`, `OnRep` replication mirrors, and `300+ MiB` skeletal texture caches. | **`MOAT`** | UE cannot scale 10k finished people in `5.4 ms` / `< 50 MiB` VRAM on integrated GPUs. | Keep pure `MPL-2.0` GPU-indirect `CrowdRenderer` + zero-readback `PersonaCrowdAnimGpuPipeline`. | `~45 MiB` total VRAM @ `10,000` finished people (`< 6 ms` Metal). |

---

## 2. Premortem & 90-Day Competitor Kill Shot

- **Premortem Top Killer:** *Assuming `skinned_3d` (`5.13 ms`) is vertex-fetch-bound when it could be rasterization/overdraw-bound from `170k`-tri hair ribbons at `cull_mode: None`.* **Tripwire:** print `closeup` wall ms @ `1280×720` AND `640×360` in `ten_thousand_people_gate` to measure exact fill-rate sensitivity directly!
- **90-Day Competitor Kill Shot:** *A ruthless rival ships `K=16` visually distinct crowds with zero outfit twinning and live physics hair/cloth in `< 4 ms` on integrated GPUs by caching disk-baked archetypes + vertex-packed GPU-only skinning.* **Counter-move (Zero Sculpting):** `M4 + M5 + M8` removes the VRAM/bandwidth ceiling for `K=16..82` *today*, unlocking cached `Attire::to_bytes` + 2-zone upper/lower cloth tinting (`cloth_tint_pad.w`) next wave.

---

## 3. Outside-the-Box Moonshot Bets (Next Horizon)

1. **`M-OUT-1` — Split `solid` vs `ribbon` Indirect Sub-Ranges (`cull_mode: Back` on body/eyes):** Partition `HeroLod0` index slice into `[solid_tris | ribbon_tris]` inside the *same* VBO/IBO (`+1` cheap indirect pass or sorted draw), cutting **50% of closed-body rasterization** with zero holes in hair/cloth.
2. **`M-OUT-2` — Meshlet / Cluster-Culled `HeroLod0` Hair (`64`-tri clusters + Hi-Z):** `~75%` of `HeroLod0` is hair strands wrapping around the back of the head — backface cluster-cone culling deletes **~45% of all hero hair vertices before vertex shading even fires**.
3. **`M-OUT-3` — Per-Frame Shared `Hero` `pose_cache` via Quantized Phase Buckets (`32` frames/cycle):** Instead of interpolating `f0/f1` per vertex for `9.6M` vertices, quantize `CrowdLod1`/`Hero` to `32` or `64` pre-baked frames (only `2.6 MiB` total VRAM!) — **eliminates 50% of all bone fetches AND 100% of matrix `mix()` FMAs forever** with `< 0.5°` max angular error!
4. **`M-OUT-4` — `gsplat` Hybrid `HeroLod0` Distant-Hair Splats:** Replace thin `< 1.5 px` hair ribbons on `NearLod1`/`CrowdLod2` with anisotropic Gaussian-alpha billboards (`gsplat` style), erasing aliasing & alpha-overdraw sparkle across `10,000` moving heads.
5. **`M-OUT-5` — Cross-Pollination with `mapsynth`:** Reuse `M4` `32 B` vertex packing + `M8` `1-workgroup prefix-sum` in `grist_crystal_live` (`foreplay-tessera-scatter`) for `1,000,000+` live GPU grains with zero CPU readback.
6. **`M-OUT-6` — 2-Zone Upper/Lower Cloth Tinting via Free `cloth_tint_pad.w` + `sRGB` Vertex Bit:** Split shirt vs trousers tint by rest height `y` (or 1-bit encoded in `Unorm8x4` `.a` alongside `mat_kind`!) → **instant `4×`–`10×` visual variety at zero VRAM and zero sculpting cost**.

---

## 4. `NOW` Execution Scope (`gemini/crowd-1056-r3-skinned`)

- **`M4` (`32 B` silicon-native `CrowdSkinnedVertexGpu`):** `Float32x3` pos + `Float16x4` normal + sRGB `Unorm8x4` color+mat + `Uint8x4` joints + `Unorm8x4` weights (`-50%` VBO VRAM & fetch BW; `bone_count <= 255` boundary check).
- **`M5` (Unrolled Rigid-Bone Fast Path + `CrowdLod2` Nearest-Frame Snap):** skips 4-iter loop/arrays on rigid hair/eye vertices (`w0 >= 0.996`), skips `m1` fetch when `ft < 0.004` or `tier == 2`.
- **`M8` (`O(K×N) → O(N)` Tight Prefix-Compacted 3D Instances):** `cull_count → 1-wg prefix_sum → scatter` into `2N` `48 B` slots (`-83.3%` @ `K=4`, `-99.2%` @ `K=82`), zero `bucket_uniform_bufs`!
- **Fill-vs-Vertex Diagnostic (`ten_thousand_people_gate`):** measure `closeup` @ `1280×720` vs `640×360` to prove exact bottleneck for Round 4 (`M-OUT-1` / `M-OUT-2`).
