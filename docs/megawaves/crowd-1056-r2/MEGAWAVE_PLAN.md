# Megawave Plan — `crowd-1056-r2` + `gsplat` Cross-Pollination

**Date:** 2026-12-27  
**Mode:** `/gaps-auditor → /kintsugi → /moonshot → /megawave` (`#1056` Round 2, `MPL-2.0`, `#![forbid(unsafe_code)]`, zero 3D model sculpting).  
**Related Ships:** `xirtus/Foreplay#1080` merged (`mapsynth` `8b407c5`, `76.9 FPS @ 1080p`, live zero-readback `Iguazu::Grist → Crystal` GPU pipeline); `xirtus/Foreplay#1097` merged (`10,000` finished `GENNY` people @ `176.4 FPS` Apple M5 Metal).

---

## 1. Reality Anchor & Repetition Radar

- **Live `#1056` Baseline (`29ca769db`, Apple M5 Metal):** `foreplay-persona` `crowd_` PASS, `foreplay-render` `crowd_` `8/8` PASS, `persona_crowd_anim_gpu` `4/4` PASS (`Selene` bake `299.37 ms`, `az=0..240°` fg delta `0.043%–0.735%` @ `55 m`, `N=64` `delta=0.139%`, `PSNR=32.07 dB`, `SSIM=0.9874`).
- **Sibling Reuse Found:** Open `MERGEABLE` PR `#944` (`foreplay-flora`) already proves `SoftwareOmm256` (`16×16` micro-triangle bitmasks) + `ImpostorOutlineLut` (`16×18` 8-strip silhouette bounds) on Metal (`74/74` PASS).
- **External Study (`nerfstudio-project/gsplat`, Apache-2.0, v1.6.0-dev):** **Do NOT** pull CUDA/PyTorch `gsplat` as a dep into pure-Rust `MPL-2.0` `mapsynth` or `foreplay-render`. **DO** port its 5 highest-leverage algorithmic primitives cleanly in pure Rust/WGSL:
  1. **AccuTile** conservative silhouette bounds (PR #927) → `crowd_impostor` tight quad (`M1`) + `crystal_holo3d` / `grist_crystal_draw` tight tile scheduling.
  2. **Split SH / Deferred Attribute Blending** → `crowd_impostor` single-shade pre-blended G-buffer (`M2`) + `mapsynth` baked directional sheen/iridescence lobes.
  3. **HiGS `fp16` macro-tile packing** → `crowd_renderer` / `crowd_impostor` `48 B` packed instances (`M3`) + `mapsynth` `crystal_holo3d` `Rgba16Float` G-buffer compression.
  4. **Morton / PLAS 2D sorting + k-means SH / PNG compression** → `mapsynth` baked horizon/micro-radiance atlases (`trace.rs`, `horizon.rs`).
  5. **Sparse active-tile rasterization + ID/count/top-contributor queries** → exact overdraw heatmaps & GPU pass-isolation telemetry (`crowd_renderer`, `crystal_holo3d`, `grist_crystal_live`) + MCMC `inject_noise` local-minima escape for `holo_fit.rs`.
- **Repetition Radar:** (1) Re-running blind end-to-end `gpu_ms` without per-pass `TIMESTAMP_QUERY` attribution; (2) Copying square billboard quads across `crowd_impostor` & `flora` wasting `~50%–75%` empty-sky fragments; (3) Re-submitting `K × 4` tiny `CommandEncoder`s during offline atlas bakes; (4) `queue.write_buffer` resets clobbering multi-camera command encoders.

---

## 2. 12-Month Peak (24/7 Multi-Agent Fleet, Bunraku Roles)

1. **10,000+ Finished People on Low-Grade GPUs (`< 8 ms` on RTX 3070, `< 3.5 ms` on M5):** Tight silhouette/strip impostors + single-shade G-buffer + prefix-compacted `O(N)` `48 B` instances + `K = 16` cached `Attire::to_bytes` archetypes with 2-zone upper/lower cloth tinting.
2. **Self-Built Factory (Meta-Leverage):** Reusable `TIMESTAMP_QUERY` pass-isolation harness + `CrowdPassMask` inside `ten_thousand_people_gate` (shared pattern for `grist_crystal_live`, Fernbank `#1055`, and `x17` RTX 3070 runs) — eliminates guesswork profiling permanently.
3. **MapSynth × Crowd Shared Impostor/Splat Substrate:** One pure-Rust `MPL-2.0` `tile_bounds` + `fp16_pack` + `Morton/k-means` codec powering both `mapsynth` SEM micro-atlases and Foreplay `crowd_impostor` / `flora` impostors.
4. **Stack Sovereignty:** Zero CUDA/PyTorch runtime dependencies; 100% portable Metal / Vulkan / DX12 / WebGPU via `wgpu` 30 + `#![forbid(unsafe_code)]` + `MPL-2.0`.

---

## 3. Time Compression (`Leverage = (Impact × Multiplier) / Serial Cost`)

| Tier | Item | Leverage | Today Action / Probe |
|---|---|---:|---|
| **`NOW`** | **`K1` Kintsugi:** encoder-timeline `indirect_reset_buf` + `clear_buffer(&stats_buf)`, `b_stats` overflow sync, `bake()` submit batching (`K×4 → K`), doc drift (`4×4` / `2048×2048`), `TIMESTAMP_QUERY` pass-isolation telemetry | **60** | Ship in `crowd-1056-gsplat` PR |
| **`NOW`** | **`M1` AccuTile** conservative silhouette quad (`tight_xz_radius`, `tight_y_radius` in free `center_y_radius_pad.zw`, `-45..55%` empty fragments) | **80** | Falsify on Metal (`fg_delta < 1.0%`) |
| **`NOW`** | **`M2` Pre-Blended G-Buffer Single-Shade** `fs_impostor` + tap pruning (`w < 0.04`) — up to `6×` fewer BRDF evals/px | **80** | Falsify on Metal (`fg_delta < 1.0%`, `SSIM >= 0.97`) |
| **`NOW`** | **`M3` HiGS `fp16` `48 B` instance packing** (`-40%` VRAM/BW on `instances_3d_buf` & `instances_impostor_buf`) + remove dead `hair_tint_pad.w` | **45** | Falsify `size_of == 48` & `N=10k` ms |
| **`NEXT_WAVE`** | **Prefix-sum `O(N)` compacted 3D instance buffer** (kills `O(K×N)` sparse bloat: `K=82` `196.8 MiB → 1.6 MiB`) + **`K = 8..16` cached `Attire::to_bytes` archetypes + 2-zone cloth tint** (`cloth_tint_pad.w`) | **36** | Design locked; needs zero sculpting |
| **`NEXT_WAVE`** | **Per-instance bone-palette pre-blend compute pass** (kills `4×2 = 8` matrix reads/vertex in `vs_skinned_3d` for `1.5M` hero tris) | **28** | Unlocks after `N_hero` rises |
| **`NEXT_WAVE`** | **`mapsynth` `gsplat` port:** `Morton` + k-means SH atlas codec (`trace.rs`/`horizon.rs`) + `MCMC inject_noise` in `holo_fit.rs` + sparse active-tile heatmap in `crystal_holo3d` | **40** | Separate `xirtus/Mapsynth` PR |
| **`NEXT_WAVE`** | **Review/merge `#944` (`flora` `SoftwareOmm256` + `16×18` silhouette strips)** + share strip bounds helper with `crowd_impostor` | **24** | Separate owner sign-off |
| **`TRUE_LONG_POLE`** | **`x17` RTX 3070 Vulkan run** of `ten_thousand_people_gate` | — | Blocked: no RTX 3070 locally |
| **`TRUE_LONG_POLE`** | **Fernbank live crowd wiring (`play/render.rs`)** | — | Blocked: `#1055` |
| **`TRUE_LONG_POLE`** | **3D model sculpting** (bodies, faces, animals, garment shapes) | — | Waits for Claude Dec 31 |

---

## 4. Adversarial Premortem (Prevention Locked Before Edits)

1. **Silent silhouette clipping from `M1` tight quad (`tight_xz_radius`):** Prevented by measuring `max_xz_r_sq` & `max_y_abs` across **every vertex of all `ATLAS_PHASES`**, adding `1.06× + 0.035·R` margin (covers 2-px dilation + bilinear tap), smoothly interpolating to `1.0` near zenith (`elev_sq²`), and gating on `crowd_impostor_matches_3d_brightness_within_1_percent` across all 4 azimuths.
2. **Brightness drift > `1.0%` from `M2` pre-blended shading:** `az=240°` baseline is already `0.735%` fg delta (`az=0°` is `0.946%` full delta!). Prevented by applying per-material tint **before** albedo accumulation, keeping unnormalized Toksvig mean normal `n_sum / alpha_sum` (exact `r` coherence!), renormalizing `alpha_sum` by kept tap weight, and **reverting/tuning immediately** if any angle hits `>= 1.0%`.
3. **Half-precision (`fp16`) banding or NaN from `M3`:** `world_pos_yaw` stays full `f32` (`16 B`); only bounded scales (`[0.25, 1.35]`), tints (`[0.18, 3.2]`), `fade_t` (`[0, 1]`), and `cloth_fold` (`[-0.35, 0.35]`) use `pack2x16float` (`~0.001` precision!). Verified against `N=64` & `N=256` `SSIM`/`PSNR`.
4. **Collision with active sibling worktrees (`#1045`, `#1055`, `#1058`):** Hard file fence — touch ONLY `crates/foreplay-render/src/{crowd_impostor.rs,crowd_renderer.rs}`, `crates/foreplay-render/examples/ten_thousand_people_gate.rs`, and `docs/`.

---

## 5. Factory Asset & Handoff

- **Factory Asset Delivered (`NOW`):** `CrowdPassTimings` / `CrowdPassMask` `TIMESTAMP_QUERY` pass-isolation profiler built into `CrowdRenderer` + `ten_thousand_people_gate`, reusable on `x17` RTX 3070 and post-`#1055` Fernbank integration.
- **Serial Spine (`S0`):** `CrowdImpostorArchetypeGpu` (`tight_xz_radius`, `tight_y_radius` in `.zw`) + `48 B` packed instance layouts verified by `const _: () = assert!(size_of::<...>() == 48)`.
- **Stop-Loss:** If any Moonshot (`M1`, `M2`, `M3`) regresses parity (`>= 1.0%`) or fails to beat baseline `gpu_ms`/bytes in `--release`, discard it cleanly into `GRAVEYARD.md` and ship only verified winners.
