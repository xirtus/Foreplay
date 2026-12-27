# Adversarial Zero-Trust `GAP_LEDGER.md` — `crowd-1056-moonshots`

- **Worktree:** `/Users/xmacbookm5/Projects/deluxeSoftware/foreplay-1056`
- **Branch / Base:** `gemini/crowd-1056-amok-all` (unstaged working-tree diff atop `81ab9daf5` / `gemini/crowd-1056-r3-skinned`)
- **Modified tracked files:** `crates/foreplay-render/src/crowd_renderer.rs` (+672/-162 total across 2 files), `crates/foreplay-render/examples/ten_thousand_people_gate.rs`
- **Untracked:** `docs/amok/crowd-1056-moonshots/`
- **Evidence checked:** `git status`, `git diff 81ab9daf5..HEAD` (empty), full unstaged `git diff`, direct inspection of `crowd_renderer.rs`, `ten_thousand_people_gate.rs`, `crowd_archetype.rs`, `grist.rs`, `grist_crystal_live.rs`, `/tmp/amok-1056-all/metrics.json`, `/tmp/amok-1056-final/metrics.json`, pixel-exact PNG diff + visual check of `crowd_10k_hero_closeup.png` vs `closeup_m_out_1_backface_skin.png`.
- **Hard-gate checks:**
  - `#![forbid(unsafe_code)]`: **PASS** (`crowd_renderer.rs:31`, `ten_thousand_people_gate.rs:15`)
  - Zero `Cargo.toml` edits: **PASS** (`git diff -- Cargo.toml crates/foreplay-render/Cargo.toml` empty)
  - Zero AI attribution in source files: **PASS**
  - Storage buffers per shader stage (`<= 8` WebGPU default): **PASS** (`cs_cull_and_count`: 8 [7 RW + 1 RO]; `cs_prefix_sum_buckets`: 5; `cs_scatter_3d`: 5; `vs_skinned_3d`: 3)
  - Zero `INDIRECT_FIRST_INSTANCE` assumption: **PASS** (all `first_instance = 0`; `vs_skinned_3d` indexes via `b_bucket_offsets[u_bucket.bucket_id] + iid`)
  - Feature guards: **PASS** (`TIMESTAMP_QUERY` guarded at `crowd_renderer.rs:928`)
  - Encoder-timeline resets & barriers: **PASS** (`indirect_3d_buf`/`indirect_quad_buf` reset via `copy_buffer_to_buffer`; `bucket_counts_buf`/`stats_buf`/`dispatch_args_buf` cleared via `encoder.clear_buffer`; `cull -> prefix_sum -> scatter` run sequentially in one compute pass with automatic wgpu storage barriers)

## Findings Summary

- **P0:** 0
- **P1:** 2 (`G1`, `G2`)
- **P2:** 5 (`G3`, `G4`, `G5`, `G6`, `G7`)
- **P3:** 3 (`G8`, `G9`, `G10`)

**VERDICT:** `HOLD_P1` — Zero active P0 crashes/holes/races at `K = 4` (or `K <= 85`), but 2 real P1 defects (`G1` latent corruption at `K >= 86` despite *"any K"* contract; `G2` 2× under-reported 3D draw-call telemetry).

---

## P1 — Broken Public Contract / Misleading Telemetry

### `G1` — Silent 8-bit `bucket` wraparound at `K >= 86` (`bucket >= 256`) with no constructor guard
- **Location:** `crates/foreplay-render/src/crowd_renderer.rs:640-660`, `2747`, `3106` (comments claiming *"for ANY K"*: lines `552`, `2271`, `3039`; `AMOK_STATE.md:11`)
- **Evidence:** `emit_3d_instance` packs `(bucket & 0xFFu) | (fade_mode_u << 8u) | (slot << 10u)` and `cs_scatter_3d` unpacks `pref.bucket_and_slot & 0xFFu`. With `CROWD_3D_TIERS = 3`, `bucket` fits in 8 bits only for `archetype_count <= 85` (`85 * 3 = 255`). `CrowdRenderer::new` checks `!is_empty()` and `bone_count <= 255` but **does not check `bank.archetypes.len() <= 85`**. The repo already has 82 `GENNY` identities (`246` buckets — only **3 archetypes** of headroom). At `K >= 86`, `bucket = 256` silently wraps to `0` and writes into `b_bucket_offsets[0] + slot`, corrupting bucket `0` (and potentially overflowing its slice into adjacent buckets).
- **Status:** Latent for `K <= 85`; becomes **P0 data corruption** at `K >= 86`.
- **Kintsugi Fix:** Either (a) widen `bucket` to 12 bits (`0xFFFu`, up to `1,365` archetypes; `slot` gets 18 bits = `262,143` max 3D instances, or store `bucket` + `slot` in separate `u32`s inside `Pending3dRefGpu` by packing `person_idx`? Wait — better to keep `Pending3dRefGpu` at `16 B` and use 10–12 bits for `bucket` + assert both `bucket_count <= 1024` and `max_people * 2 <= 2^20`), AND (b) reject unsupported `bank.archetypes.len()` in `CrowdRenderer::new` with an explicit error matching the `bone_count > 255` guard.

### `G2` — `CrowdFrameStats::draw_calls_3d` and `draw_calls_crowd_total` under-report actual GPU indirect draws by 2×
- **Location:** `crates/foreplay-render/src/crowd_renderer.rs:447`, `1911-1927`, `2148-2163`
- **Evidence:** `M-OUT-1` splits every 3D bucket into **two** `draw_indexed_indirect` calls (`[B..2B]` with `cull_mode: Back` for Skin + `[2B..3B]` with `cull_mode: None` for Cloth+Eye+Hair). For `K = 4`, `encode_frame_masked` submits **`24` 3D indirect draws** (`26` total crowd draws with shadow + impostor). Yet `readback_stats` still computes `draw_calls_3d = self.archetype_count * 3` (`12`) and `draw_calls_crowd_total = draw_calls_3d + 2` (`14`). Both `/tmp/amok-1056-all/metrics.json` and `/tmp/amok-1056-final/metrics.json` therefore report `"draw_calls_3d": 12, "draw_calls_crowd_total": 14`.
- **Kintsugi Fix:** Compute `draw_calls_3d = self.archetype_count * (CROWD_3D_TIERS as u32) * 2` (`24` for `K = 4`, `26` total), and update the doc comment on `CrowdFrameStats::draw_calls_3d` so API and `metrics.json` match actual GPU draw submissions. (Optionally track `logical_buckets_3d` separately if desired.)

---

## P2 — Structural Cleanup, Defensive Bounds, & Doc Accuracy

### `G3` — Unchecked `person_capacity` ceiling for `slot << 10u`, `counts_mode.z * 2u`, and `scatter_wg` (`65535`)
- **Location:** `crates/foreplay-render/src/crowd_renderer.rs:2747`, `3031-3034`, `3108`
- **Evidence:** `slot << 10u` wraps above `4,194,303` (`cap >= 2,097,152` worst-case `2 * cap` cross-fade emissions); `counts_mode.z * 2u` wraps `u32` at `2^31`; `scatter_wg = (pending_clamped + 63u) / 64u` exceeds WebGPU `max_compute_workgroups_per_dimension` (`65535`) above `4,194,240` pending instances.
- **Kintsugi Fix:** Enforce `max_people <= MAX_CROWD_PEOPLE` (matching the packed `slot` bit width and `65535 * 64 / 2`) in `CrowdRenderer::new` and `set_population`, or clamp `scatter_wg`.

### `G4` — Dead `[0..B]` slice in `indirect_3d_buf` and `indirect_3d_reset_buf`
- **Location:** `crates/foreplay-render/src/crowd_renderer.rs:545-547`, `680`, `723-729`, `869`, `877`, `1911-1927`, `3026-3028`
- **Evidence:** `indirect_3d_buf` allocates `3 * B` `DrawIndexedIndirectArgsGpu` entries (`[0..B]` full | `[B..2B]` solid Skin | `[2B..3B]` ribbon). After `M-OUT-1` shipped unconditionally, `[0..B]` is never drawn, yet it is still allocated, copied every frame on reset, and written in `cs_prefix_sum_buckets`.
- **Kintsugi Fix:** Shrink both buffers to `2 * B` (`[0..B]` solid Skin, `[B..2B]` ribbon Cloth+Eye+Hair) and remove the dead `[0..B]` template write and `b_indirect_3d[b]` store.

### `G5` — Dead leftovers from killed moonshots (`M-OUT-2`, `M-OUT-6`) and stale comments / `AMOK_STATE.md`
- **Locations:**
  - `crowd_renderer.rs:479-482`: `ArchetypeTierMeshDesc` keeps 4 dead fields (`non_hair_ribbon_first_index`, `non_hair_ribbon_index_count`, `hair_first_index`, `hair_index_count` — always hardcoded to `ribbon_*` / `0`).
  - `crowd_renderer.rs:2598-2600`: `CrowdCullStatsAtomic` keeps dead `hair_hero_count`, `hair_clusters_total`, `hair_clusters_culled` fields, diverging from `_pad0.._pad2` in Rust (`416-418`), `CROWD_PREFIX_SUM_WGSL` (`3004-3006`), and `CROWD_SCATTER_3D_WGSL` (`3084-3086`).
  - `crowd_renderer.rs:365`, `1349`: `CrowdBucketUniformGpu::base_offset` is always `0` and never read in `vs_skinned_3d`.
  - `crowd_renderer.rs:178`: `CrowdSkinnedVertexGpu::from_with_height` takes an unused `_arch_height_m: f32` parameter.
  - Stale comments: `crowd_renderer.rs:16-24` (describes old single-pass `cs_cull_and_compact`), `crowd_renderer.rs:966` (references `M-OUT-2 HeroLod0 hair cluster culling pipelines`), `crowd_renderer.rs:2125` (says `32-byte` instead of `48-byte`).
  - `docs/amok/crowd-1056-moonshots/AMOK_STATE.md:1-21`: still lists killed `M-OUT-2/3/4/6`, `CrowdMoonshotFlags`, and wrong `[Skin+Eye | Hair+Cloth]` split; quotes `0.92 MiB` (`-83.3%` @ `K=4`, `-99.2%` @ `K=82`) omitting `pending_3d_buf` (`0.31 MiB`, actual total 3D compaction = `1.22 MiB`, `-77.8%` @ `K=4`, `-98.9%` @ `K=82`).
- **Kintsugi Fix:** Remove dead fields/params, align `CrowdCullStatsAtomic` padding names with Rust/`PREFIX_SUM`/`SCATTER`, update stale comments and `AMOK_STATE.md` to reflect shipped state only.

### `G6` — `M-OUT-1` `tri[0]`-only material split & missing defensive WGSL bounds guards
- **Locations:** `crates/foreplay-render/src/crowd_renderer.rs:699-707`, `2742`, `3020-3028`, `3120`
- **Evidence:**
  - `crowd_renderer.rs:699-707`: classifies each triangle solely by `mesh.vertices[tri[0]].material_kind`, and `chunks_exact(3)` silently drops trailing indices if `indices.len() % 3 != 0`. (Current `crowd_archetype.rs` builds uniform-material vertex slices per part, so no mixed-material triangles observed today.)
  - Pixel-exact diff of `crowd_10k_hero_closeup.png` vs `closeup_m_out_1_backface_skin.png`: `285 / 921,600` px (`0.0309%`) differ (`153` px `> 16`, max channel diff `228`, PSNR `48.29 dB`, SSIM `0.99965`), concentrated at tiny edge/socket pixels (e.g. `x=[610..623], y=[102..106]`; `x=[922..937], y=[539..547]`). No visible holes at `1280×720`.
  - `crowd_renderer.rs:2742`: `atomicAdd(&b_bucket_counts[bucket], 1u)` lacks `if (bucket < arrayLength(&b_bucket_counts))`.
  - `crowd_renderer.rs:3020-3028`: `cs_prefix_sum_buckets` lacks `min(..., min(arrayLength(&b_bucket_counts), min(arrayLength(&b_bucket_offsets), arrayLength(&b_indirect_3d) / 3u)))`.
  - `crowd_renderer.rs:3120`: `cs_scatter_3d` lacks `if (pref.person_idx >= arrayLength(&b_people)) { return; }`.
- **Kintsugi Fix:** Classify a triangle as `solid` only when all 3 vertices have `material_kind == 0` (and assert `mesh.indices.len() % 3 == 0` or validate), and add the 3 lightweight `arrayLength` guards in WGSL.

### `G7` — `PARKING_LOT.md` unit nit, missing final-build numbers, and unverified probe file
- **Location:** `docs/amok/crowd-1056-moonshots/PARKING_LOT.md:1-51`
- **Truth Check vs. `/tmp/amok-1056-all/metrics.json` & `/tmp/amok-1056-final/metrics.json`:**
  - All 7 ablation-table rows (`R3+M8`, `+M-OUT-1`, `+M-OUT-2`, `+M-OUT-3`, `+M-OUT-4`, `+M-OUT-6`, `ALL`): **VERIFIED (EXACT MATCH)** to `/tmp/amok-1056-all/metrics.json`.
  - `hero_hair_ibo_bytes` (`31,336,704 B = 29.89 MiB`, `164.2%` of `19,086,272 B` 3D meshes): **VERIFIED**.
  - `EyeOrDetail` archetype totals (`114,365`, `97,220`, `170,693`, `102,238`): **VERIFIED**.
  - Line 26 unit error (**minor**): cites `2.67 MiB vs 667 KiB` — actual `PoseAtlas` in `all` is `3,410,944 B = 3,331 KiB = 3.25 MiB` (delta vs `667 KiB` is `2,664 KiB = 2.60 MiB`).
  - Missing final clean-build section: `PARKING_LOT.md` only cites `/tmp/amok-1056-all/metrics.json`; it does not yet list the clean winners-only run in `/tmp/amok-1056-final/metrics.json` (`overview=2.35 ms`, `street=4.41 ms`, `closeup=4.60 ms`, `pga=0.27 ms`, `impostor_bake=34.2 ms`, `pose_atlas=667 KiB`, `instances_3d=0.92 MiB`, `pending_3d=0.31 MiB`, `parity_64 lum_delta=0.1746% / SSIM=0.9840`, `parity_256 lum_delta=0.2157% / SSIM=0.9763`, `walk_24_max_jump=1.999%`).
  - `M-OUT-5`: `GRIST_STRIDE: u64 = 32` is **VERIFIED** (`crates/foreplay-iguazu/src/grist.rs:22`), and `out_grains` mirror is **VERIFIED** (`crates/foreplay-tessera-scatter/examples/grist_crystal_live.rs:424-426`). The `0.0153 ms p50 @ 6,250 chunks` figure is **UNVERIFIED** (`m_out_5_probe.rs` is not present in the repo).
- **Kintsugi Fix:** Fix `2.67 MiB → 2.60 MiB delta (3.25 MiB total)`, add the clean `/tmp/amok-1056-final/metrics.json` summary table, and label `m_out_5_probe.rs` timing as external/scratch probe.

---

## P3 — Nits

### `G8` — `instance_buffers_bytes()` omits shadow & M8 prefix metadata buffers
- **Location:** `crates/foreplay-render/src/crowd_renderer.rs:2215-2217`
- **Detail:** Returns `instances_3d_buf + pending_3d_buf + instances_impostor_buf` (`1.68 MiB` @ 10k), omitting `instances_shadow_buf` (`320 KiB`), `bucket_counts_buf`, `bucket_offsets_buf`, and `dispatch_args_buf`. Clarify doc comment or expose a full breakdown.

### `G9` — `cull_bgl` sits at exactly `8/8` WebGPU default storage buffers
- **Location:** `crates/foreplay-render/src/crowd_renderer.rs:974-983`, `2611-2618`
- **Detail:** Legal on WebGPU today (`7` RW + `1` RO = `8`), zero headroom for future storage bindings in `cs_cull_and_count` without packing or moving work to `cs_scatter_3d`.

### `G10` — Missing targeted unit tests for `M8` edge cases & `M-OUT-1` partitioning
- **Location:** `crates/foreplay-render/src/crowd_renderer.rs` (`mod tests`)
- **Detail:** No unit test covers `bank.archetypes.len()` limit rejection (`G1`), `set_population` reallocation rebuilding `scatter_bg`/`skinned_frame_bg`, or asserting `solid_index_count + ribbon_index_count == index_count` with `draw_calls_3d == 2 * K * 3`.

---

## Kintsugi Closure Receipt (2026-12-27, Post-Fix Verification Run)

**Final Status: PASS — `0 open P0 / 0 open P1`** (`G1`, `G2`, `G3`, `G4`, `G5`, `G6`, `G7`, `G10` closed; `G8`/`G9` non-blocking P3 notes retained).

| Gap | Fix Applied | Verified By |
|---|---|---|
| `G1` (P1) | Added `MAX_CROWD_ARCHETYPES = 85` explicit guard in `CrowdRenderer::new` | `assert_eq!(MAX_CROWD_ARCHETYPES * CROWD_3D_TIERS, 255)` |
| `G2` (P1) | Fixed honest `draw_calls_3d = self.archetype_count * (CROWD_3D_TIERS as u32) * 2` (`24` 3D + `1` imp + `1` shd = `26`) | `ten_thousand_people_gate` prints `26`; unit test asserts exact `draw_calls_3d` |
| `G3` (P2) | Added `MAX_CROWD_PEOPLE_CAPACITY = 2_000_000` guard in `new` & `set_population` | Compiled & verified |
| `G4` (P2) | Shrunk `indirect_3d_buf` & `indirect_3d_reset_buf` from `3*B` to `2*B` (`[0..B]` solid all-`Skin` \| `[B..2B]` ribbon) | Compiled, `8/8` pass, `0` validation errors |
| `G5` (P2) | Removed dead `non_hair_ribbon_*`/`hair_*` fields, `from_with_height`, `hair_*` stats aliases; synced `AMOK_STATE.md` | Compiled, zero warnings in `crowd_renderer.rs` |
| `G6` (P2) | Tightened `solid` partition to all 3 vertices `mat == 0` + added WGSL `arrayLength` guards on `b_bucket_counts`, `b_bucket_offsets`, `b_people` | `8/8` pass; `N=64`/`N=256` parity `0.175%`/`0.216%` |
| `G7` (P2) | Fixed `PoseAtlas` delta `2.60 MiB` (`2,664 KiB`), recorded final `/tmp/amok-1056-final/metrics.json`, noted external `m_out_5_probe.rs` path | Docs updated |
| `G10` (P3) | Added `M-OUT-1` partition, `MAX_CROWD_ARCHETYPES`, and honest `draw_calls_3d` assertions in `crowd_renderer.rs` unit test | `crowd_` **8/8 PASS** |

**Final Verified Hardware Metal Output (`/tmp/amok-1056-final/metrics.json`, `1280×720`, Apple M5 Metal):**
- `cargo test --release -p foreplay-render --lib crowd_ -- --nocapture`: **8/8 PASS** (`11.43s`)
- `ten_thousand_people_gate`: **PASS** (`0` reallocs, `34` PNGs)
- `Sweep N=10,000`: **`3.88 ms` GPU** (`4.24 ms` total = **`235.6 FPS`**, `2.09×` vs R1)
- `Overview`: **`2.56 ms`** (`390.6 FPS`) | `Street`: **`4.05 ms`** (`246.9 FPS`) | `Close-Up`: **`4.27 ms`** (`234.2 FPS`)
- `N=64`: `0.175%` (`SSIM 0.9840`) | `N=256`: `0.216%` (`SSIM 0.9763`) | `Walk-In 24`: max jump **`2.00%`**
- `Draws`: **`26`** (`24` 3D + `1` imp + `1` shd)
