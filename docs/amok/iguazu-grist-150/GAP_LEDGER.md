# Zero-Trust GAP Ledger — `gemini/iguazu-grist-amok`

- **Auditor:** Fresh zero-shared-history `GAP_AUDITOR`
- **Branch / Base:** `gemini/iguazu-grist-amok` vs `8f18955a9`
- **Worktree:** `/Users/xmacbookm5/Projects/deluxeSoftware/foreplay-iguazu-amok`
- **Scope:** `grist.wgsl`, `grist.rs`, `lib.rs`, `tests.rs`, `grist_crystal_live.rs`, `receipt.json`, `git status` / `git diff --stat 8f18955a9`, cross-checked against `matsynth@8b407c5` (`src/grist_bridge.rs`, `src/shaders/grist_crystal_pack.wgsl`, `src/shaders/grist_crystal_draw.wgsl`) and `crates/foreplay-sand/src/render/mod.rs`.
- **Verification mode:** Static audit + image inspection only (no `cargo build/test` executed).

## Gate Verdict

| Severity | Count | Status |
| --- | --- | --- |
| **P0** (blocker / correctness bug / UB / barrier divergence / ABI break) | **0** | PASS |
| **P1** (real gap / edge-case hazard / test- or benchmark-honesty issue) | **0 open (6 closed)** | **PASS** |
| **P2** (polish / extreme-scale hardening / docstring / sync) | **2 open (4 closed)** | NOTE |

## Closure Summary (Post-Fix Re-Verification)

All 6 `P1` findings (`P1-1` through `P1-6`) and 4 `P2` findings (`P2-1` through `P2-4`) were repaired and verified on Apple M5 Metal:
- **`P1-1` CLOSED:** `Clump::with_material` now encodes normal-exponent IEEE-754 float bits (`0x3f80_0000 | id.min(7)`, zero FTZ risk) and clamps `>= 8` to `7` (no wrap to `0`). `grist.wgsl` decodes the normal tag safely (`0.0 -> 0`). Verified by `material_tag_and_edge_cases_are_ftz_safe_and_sanitized`.
- **`P1-2` CLOSED:** `grist.wgsl` parks dead tail slots (`!(r > 0.0) || !is_finite_f32(r)`) at `s.eye.xyz - fwd * 1.0e5` using `fwd = norm3_safe(vec3f(s.view_proj[0].w, s.view_proj[1].w, s.view_proj[2].w))`, verified `clip.w < -1.0` behind near plane even for downward views. Contract vs `GristCrystalBuffer::validate()` documented in `grist.rs`.
- **`P1-3` CLOSED:** Added `is_finite_f32` / `finite01` / `finite01_vec3` guards across `norm3_safe`, dead-tail radius check, `me.wet`, and `mat.color_a/b`. Verified against raw `NaN`/`Inf` `GristCrystalStyle` struct literal in tests.
- **`P1-4` CLOSED:** Renamed determinism test to `deterministic_m8_scan_preserves_order_and_attributes_every_frame`; asserted all 4 `packed` words (`speed`, `oct_vel`, `oct_up` <= 1 LSB, `packed[3]` <= 1 LSB) in raw test; asserted octahedral L1/L2 normal, exact `packed[1..=3]` stability, palette/wet alpha, and dead-tail `clip.w < -1.0` in fused test; added `material_tag_and_edge_cases_are_ftz_safe_and_sanitized` covering `&[]`, `len > 8`, `count == 0`, `with_material(8)`, `NaN` style, and tight grain room.
- **`P1-5` CLOSED:** `receipt.json` and console output now split `-75.0%` combined grain VRAM honestly into **`-50.0%` duplicate `out_grains` mirror elimination (`8.00 → 4.00 MiB` at equal `131,072` cap)** and **`-50.0%` multi-material capacity pooling (`16.00 → 8.00 MiB`)**.
- **`P1-6` CLOSED:** Added inline `caveats` (`timing_notes`, `psnr_note`, `vram_note`) directly to `receipt.json`.
- **`P2-1` CLOSED:** Fixed `mapsynth::` → `matsynth::` docstrings in `grist.rs`.
- **`P2-2` CLOSED:** Saturating `running` addition in `scan_roots` and overflow-safe `limit = min(k, s.count.z - first)` in `deal`.
- **`P2-3` CLOSED:** Removed `oct_up ^ oct_vel` from fused grain hash → `mixed(vec3u(me.seed ^ mat.seed_salt, k, mat.seed_salt ^ 0x9e3779b9u))`, eliminating 1-ULP warp-order quantization avalanches (verified exact `packed[1..=3]` equality across runs!).
- **`P2-4` CLOSED:** Added `MOST_CLUMPS = 65_535 * 64` guard in `Grist::new`.
- **Verification receipt:** `foreplay-iguazu` **`18/18` unit + `2/2` doc-tests PASS (`0.25s`)**, `foreplay-sand` **`cargo check` PASS (`0.13s`)**, `grist_crystal_live` (`Apple M5`, `Metal`, `4` warmup / `16` timed) **`LEGACY p50 = 3.4978 ms (p99 4.4097 ms)` → `FUSED p50 = 3.0487 ms (p99 3.5580 ms)`**, **`-12.8%` p50 / `-19.3%` p99**, `lum_delta = 0.257%`, `psnr = 17.02 dB`.
- **Remaining P2 notes (honestly deferred):** `P2-5` (sequential A/B ordering; variance tightened by `4/16` warmup/timed), `P2-6` (upstream `xirtus/iguazu` sync & `xirtus/matsynth` double wet-darkening, logged in `PARKING_LOT.md`).

---

## Verified Clean Checks (PASS)

1. **`scan_blocks` (`@workgroup_size(256)`) barrier uniformity & math (`crates/foreplay-iguazu/shaders/grist.wgsl:124-150`):**
   - All three `workgroupBarrier()` calls sit in unconditional, uniform control flow (loop bound `SCAN_WG = 256u` is constant; `if (lid.x >= offset)` contains no barrier).
   - Hillis-Steele inclusive scan doubles `offset = 1, 2, 4, 8, 16, 32, 64, 128` with read-barrier-write-barrier separation — no RAW/WAR races and no off-by-one.
   - `next[i] = inclusive - k` yields exact exclusive prefix offsets.
   - `heads` capacity check: `slots = (clumps * 2).next_power_of_two() >= 2 * clumps > ceil(clumps / 256) = scan_blocks`, so `wid.x < arrayLength(&heads)` always holds.
2. **`scan_roots` (`@workgroup_size(1)`) & indirect args (`grist.wgsl:154-171`):**
   - `num_blocks = min(s.pack.y, arrayLength(&heads))`.
   - `sums` layout matches `grist.rs:361-362` byte-for-byte: `sums[2..=4]` (offset `8`, `12 B`) = `[(n+3)/4, 1, 1]` for `@workgroup_size(64)` with `CHUNK = 16` (`4` chunks/WG); `sums[5..=8]` (offset `20`, `16 B`) = `[6, n*16, 0, 0]`.
   - `n == 0` produces valid zero-count indirect dispatch `(0, 1, 1)` and draw `(6, 0, 0, 0)`.
3. **`deal` (`@workgroup_size(64)`) (`grist.wgsl:174-180`):**
   - Zero atomics, exact input clump order, bounded by `i < s.count.x`, `b < arrayLength(&heads)`, and `first + c < s.count.z`.
4. **Storage buffer count (`grist.wgsl:30-39`):**
   - **7** storage buffers (`bindings 1..=7`: `1` read-only + `6` read-write) and **2** uniform buffers (`bindings 0, 8`). Within WebGPU baseline limits (`<= 8` storage buffers, `<= 12` uniform buffers per stage).
5. **Backward compatibility with `foreplay-sand` (`crates/foreplay-sand/src/render/mod.rs:12,297,600,856-876,1425`):**
   - `Clump` remains `48 B`; `offset_of!(Clump, spread)` unchanged (`40`); `GRIST_WGSL` (`shaders/grist_draw.wgsl`) untouched; `Grist`, `GristConfig`, `GristEye`, `GRIST_ATTRIBUTES`, `GRIST_STRIDE`, `CLUMP_STRIDE`, `grind` unchanged in signature and default behavior (`pack.x = 0u`).
6. **`GristCrystalStyle` struct layout & `Grist::vram_bytes()` accounting (`grist.rs:41-53,215-242`):**
   - `GristCrystalStyle` is `48 B`, 16-byte aligned in WGSL uniform array stride (`8 * 48 = 384 B`).
   - All 11 allocated GPU buffers (`settings`, `materials`, `clumps`, `heads`, `next`, `forms`, `chunks`, `sums`, `grains`, `dispatch`, `draw`) are summed accurately in `vram_bytes()`. Matches `receipt.json` (`fused_total_vram_bytes = 4,768,324` exactly for `clumps = 4096, grains = 131_072`).
   - `cleavage_planes` is strictly clamped to `<= 8` in both `GristCrystalStyle::new` and `grist.wgsl:243`.
7. **Persistent seed hash (`grist.wgsl:239`):**
   - Uses `mixed(vec3u(me.seed ^ mat.seed_salt, k, oct_up ^ oct_vel))` — does **not** use transient buffer index `id.x`.
8. **Hygiene & licensing (`git status`, `git diff --stat 8f18955a9`):**
   - Zero `Cargo.toml` / `Cargo.lock` edits.
   - All edited source files carry `// SPDX-License-Identifier: MPL-2.0`.
   - Zero `TODO`/`FIXME`/`todo!`/`unimplemented!`/`panic!`/`unwrap()`/`expect()` in `grist.rs` or `grist_crystal_live.rs`.
   - Zero stray or unscoped edits (only the 5 code files, 2 updated proof artifacts, 2 new comparison PNGs, and `docs/amok/iguazu-grist-150/`).
   - `read_u32` readbacks in `grist_crystal_live.rs:1168-1177` execute strictly outside both timed loops.
   - `grain_count` (`91,440` = `45,712 + 45,728`) and `chunks` (`5,715` = `2,857 + 2,858`) match exactly between `LEGACY` and `FUSED`; visual inspection of `grist_crystal_side_by_side.png` confirms identical silhouettes, shadows, AO, camera, and lighting.

---

## P1 Findings (Real Gaps / Hazards / Honesty Issues)

### P1-1 — Subnormal `f32` material ID encoding is FTZ-vulnerable & `with_material` silently wraps `>= 8`
- **Where:** `crates/foreplay-iguazu/src/grist.rs:106-116`, `crates/foreplay-iguazu/src/grist.rs:333`, `crates/foreplay-iguazu/shaders/grist.wgsl:236`
- **Detail:**
  1. `Clump::with_material(id)` stores `f32::from_bits(id & 7)`. Values `1..=7` are **subnormal `f32`s** (exponent bits `0x00`). In `grist.wgsl:199,236`, `let me = clumps[c.x];` copies `Clump` with `pad: vec2f` before `bitcast<u32>(me.pad.x) & 7u`. WGSL/Metal/D3D12/Vulkan drivers are allowed to flush subnormal `f32` values to `+0.0` (FTZ/DAZ), which would silently collapse materials `1..=7` to material `0` on affected GPUs.
  2. `with_material(8)` silently wraps to `0` (`8 & 7 == 0`) instead of clamping to `7` or returning an error.
  3. `grind_packed_materials` silently truncates `materials.len() > 8` (`mats.len().min(MAX_GRIST_MATERIALS)`) with no warning or error.
- **Fix:** Store normal-exponent bits (e.g., `f32::from_bits(0x3f80_0000 | id.min(7))` while keeping default `0.0` → slot `0`), clamp `.min(MAX_GRIST_MATERIALS as u32 - 1)` in `with_material`, and either assert/document truncation for `materials.len() > 8` or change `pad` to `[u32; 2]` on a breaking minor bump.

### P1-2 — Dead tail grain parking is *below* world `-Y` (not "behind the eye") & fails `GristCrystalBuffer::validate()`
- **Where:** `crates/foreplay-iguazu/shaders/grist.wgsl:230-234`, `crates/foreplay-iguazu/src/tests.rs:570`, cross-check `matsynth@8b407c5/src/shaders/grist_crystal_draw.wgsl:93` & `src/grist_bridge.rs:94-97`
- **Detail:**
  - Comment says *"Park empty chunk tail slots safely behind the eye with zero radius"*, but code writes `g.at = vec3f(s.eye.x, s.eye.y - 1.0e5, s.eye.z)`. That is **straight below the camera** in world `-Y`, NOT behind the eye!
  - In a downward-looking camera (flight/terrain view) with `far > 1e5` or infinite reversed-Z, every dead tail grain sits dead-center in the view frustum. Because `grist_crystal_draw.wgsl:93` computes `let radius = max(in.at_radius.w, 1e-5);`, it will rasterize a ghost black shard at `1e-5 m` radius instead of culling it.
  - Additionally, CPU readback of `grind_packed_materials` contains `radius == 0.0` tail slots, which fail `matsynth::grist_bridge::GristCrystalBuffer::validate()` (`"non-positive or non-finite grain radius"`).
- **Fix:** Park dead slots strictly behind the camera using a view-forward direction derived from `s.view_proj` (or discard `in.at_radius.w <= 0.0` via degenerate clip position upstream in `matsynth`'s `grist_crystal_draw.wgsl`), update the misleading comments in `grist.wgsl`/`tests.rs`, and document the dead-tail contract vs `GristCrystalBuffer::validate()`.

### P1-3 — Incomplete `Inf`/`NaN` guards in `grist.wgsl` (`norm3_safe`, `r <= 0.0`, `wet`, `mix`)
- **Where:** `crates/foreplay-iguazu/shaders/grist.wgsl:192-198`, `230`, `238`, `247`, `252`
- **Detail:**
  - `norm3_safe(v)` checks `len2 < 1.0e-16 || len2 != len2` but omits `len2 > 3.4028234e38` (unlike `grist_crystal_pack.wgsl`'s `gcp_is_finite`). If `|v| > 1e19`, `len2 = +Inf`, `inverseSqrt(+Inf) = 0.0`, and `v * 0.0 = NaN`, corrupting `packed_normal`.
  - `if (r <= 0.0)` evaluates `false` for `NaN`, letting non-finite `spacing`/`Form.b.w` enter the live crystal packing branch.
  - `GristCrystalStyle` has `pub` fields (`color_a`, `color_b`). Callers bypassing `GristCrystalStyle::new` can inject `NaN`/`Inf` into `mix(mat.color_a.xyz, mat.color_b.xyz, pl.y)` and `wet_dark`; likewise `clamp(me.wet, 0.0, 1.0)` does not guarantee NaN removal in WGSL.
- **Fix:** Add an `is_finite_f32` guard (matching `grist_crystal_pack.wgsl:52-58`) to `norm3_safe`, change line 230 to `if (!(r > 0.0) || r != r || abs(r) > 3.4e38)` (or `is_finite`), and sanitize `me.wet` and `mat.color_a/b`.

### P1-4 — Test-name and assertion honesty gaps in `crates/foreplay-iguazu/src/tests.rs`
- **Where:** `crates/foreplay-iguazu/src/tests.rs:505-529`, `556-578`
- **Detail:**
  - `deterministic_m8_scan_emits_byte_identical_grains_every_frame` claims **byte-identical** output, yet allows `diff <= 1e-6` on `at_radius` and asserts only `ga.1[0] == gb.1[0]` (`speed`), never checking `packed[1]` (`oct_vel`), `packed[2]` (`oct_up`), or `packed[3]` (`wet/tone/open/heaped`).
  - `fused_inplace_multi_material_crystal_pack_preserves_abi_and_order` checks only `at_radius` (`<= 1e-6`) and `packed[3] & 0xff` (`cleavage_planes`), never verifying `packed[0]` (decoded octahedral normal unit length & stability), `packed[1]` (RGB/wet match to obsidian vs teal), `packed[2]` (non-zero deterministic `grain_seed` across frames), or `packed[3]` (`angularity`, `glint`, `rough` bytes).
  - Missing unit tests for edge cases: `GristCrystalStyle::new` NaN/Inf/`cleavage_planes > 8` sanitization, `Clump::with_material` (`0..=7`, `>= 8`), `grind_packed_materials` with `materials = &[]`, `materials.len() > 8`, `self.count == 0`, and tight `grains < clumps * 16`.
- **Fix:** Rename the determinism test to reflect 1-ULP `link` tolerance (or sort in `link` for true byte-identity), assert all 4 `packed` words in both tests, and add the edge-case tests above.

### P1-5 — `receipt.json` conflates mirror elimination (`-50%`) with capacity pooling (`-50%`) in its `-75.0%` grain VRAM headline
- **Where:** `crates/foreplay-tessera-scatter/examples/grist_crystal_live.rs:36-39, 1189-1192`, `docs/design/grist-crystal-live/receipt.json:10-24`
- **Detail:**
  - `LEGACY` allocates `2 × 131,072` `Grist` grain buffers + `2 × 131,072` `out_grains` mirrors = **`16.00 MiB`** (`262,144` grain capacity across two piles).
  - `FUSED` allocates `1 × 131,072` `Grist` grain buffer = **`4.00 MiB`** (**half** the total grain capacity!).
  - Both individual piles (`45,712` and `45,728` grains) fit inside `65,536` slots each (`131,072` pooled). At equal `131,072` total grain capacity, `LEGACY` = `8.00 MiB` (`4 MiB` grist + `4 MiB` `out_grains`) vs `FUSED` = `4.00 MiB` (**`-50.0%`**), not `-75.0%`.
  - Pooling per-material headroom into one shared buffer *is* a legitimate real-world benefit, but reporting a single `-75.0%` number without breaking out **`-50.0%` mirror elimination** vs **`-50.0%` capacity pooling** overstates the apples-to-apples savings.
- **Fix:** Add `equal_capacity_legacy_grain_bytes` (`8,388,608`) / `mirror_elimination_savings_pct: 50.0` / `pooling_savings_pct: 50.0` fields (or size `LEGACY` piles to `65,536` or `FUSED` to `262,144` in the A/B comparison).

### P1-6 — `receipt.json` lacks self-contained explanations for `null` pass timings and `17.01 dB` PSNR
- **Where:** `docs/design/grist-crystal-live/receipt.json:17, 22, 56-77`, `crates/foreplay-tessera-scatter/examples/grist_crystal_live.rs:981-983, 1134-1136, 1259-1310`
- **Detail:**
  - `draw_ms: null`, `fused_draw_ms: null`, and `grind_ms: null` appear with no explanation inside `receipt.json` itself (the reason — Metal/wgpu returning `0` ticks for render-pass `timestamp_writes` without `TIMESTAMP_QUERY_INSIDE_ENCODERS`, causing lines 981/1134 to drop `d == 0.0` — only lives in `PARKING_LOT.md` #4).
  - `psnr_db: 17.0087` appears bare with no root-cause field. Anyone reading `receipt.json` alone sees a seemingly bad PSNR without knowing it is purely caused by the intentional hash-seed switch (`idx, seed_b` in `grist_crystal_pack.wgsl:120` → persistent `me.seed, k` in `grist.wgsl:239`), which re-randomizes per-grain color/facet glints while preserving mean luminance (`lum_delta_pct = 0.064%`) and exact silhouettes.
- **Fix:** Add concise `timing_notes` and `psnr_note` fields directly to `receipt.json`.

---

## P2 Findings (Polish / Extreme-Scale / Docstrings / Sync)

### P2-1 — Wrong crate name in `grist.rs` doc comments (`mapsynth` → `matsynth`)
- **Where:** `crates/foreplay-iguazu/src/grist.rs:35, 302, 388`
- **Detail:** Docstrings refer to `mapsynth::grist_bridge::...`; the actual crate imported in `grist_crystal_live.rs:30` is `matsynth::grist_bridge`.

### P2-2 — Non-saturating `u32` addition in `scan_roots` and `deal`
- **Where:** `crates/foreplay-iguazu/shaders/grist.wgsl:160, 179`
- **Detail:** `running = running + total` wraps silently if extreme `clumps * cfg.most` ever requests `>= 2^32` chunks, allowing `min(running, s.count.z)` to under-report and `first + c` to wrap into earlier chunk slots. Use saturating add in `scan_roots` and guard `first` overflow in `deal`.

### P2-3 — 1-ULP `link` order variance avalanches through `oct_up ^ oct_vel`
- **Where:** `crates/foreplay-iguazu/shaders/grist.wgsl:58-60, 239`
- **Detail:** `link` inserts clumps with `atomicExchange` in warp order (`PARKING_LOT.md` #2). If `up` sits on a `2×16snorm` quantization boundary (`1/32767`), a 1-ULP sum shift flips `oct_up` by 1 LSB, which completely avalanches `mixed(...)` and flips that grain's color/glint/facet normal (or could flip `ceil(n_grains / 16.0)` by `±1` chunk on an exact integer multiple of 16).

### P2-4 — `Grist::new` does not validate `clumps` against `max_compute_workgroups_per_dimension`
- **Where:** `crates/foreplay-iguazu/src/grist.rs:189-197, 353`
- **Detail:** `grains` is capped by `MOST_CHUNKS = 65_535 * 4` and `max_storage_buffer_binding_size`, but `clumps` has no cap; `clumps > 65_535 * 64` (`4,194,240`) would exceed the `65,535` X-workgroup dispatch limit in `link`, `form`, and `deal`.

### P2-5 — Minor benchmark hygiene in `grist_crystal_live.rs`
- **Where:** `crates/foreplay-tessera-scatter/examples/grist_crystal_live.rs:848-1143, 1191`
- **Detail:**
  - `FUSED` runs sequentially after `LEGACY` (with PNG readback in between) and only `WARMUP_FRAMES = 2`, `TIMED_FRAMES = 10` (`pack_ms` had a 10× spike `0.3526 ms` vs `0.0348 ms` p50; `total_ms` drifted `4.42 → 3.35 ms`). Interleaving or increasing warmup/samples tightens variance.
  - `legacy_total_vram_bytes` uses the modified `Grist::vram_bytes()`, which includes the new `materials` (`384 B`) and `Settings.pack` (`+16 B`) buffers on each legacy `Grist` (`+800 B`, ~`0.005%` negligible).
  - `vram_bytes()` reports logical requested bytes, not driver-aligned/paged allocations.

### P2-6 — Upstream sync & confirmed double wet-darkening
- **Where:** `crates/foreplay-iguazu/Cargo.toml:7`, `matsynth@8b407c5/src/shaders/grist_crystal_pack.wgsl:139-141`, `grist_crystal_draw.wgsl:231`, `grist.rs:330`
- **Detail:**
  - `foreplay-iguazu/Cargo.toml` states `"Same files as github.com/xirtus/iguazu"` — upstreaming `grist.rs`/`grist.wgsl`/`lib.rs`/`tests.rs` is needed to avoid silent fork drift.
  - Confirmed upstream double wet-darkening: both `grist_crystal_pack.wgsl:139` / `grist.wgsl:251` (`1.0 - wet * wet_darken`) and `grist_crystal_draw.wgsl:231` (`mix(1.0, 0.72, wet)`) darken wet albedo. Correctly deferred in `PARKING_LOT.md` #1 (belongs in `xirtus/mapsynth` / `matsynth`).
  - Calling `grind_packed_materials` with `materials = &[]` silently emits all-black rounded spheres (`shape_bits = 0`); consider returning `Err` or documenting this fallback explicitly.
