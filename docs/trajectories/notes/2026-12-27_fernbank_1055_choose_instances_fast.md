# Trajectory Note: Fernbank #1055 (FB1) — `Choose` / `Instances` Zero-Visual-Change Fast Path

- **Date:** 2026-12-27
- **Repo / Branch:** `xirtus/Foreplay` (`gemini/fernbank-choose-instances-fast`, off `origin/master` `9c8bb68e0`)
- **File:** `crates/foreplay-showcase/src/render.rs`

## Task & Context
Fernbank 33 `[fpkit.steps]` medians (`#965#issuecomment-8113285226`, w/ `FP_GPU_TIMES=1`) showed `Choose=5.0–6.8 ms/f` and `Instances=1.5–5.8 ms/f` inside `crates/foreplay-showcase/src/render.rs`. PR `#1020` (`claude/project-thread-54uulr`) touches `:2084/:2335/:2587` (`Meet`/`Pack`/`Ground`), leaving `:2775-2975` conflict-free.

## Changes (Zero Visual Change)
1. **`sphere_cone_cos_threshold` / `sphere_in_cone`:** Replaced per-instance and per-hood `acos()`/`asin()`/`cos()` calls with the exact angle-addition identity using frame-constant `(cos_half, sin_half)` (and pre-padded `cos_half_hood`, `sin_half_hood` for `+0.001 rad`), including wrap guard for `theta + alpha >= pi` clamped to `MAX_CONE_COS = 3.1_f32.cos()`. Python f32 sweep confirmed `worst err = 1.19e-7` (1 ULP) across `fov = 10..150°`, `s in [0, 1]`, `pad in {0.0, 0.001}`.
2. **Per-chunk `hidden[0..4]` batching:** Accumulated `local_hidden = [0usize; 4]` inside `cull_item`, flushing at most 4 `AtomicUsize::fetch_add` calls once per chunk instead of 4 per in-view instance.
3. **Cached `FrameEnv` (`OnceLock`):** Eliminated 6 per-frame `std::env::var`/`var_os` syscalls (`FP_HOODS`, `FP_FALLS`, `FALLS_DRY`, `FP_FALLS_REBUILD`, `FP_TRYST_LOG`, `FP_COUNT`).
4. **Flattened `Instances` staging:** Replaced per-set `own: Vec<&_>` and second `parts.iter().map(cast_slice).collect::<Vec<_>>()` with direct slice `&culled[start..cursor]` and `parts: Vec<&[u8]>`; writes directly to `out.slice(offset..end)` when `bytes < 1 MiB` (retains parallel `copy_all` for `>= 1 MiB`).

## Verifier Gate
- Command: `CARGO_TARGET_DIR=/tmp/target-1055 CARGO_BUILD_JOBS=2 cargo test --release -p foreplay-showcase --lib render::tests`
- Result: **`passed: true`** (`3 passed; 0 failed; 0 ignored; 0 measured; 382 filtered out; finished in 0.00s`, 16m35s cold build, zero warnings introduced).
  - `render::tests::sphere_cone_threshold_matches_trig_reference ... ok`
  - `render::tests::a_mesh_nobody_has_leaves_the_card_at_once ... ok`
  - `render::tests::shadow_corners_are_the_same_triangles ... ok`
