# Frontier Reasoning & Verified Trajectory — AMOK Wave 6 (`ZERO_GAP_SIGNOFF` + `review.html`)

- **Date:** 2026-12-24
- **Repo:** `/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine`
- **Branch:** `super-persona-wip-2026-12-21`

## 1. Task & Context
Run `/amok` to close all 4 Gate 3 P2s, fix the washed-out `fernbank_island` PNG captures, measure real `--release` `1920x1080` Apple M5 Metal proving-ground performance, pass a fresh zero-shared-history `GAP_AUDITOR`, and ship a standalone `docs/amok/rays-house/review.html`.

## 2. Step-by-Step Reasoning (`reasoning_summary`)
- **S1 (`backend.rs`):** Found that checking only `depth >= 60` could still overflow `traverse_tlas_bvh2`'s `[0u32; 64]` stack at `N = 128` (`60 + ceil(log2(68)) = 67 > 64`). Switched to remaining-budget median splitting (`max_child_len = 2^(remaining_depth - 1)`) guaranteeing `sp <= 62 < 64` for all `N <= 2^60`.
- **S2 (`pathtracing_turbo.rs`):** Fixed `light_cdf[mid] <= u_lgt` binary search and dropped redundant CPU `apply_firefly_guard_buffer` after GPU soft rational roll-off.
- **S3 (`gpu_visbuf_3dgs_sr.rs`):** Added `debug_assert!(buf.size() >= (rw as u64) * (rh as u64) * 8)`.
- **S4 (`rt_proving_ground.rs`):** Root-caused washed-out captures to **double gamma** in both PNG paths (linear `0.18` lifted to `0.733/0.830`). Added single-gamma AgX Punchy `tonemap_hdr_to_display_srgb` strictly for PNG display output while keeping linear HDR buffers and M1–M3 gates untouched.

## 3. Exact Actions & Observations
- `cargo test --release --offline -p foreplay-render --lib -- rays_house::backend rays_house::pathtracing_turbo --nocapture` (`task-886`): **`20 passed; 0 failed`** (`1.01s`).
- `cargo run --release --offline -p foreplay-player --bin fernbank_island -- --rt-verify --rt-capture docs/amok/rays-house/assets/captures` (`task-886`): **`all_passed=true | M1=true M2=true M3=true`** (`192x128`: `6,560.7 ms`; `1920x1080`: `20,341.5 ms` vs `745,780.5 ms` dev = **`36.7x`** faster; Station 3 `plunge_pool_caustics` `0.37 ms` total RT+GI+Denoise; `M2d` `peak_delta=0.001`).
- Fresh `GAP_AUDITOR` (`aea06356`): **`ZERO_GAP_SIGNOFF`** (`0` P0, `0` P1, `0` new `unsafe`, `0` `todo!()`, `0` `#[allow(dead_code)]`).
- Built standalone `docs/amok/rays-house/review.html` referencing real captured PNGs in `./assets/captures/m3/`.

## 4. Verifier Gate (`verifier`)
- `--release` Metal tests (`task-886`): **`passed: true` (`20/20`)**
- `--release` `fernbank_island --rt-verify`: **`passed: true` (`all_passed=true | M1=true M2=true M3=true` at `192x128` & `1920x1080`)**
- Fresh `GAP_AUDITOR` (`aea06356`): **`ZERO_GAP_SIGNOFF`**
