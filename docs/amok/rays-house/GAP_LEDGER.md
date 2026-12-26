# Gap Ledger — `rays-house-live-wire-multires` (`0` open P0 / `0` open P1)

Audited by fresh zero-shared-history `GAP_AUDITOR` #1 (`79324953` → `P0=4, P1=8, P2=7`) and re-verified by fresh `GAP_AUDITOR` #2 (`ceade936` → **`VERDICT: ZERO_GAP_SIGNOFF`**).

| ID | Sev | Seam | Closure | Status |
|---|---|---|---|---|
| G1 | P0 | `backend.rs` decoy unread `morton_buf` + `raw_tris.clone()` | Removed throwaway dispatch (`gpu_morton_dispatched=false`); borrowed `&snap.raw_tris` lazily | **CLOSED** (`F3`) |
| G2 | P0 | `sms_caustics.rs` unchecked WGSL `triangles[left_or_first + i]` | Added overflow-safe `arrayLength(&triangles)` / `arrayLength(&bvh_nodes)` guards | **CLOSED** (`F3`) |
| G3 | P0 | `soma_jepa_causal.rs` WGSL raw `normalize()` NaN | Added `safe_normalize(v, fallback)` (`dot > 1e-12`) | **CLOSED** (`F1`) |
| G4 | P0 | `soma_jepa_causal.rs` + `sms_caustics.rs` swallowed `map_async` / unchecked `device()` | Fallible `try_run_steps` & `dispatch_gpu` returning `Result` with checked `mpsc`/`poll`/`get_mapped_range` | **CLOSED** (`F1`, `F3`) |
| G5 | P1 | `soma_jepa_causal.rs` lone `ISLAND` | Wired `MultiResHoloGrid16K` + `WelfordSurpriseGate` live into `RayPipeline`; strict gate exit `0` | **CLOSED** (`F2`) |
| G6 | P1 | `MultiResHoloGrid16K` CPU-only | Added `WGSL_MULTI_RES_HOLO_GRID_QUERY` (`16 KiB` `var<workgroup>`) + Metal parity (`max_err=0.000000`) | **CLOSED** (`F1`) |
| G7 | P1 | `pipeline.rs` discarded `ensure_bind_group` + `64 B` panic | Added `required_table_bytes()`, dynamic resize, cached `ht_cached_bg`, `12`-slot test | **CLOSED** (`F2`) |
| G8 | P1 | `sms_caustics.rs` per-dispatch allocs + missing CPU BVH parity | Added `SmsBufferCache` (`rebuilds=1`), `solve_sms_caustic_pixel_with_bvh`, opaque-occluder Metal test | **CLOSED** (`F3`) |
| G9 | P1 | `soma_jepa_causal.rs` dropped sample weights `sw[i]` | Applied `sw[i]` consistently across `room_tint`, `c_vis`, ridge update, and RMSE + test | **CLOSED** (`F1`) |
| G10 | P1 | `soma_jepa_rayshouse_colab_bench.py` protocol gaps | Fixed split docstring, `inf_speedup_e2e`, 3-way Welford split, full `fold_ms`, `E_sv` + SLERP checks | **CLOSED** (`F1`) |
| G11 | P1 | `gpu_hploc.rs` per-call `create_bind_group()` | Added `create_morton_bind_group`/`create_cluster_bind_group` taking caller-cached `&BindGroup` | **CLOSED** (`F3`) |
| G12 | P1 | `tessera/causal_pages.rs` 3 `dead_code` warnings | Re-exported in `tessera.rs` (`0` warnings) | **CLOSED** (`S4`) |
| G13 | P2 | `Welford` non-finite, `Hopfield` Vec alloc, `nullspace_sleep_fold` GS, OBB/normal matrix, SMS math cancel, wiring script regex | All fixed cleanly across `F1`–`F4` | **CLOSED** (`F1`–`F4`) |
