# Zero-Gap Audit Ledger — `xray-948-wave3` (`#948` Wave 3: Make Frames Cheaper)

- **Branch:** `gemini/xray-948-wave3-amok` (`origin/master` @ `25bda5520`, 0 overlaps with all open PRs & 11 recent `master` commits)
- **Final Fresh Zero-History `GAP_AUDITOR` Verdict:** **`SHIP (0 P0 / 0 P1 / 6 P2)`**
  - `REALITY`: `0 P0 / 0 P1 / 3 P2`
  - `PARITY`: `0 P0 / 0 P1 / 1 P2`
  - `PERF_FLOOR`: `0 P0 / 0 P1 / 1 P2`
  - `MAX_POTENTIAL`: `0 P0 / 0 P1 / 1 P2`
- **Unified `--release --locked` Test Receipt:** **`215 / 215` PASS (`0` failed)** across `foreplay-crumple` (19/19), `foreplay-sim` (170/170), `foreplay-render` (14/14), `foreplay-editor` (8/8 + `--bin`/`--example` check), and `foreplay-showcase` (4/4 `show::tests`).

## Closed Cracks (All P0 / P1 / P2 Static Findings + 150% Kintsugi Sweep Verified Live)

| ID | Class | Sev | Gap / Crack Found | Golden Kintsugi Fix | Verification Proof | Status |
|---|---|---|---|---|---|---|
| **G1** | `REALITY` | `P0` | `foreplay-editor/src/main.rs:410,645-672,1021-1025` still gated `TesseraVisBufGpuDriven` capture readiness on `tessera_gpu_driven_view_tex.is_some()` (permanently `false` under zero-copy native present -> live capture hang) | Added `gpu_driven_native_present_tex_set` + registrations/releases/error to `WindowHostSnapshot`, updated `capture_ready` to require native present + `draw_only_frames` on same-device hosts (CPU fallback otherwise), updated `zero_copy_verified` & receipt metadata | `cargo check --release -p foreplay-editor --bin foreplay-editor --example tessera_eframe_host_capture` + `tessera_eframe_host::tests` (2/2 PASS) | **CLOSED** |
| **G2** | `REALITY` | `P1` | `rays_house/haar_nrc.rs:869-898` `cs_hash_update` dispatched `16` WGs doing non-atomic read-modify-writes to coarse cascade `hash_cells` (WGSL §13.3 data race) | Replaced with strictly race-free **4x16 cascade/bucket-sharded** `@workgroup_size(16, 1, 1)` dispatched `(4, 1, 1)` (`lvl = wg_id.x`, `shard = lid.x`, `(c & 15u) == shard` ascending sample loop), matching `sun_nrc.rs` (`5/8` SB, `13,596 B` SRAM) | `tests/rays_house_pass_fusion.rs` (4/4 PASS) + `rays_house::haar_nrc::tests` (2/2 PASS) | **CLOSED** |
| **G3** | `REALITY` | `P1` | `gpu_scratch.rs:1718-1740` `GpuStagingRing` had a same-key stale-overwrite ordering hazard when an overflow fallback wrote directly via `queue.write_buffer` while an earlier staged copy for the same key remained in `pending_copies` | Added `self.pending_copies.retain(|c| c.dst_key != key)` in both overflow-fallback and full-overwrite staged branches + added GPU readback regression test in `staging_ring_and_ground.rs` | `tests/staging_ring_and_ground.rs` (3/3 PASS) | **CLOSED** |
| **G4** | `REALITY` | `P1` | `foreplay-crumple` `live_pool_isolates_from_saturated_global_rayon_pool` blocked process-wide global Rayon threads inside `--lib` alongside 19 concurrent Rayon-using unit tests | Moved saturation test into isolated integration binary `crates/foreplay-crumple/tests/live_pool_isolation.rs` with RAII `ReleaseGuard` + `5s` failsafe timeout | `foreplay-crumple --lib` (18/18 PASS) + `--test live_pool_isolation` (1/1 PASS in `0.04s`) | **CLOSED** |
| **G5** | `REALITY` | `P2` | `rays_house/pipeline.rs:5192-5250` could leak an `InstanceId` in `GpuSceneContract` if two `draw_items` shared a duplicate `stable_instance_id` | Checked `scratch_desired_instances.insert(stable_key, inst_id)` return value on both existing & new branches and removed any overwritten `prev_id != inst_id` | Final fresh `GAP_AUDITOR` verified (`pipeline.rs:5244-5263`) | **CLOSED** |
| **G6** | `REALITY` | `P2` | `mst_ground_system.rs:393-405,456-460` `stamp_footprint` skipped marking `dirty`/`active_cells` when height was already clamped at `-0.35 m` even though compaction/wetness/age changed | Added `touched = true` inside `if r < radius` and guarded dirty/active/row-band expansion with `total_displaced > 0.0 || touched` | `mst_ground_system::tests` (5/5 PASS) + `staging_ring_and_ground` (3/3 PASS) | **CLOSED** |
| **G7** | `PERF_FLOOR` | `P1` | Initial Wave 1 `foreplay-sim` migration called `World::check_change_ticks()` on every tick, holding `FluidEcsWorld` (`0.94x`) and `HyperDemoWorld` (`0.91x`) behind `Schedule` | Hoisted `check_change_ticks()` to `(next_tick & 0xFFFF) == 0` (65,536-tick cadence: `< 0.4%` of Bevy `0.20.1`'s `518.4M` `CHECK_TICK_THRESHOLD`) while keeping `increment_change_tick()` every tick | `direct_schedule_parity` (6/6 PASS): `HyperDemoWorld` **`0.91x -> 1.83x`**, `EngineEcsWorld` **`1.23x -> 1.56x`**, `FluidEcsWorld` **`0.94x -> 1.29x`**, `170/170` `foreplay-sim` PASS | **CLOSED** |

## Frame-Call X-Ray v2 Workspace Delta (`scripts/frame_call_xray_v2.py`)

| Metric | Before (`45690060d`) | After (Wave 3) | Delta | Notes |
|---|---:|---:|---:|---|
| `begin_compute_pass` (live / hot) | `293 / 224` | **`269 / 202`** | **`-24` (`-22` hot)** | RaysHouse collapsed from `15-31` passes to **`1` `ComputePass`** (`2x` Metal CB split cut) |
| `queue_submit` (live / hot) | `468 / 207` | **`464 / 207`** | **`-4`** | RaysHouse collapsed from `4-6` submits to **`1` `queue.submit`** |
| `rayshouse_dispatch_1x1x1` | `2` | **`0`** | **`-2` (100% gone)** | Both `haar_nrc` (`cs_grad_accum`+`4x16` `cs_hash_update`+`cs_sgd_pack`) & `sun_nrc` (`4x16` `cs_hash_deposit`) parallelized |
| `push_error_scope` (live / hot) | `103 / 19` | **`101 / 17`** | **`-2` hot** | All 3 unconditional per-frame RaysHouse scopes collapsed to 1 `#[cfg(debug_assertions)]` scope (`0` release) |
| `pollster_block_on` (live / hot) | `247 / 26` | **`245 / 24`** | **`-2` hot** | Eliminated release per-frame `block_on(scope.pop())` stalls |
| `egui_nodes_clone` (live / hot) | `9 / 2` | **`7 / 1`** | **`-2` (`foreplay-render` -> `0`)** | Killed 3 hot-loop `Vec::clone()`s in `persona_hair_gpu.rs` + `asset.nodes.clone()` in `source_intake.rs` |
