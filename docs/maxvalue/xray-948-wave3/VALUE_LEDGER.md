# MaxValue Portfolio Ledger — `xray-948-wave3` (`2026-12-29`)

- **Base:** Fresh `origin/master` @ `25bda5520` (`PR #1180`, `#1214`, `#1220` merged)
- **Branch:** `gemini/xray-948-wave3-amok` (`#948` claimed)
- **EV Threshold:** `EV >= 10` (`EV = (User_Impact * Ecosystem_Unlock * Ship_Probability) / Critical_Path_Cost`)
- **Collision Radar:** **`0` overlaps** with all active open PRs & 11 new `master` commits; `0` `Cargo.toml` / `Cargo.lock` / `foreplay-render/src/lib.rs` / `foreplay-showcase/src/render.rs` edits.
- **Final Fresh `GAP_AUDITOR` Verdict:** **`SHIP (0 P0 / 0 P1)`**

## Ranked Portfolio Table

| Rank | Slice / Target | Route | Impact | Unlock | Prob | Cost | **EV** | Status | Verified Outcome |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **`#948` W1:** RaysHouse `15-31 -> 1` ComputePass + `4-6 -> 1` Submit fusion, debug-only `push_error_scope`, parallel Haar/Sun NRC (`1x1x1 -> 0`), zero-alloc `sync_scene` | `moonshot` + `amok` | 5.0 | 5.0 | 4.5 | 2.0 | **56.25** | **`SHIPPED`** | `begin_compute_pass -24`, `queue_submit -4`, `dispatch_1x1x1 2 -> 0`, `rays_house_pass_fusion` 4/4 + `haar_nrc` 2/2 PASS |
| 2 | **`#948` W2:** Wire dead `FrameUploadArena` -> `GpuStagingRing` in `foreplay-render` + Kintsugi `GroundDeformField` O(1) recovery & partial-row upload (`#1055` G7) + `persona_hair_gpu` 3x Vec clone kill | `kintsugi` + `amok` | 5.0 | 5.0 | 4.5 | 2.0 | **56.25** | **`SHIPPED`** | 23 `UnifiedSceneRenderer` uploads -> 1 flush, O(1) ground recovery (`0` uploads), `<= 32 KiB`/footprint (`16x`), `staging_ring_and_ground` 3/3 + `mst` 5/5 PASS |
| 3 | **`#948` W5:** Isolate `foreplay-crumple` live physics onto dedicated bounded `live_pool`/`cook_pool` + fix `foreplay-showcase/src/show.rs` `ReadbackPool::release` resize race | `kintsugi` | 4.0 | 4.0 | 5.0 | 1.5 | **53.33** | **`SHIPPED`** | `foreplay-crumple` 18/18 + isolated saturation test (`0.04s`) PASS, bit-exact `to_bits()` parity; `show::tests` 4/4 PASS |
| 4 | **`#948` W3 + 150%:** Migrate all 4 production `foreplay-sim` `Schedule::run` worlds (`FluidEcs`, `EngineEcs`, `SimWorld`, `HyperDemo`) to `CachedSystemRunner` + hoisted `check_change_ticks()` | `kintsugi` + `amok` | 4.5 | 5.0 | 4.5 | 2.0 | **50.63** | **`SHIPPED`** | `170/170` PASS, bit-exact digests; `HyperDemo` **`1.83x`**, `EngineEcs` **`1.56x`**, `FluidEcs` **`1.29x`** vs `Schedule` |
| 5 | **`#948` W4:** Zero-copy `TesseraVisBufGpuDriven` + frame-0 zero-copy `TesseraVisBuf` + `(Instance, Device)` guards + `main.rs` capture gate + persistent fallback staging + `source_intake` clone kill | `kintsugi` + `amok` | 4.5 | 4.5 | 4.5 | 2.0 | **45.56** | **`SHIPPED`** | `0` CPU readbacks on both modes, `>10k` non-dark px, `tessera_eframe_host` 2/2 + `viewport_3d` 5/5 + `source_intake` 1/1 + `--bin` check PASS |
| 6 | `#1058`/`#1070` Wave 6 (`100p < 16.67 ms` cloth-LOD + f16) | `moonshot` | 5.0 | 4.5 | 4.0 | 3.5 | 25.71 | `QUEUED` | Unblocked now that `#1220` merged (`8829533fd`), awaits `#1215` |
| 7 | `#1001` Real Nature rebase + fixes | `kintsugi` | 4.5 | 4.0 | 3.0 | 3.5 | 15.43 | `DEFERRED` | Conflicts with open `#1215`/`#1184`/`#1071` |
| 8 | `#976`/`#987`/`#1061` SexOS / x17 RTX | `kintsugi` | 4.0 | 4.0 | 2.0 | 3.0 | 10.67 | `TRUE_LONG_POLE` | Blocked on x17 hardware (`#958`) |
