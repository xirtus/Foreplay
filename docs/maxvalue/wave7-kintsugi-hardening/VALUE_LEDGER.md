# MaxValue Portfolio Ledger — Wave 7 (`wave7-kintsugi-hardening`)

> **EV Formula:** `EV = (User_Impact × Ecosystem_Unlock × Ship_Probability) / Critical_Path_Cost` (`EV >= 10` threshold; zero busywork).
> **Base:** `origin/master` @ `5150216c3` (rebased cleanly onto latest `origin/master` at PR creation).
> **Open-PR Collision Radar:** `0 / 16` overlapping files (strictly avoided `#1228`, `#1227`, `#1215`, `#1191`, `#1190`, `#1186`, `#1184`, `#1140`, `#1079`, `#1071`, `#1001`, `#724`, `#20`, `#19`, `#18`, `#16`).
> **Fresh Zero-History `GAP_AUDITOR`:** **`VERDICT: SHIP` (`0 P0 / 0 P1 / 8 P2` non-blocking)**.

## Shipped Wave 7 Slices (All Verified, `82 / 82` Targeted Tests PASS)

| Slice | Target & Exact Scope | Gap Class | EV | Skill | Verification | Status |
|---|---|---|---:|---|---|---|
| **S1** | `.github/workflows/pr-ci.yml`: add `foreplay-harness`, `foreplay-verifier`, `foreplay-polyamour`, `foreplay-terrain` to `is_serial_crate()` (fixes live Mesa lavapipe SIGSEGV hit on PR `#1227` Shard 13/20) | `REALITY` (P0 CI flake) | `77.0` | `kintsugi` | Audited by `GAP_AUDITOR` | **PASS** |
| **S2** | `foreplay-physics` + `foreplay-core` + `foreplay-polyamour/src/sculpt_rig.rs`: replaced 8 `while`-loop `wrap_angle` infinite CPU hangs with O(1) finite-guarded `rem_euclid`, 5 `sort_by(partial_cmp)` panic / `driftsort` sites with `f32::total_cmp`, and fixed `HotswapPhysicsBridge3D::sync_rapier_to_world_state` (`is_body_grounded`, stale-body pruning, poison recovery) | `REALITY` (P0 hang/panic) | `100.0` | `kintsugi` | `foreplay-core` `6/6`, `foreplay-physics` `8/8`, `foreplay-polyamour` `2/2` | **PASS** |
| **S3** | `foreplay-audio` (`island_soundscape.rs`, `effects.rs`): eliminated RT-audio heap allocations via fixed `RENDER_CHUNK_FRAMES = 1024` loop & `MAX_SPECTRUM_BAND_SCRATCH = 2049` prealloc | `PERF_FLOOR` / `REALITY` | `60.0` | `kintsugi` | `foreplay-audio` `8/8` | **PASS** |
| **S4** | `foreplay-net` (`repgraph_netprediction.rs`, `udp_transport.rs`): deterministic `BTreeMap`/`BTreeSet` + reusable scratch gather + O(1) swap-remove index tracking; `MAX_PENDING_CHALLENGES = 4096` SYN-flood cap | `PERF_FLOOR` / `REALITY` | `51.2` | `kintsugi` | `foreplay-net` `19/19` | **PASS** |
| **S5** | `foreplay-flora` (`draw.wgsl`, `splat.wgsl`, `render.rs`, `env.rs`, `dynamics.rs`) + `foreplay-wetness` (`beads.rs`, `map.rs`): fixed double-wet bark darkening (`0.319 -> 0.58`), `splat.wgsl` `u32::MAX` underflows, `env::MPS` wind conversion, `causal_env.wetness` routing, stale bead hash after `place()`/`merge()`, `O(1)` `wide_flag`, and single `covered()` cache | `REALITY` / `PERF_FLOOR` | `26.6` | `kintsugi` | `foreplay-flora` `10/10`, `foreplay-wetness` `18/18` (`1` ignored timing) | **PASS** |
| **S6** | `foreplay-ai/src/flock.rs` + `foreplay-gdext/src/host.rs`: flat counting-sort CSR spatial hash grid + reusable scratch buffers in `flock::step()`; process-global `AtomicUsize` `NEXT_LIBRARY_KEY` + isolated `Drop` in `GdExtensionHost` | `PERF_FLOOR` / `REALITY` | `27.0` | `kintsugi` | `foreplay-ai` `5/5`, `foreplay-gdext` `1/1` | **PASS** |
| **S7** | `foreplay-eris/src/society/culture_field.rs` (`+ mod.rs`, `tests/culture_media_parity.rs`): 64-byte cache-line `SplitCultureField` preserving per-kind negative backlash slopes (`r >= 0.9999`, `100%` sign agree, keeping 32 B `DualCultureField` C-ABI v3 untouched) | `PARITY` / `MAX_POTENTIAL` | `48.0` | `moonshot` | `foreplay-eris` `culture_media_parity` `5/5` | **PASS** |

## Deferred / Next-Wave Candidates
- `foreplay-people` Wave 7 (`f16` `h_buf`/`tmp_w`/`tmp_w2`, `pose_capsules_gpu`, `cloth_grad` fusion, x17 RTX 3070 `#958`): **UNBLOCKED now that PR `#1228` merged** (code items ready; x17 awaits `#958`).
- `foreplay-fauna/src/fur.rs` + `foreplay-showcase/src/shaders/scene.wgsl` wet-fur wiring (`EV 25.2`): partially unblocked (`#1227` merged; check `#1215` before editing `foreplay-showcase`).
- `foreplay-export/src/bundle.rs` dummy stub executables (`EV 13.3`): clean Wave 8 candidate.
- `foreplay-net/src/udp_transport.rs` per-IP challenge quota / stateless cookie (Audit P2 #1).
- `foreplay-rushes/src/measure.rs:422`, `foreplay-flora/src/grass.rs`, `foreplay-rive`, `foreplay-fauna/{dolphin,salmon,whale,wound}.rs`: wait on open PR `#1001`.
