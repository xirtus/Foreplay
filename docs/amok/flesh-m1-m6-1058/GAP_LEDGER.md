# GAP_LEDGER — `#1058` Moonshots M1–M6 (Fresh Zero-History Audit `e7ca32c2`)

| ID | Sev | Bet | Finding (Verified Evidence) | Status | Close Action |
|---|---|---|---|---|---|
| G1 | **P0** | M3 | `hanger::tests::multigrid_hangs_cleanly_with_zero_crossings` fails live `(2, 13) != (2, 0)` at `coarse_edge = 0.06 m` (`t-shirt`). | **OPEN** (Draft PR) | Test `0.045 m` + `24` steps / SDF pushout, or `#[ignore]` if keeping M3 parked. |
| G2 | **P1** | M2 | Row 0 of `moonshot_m2_cloth_bench.rs:248` / `tiny_nedo_cloth.wgsl:235` uses chest-local `ry = y - 1.29` while row 1+ uses world `y` (~`1.28 m` bogus rest edge -> contributes to `edge_stretch_p99 = 45.5` alongside synthetic weights); `tiny_nedo_cloth.wgsl:405` hardcodes `ITERS = 4u`. | **OPEN** | Unify row-0 rest coordinate + honor `cfg.iters`; re-run with `#1070` trained weights. |
| G3 | **P1** | M5 | `src/dual_pack.rs` `DualBone16` still holds the `NO-GO` `sm3` (`10`-bit quat, `4.73 mm` max) layout while `snorm16q_rel` (`0.1527 mm` max, **`GO`**) only lives as a probe in `moonshot_m5_dual16_bench.rs:123`. | **OPEN** | Promote `snorm16q_rel` into `DualBone16` (`[i16; 4]` quat + `[i16; 3]` rel pos + `u16`) and wire into `flesh_gpu.rs`. |
| G4 | **P1** | M4 | `flesh_lod.rs:372` returns frozen world `&cache.last_out` when `step_this_frame = false` (bench checks `last_disp`); moving sleeping people (`0.02 m/s`) freeze in world space unless callers apply `last_disp` to current `skin`. | **OPEN** | Return `last_disp` (or add `skin + last_disp` inside `step_modal_lod`) with a moving-sleeper test. |
| G5 | **P1** | M1/M6 | `flesh_pull.wgsl` (`pull_wall_p99_ms = 15.188`, `pull_draw_ts_ms = null`, synthetic masks) & `muscles_gpu.wgsl` (`read_at_equilibrium_included: false`) are standalone examples; RTX 3070 unmeasured. | **OPEN** | Wire M1 + M6 into `flesh_gpu.rs` / `foreplay-render`, port `MuscleRig::read_at`, benchmark on x17 (`#958`). |
| G6 | **P2** | M1 | `moonshot_m1_pull_bench.rs:821-822` emits 2 `Mat4::look_at_rh`/`perspective_rh` deprecation warnings. | **OPEN** | Switch to `glam::camera::rh` helpers when integrating M1. |

**Passing checks:** `#![forbid(unsafe_code)]`, `MPL-2.0` headers on all new files, zero `GPL-3.0` deps in `Cargo.toml`, and every `GO`/`NO-GO` verdict matches raw JSON verbatim.
