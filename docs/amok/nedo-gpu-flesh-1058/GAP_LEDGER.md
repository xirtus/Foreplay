# Zero-Gap Audit Ledger — `nedo-gpu-flesh-1058` (`#1070` + `#1058` Wave 5)

- **Audit Scope:** Branch `gemini/nedo-gpu-flesh-1058` (stacked on `PR #1180`)
- **Final Fresh Zero-History `GAP_AUDITOR` Verdict:** **`SHIP (0 P0 / 0 P1 / 8 P2)`**
  - `REALITY`: `0 P0 / 0 P1 / 4 P2` (2 pre-ship polish items + 2 defensive guards also closed right after audit!)
  - `PARITY`: `0 P0 / 0 P1 / 1 P2`
  - `PERF_FLOOR`: `0 P0 / 0 P1 / 2 P2`
  - `MAX_POTENTIAL`: `0 P0 / 0 P1 / 1 P2`

## Closed Cracks (All P0 / P1 + Kintsugi 150% Fixes Verified Live)

| ID | Class | Sev | Gap / Crack Found | Golden Kintsugi Fix | Verification Proof | Status |
|---|---|---|---|---|---|---|
| **G1** | `REALITY` | `P1` | `NedoNetGpu::new` did not validate `total_comps <= 65_535` WebGPU dispatch bound | Added upfront `Err` validation (`total_comps > 65_535`) in `nedo_gpu.rs` | `tests/nedo_v2_gpu.rs` (`2/2 PASS`) | **CLOSED** |
| **G2** | `REALITY` | `P1` | `nedo_v2.wgsl` eager `1.0 / peak` inside `select()` risked Inf/NaN when `peak == 0.0` | Replaced with `1.0 / max(peak, F32_TINY)` | `tests/nedo_v2_gpu.rs` (`moves=0.00000000`, `all_finite=true`) | **CLOSED** |
| **G3** | `REALITY` | `P1` | `flesh_resident.wgsl` clamped `dt_accum` at `0.25`, causing false `far_cut` skips on long-sleeping movers | Raised `dt_accum` clamp to `1.0e6` so sleeping movers wake cleanly | `tests/flesh_resident_gpu.rs` (`2/2 PASS`) | **CLOSED** |
| **G4** | `REALITY` | `P1` | `flesh_resident.wgsl` left `st.trail` frozen mid-bounce when `!run_hang_h` | Explicitly zeroed `st.trail = vec4<f32>(0.0)` when `run_hang` is off | `tests/flesh_resident_gpu.rs` (`2/2 PASS`) | **CLOSED** |
| **G5** | `REALITY` | `P1` | `flesh_resident.wgsl` eager `pow(0.0, ...)` hazard in hang damping | Clamped base `pow(max(one_minus_even, 1e-7), eff_dt / TICK)` | `tests/flesh_resident_gpu.rs` + `flesh_100p_bench` | **CLOSED** |
| **G6** | `REALITY` | `P1` | `muscles_read_gpu.wgsl` eager `select()` div-by-zero in Hill `pace` at `spd == -0.25` | Replaced `select()` with explicit `if (spd > 0.0) ... else ...` + `max(st_info.belly, 1e-4)` | `tests/muscles_gpu.rs` (`2/2 PASS`) | **CLOSED** |
| **G7** | `PARITY` + `PERF_FLOOR` | `P1` | v1 `MovingMusclesBatchGpu` (`BoneQT` + `unorm16` + 124 barriers) hit `stretch_max_err = 0.054673` & `2.661 ms` (`NO-GO`) | Root-caused to discontinuous `Strand::taut` (`1.6x` over-relaxation) amplifying quantization + spilled local array; switched to exact `f32` `BoneAffine` (`48 B`) + exact `f32` `StrandNodeGpu` weights + pure-register `l0..l13` + bit-exact `taut` early-out + `11`-barrier reduction | `m6_muscles.json`: **`0.9964 ms` TS (`48.74x` vs CPU)**, **`stretch=0.005170` (`10.6x` tighter)**, **`effort=0.001378` (`13.0x`)**, **`thick=0.006051` (`10.2x`)**, **`verdict="GO"`** | **CLOSED** |
| **G8** | `PERF_FLOOR` | `P1` | v1 `NedoNetGpu` scalar `BM=64,BN=32,BK=32` GEMM took `113.995 ms` (`100p` fwd) / `451.988 ms` (`100p` 4-round step) | Upgraded to full `vec4<f32>` `BM=64,BN=64,BK=16` (`8,192 B` SRAM, 2 `vec4` loads/thread, 16 outputs/thread) + `vec4` LayerNorm/GraphMean/Dir1 + `+8 B` weight padding | `nedo_v2_gpu.json`: **`20.084 ms` TS (`5.68x` leap, `51.9x` vs CPU NEON)**, **`81.975 ms` 4-round step (`5.51x`)**, **`moves=0.00000000`**, **`grad_rel_err=1.2e-7`** | **CLOSED** |
| **G9** | `PARITY` | `P1` | Prior M3 `0.060 m` `Hanger::hang_multigrid` suffered `13` `t-shirt` crossings (`NO-GO`) | Root-caused to `DOWN_COARSE=16` armpit squeeze speed; promoted Pareto winner (`0.060 m / 600 Hz / down=20 / still=3..6 / refine=3`) + `down_cache` + KE early-out + un-`#[ignore]`d test | `18/18` sweep points **`0/0` crossings**; `7.81x-8.03x` first / `6.32x-7.98x` swap (`779.8 ms` quiet, `1,171.3 ms` contended); `14/14` lib tests PASS | **CLOSED** |
| **G10** | `REALITY` | `P2` | Hardcoded local username path in `tests/nedo_v2_gpu.rs` & `examples/nedo_v2_gpu_bench.rs`, stale `0.046 m / 660 Hz` comments in `hanger.rs`, empty `mats` guard in `posed_anatomy_capsules`, and `(0.045..0.060)` target edge guard in `MultigridTuning::for_target` | Replaced with `NEDO_WEIGHTS_PATH` env + `CARGO_MANIFEST_DIR`-relative lookup, updated comments, added guards + `black_box` in CPU loop | Post-edit incremental `cargo test` PASS (0 warnings) | **CLOSED** |

## WGSL Portability & Safety Floor (`wgpu::Limits::default()`, `#![forbid(unsafe_code)]`)

| Shader | Entry Points | Storage Bufs (`<= 8`) | Workgroup SRAM (`<= 16,384 B`) | Barriers | Portability |
|---|---|---|---|---|---|
| `shaders/nedo_v2.wgsl` | 16 | **7 / 8** | **8,192 B** | Uniform everywhere | No `f16`, no `ptr<storage>`, 100% portable WGSL |
| `shaders/flesh_resident.wgsl` | 3 | **8 / 8** | **4,608 B** | Uniform everywhere | No `f16`, no `ptr<storage>`, 100% portable WGSL |
| `shaders/muscles_read_gpu.wgsl` | 2 | **8 / 8** (P1), **4 / 8** (P2) | **10,768 B** | 11 top-level uniform | No `f16`, no `ptr<storage>`, 100% portable WGSL |
