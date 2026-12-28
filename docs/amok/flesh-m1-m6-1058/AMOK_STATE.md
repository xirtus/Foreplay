# AMOK_STATE — `#1058` Moonshots M1–M6 Full Falsification Suite

| Bet | Status / Verdict | Measured Key Metric (`Apple M5 Metal`, `--release`) | Artifact / Code |
|---|---|---|---|
| **M1** Pull-Pipeline VS Flesh | **GO** | `pull_compute_ts = 0.052 ms` (`26.3×` vs push `1.370 ms`), **`28.75 MB` VRAM saved**, wall `2.472 → 1.707 ms`, `33,562 == 33,562` pixels | `shaders/flesh_pull.wgsl`, `examples/moonshot_m1_pull_bench.rs` |
| **M2** Workgroup `tinyNeDO` Cloth | **NO-GO** (4 iters M5) | `TS p50 = 2.586 ms` (`0.647 ms/iter`), `0` NaN, `0.0000 mm` capsule pen, `12,512 B` shared mem (`synthetic_weights_perf_probe: true`, `edge_stretch_p99 = 45.5`) | `shaders/tiny_nedo_cloth.wgsl`, `examples/moonshot_m2_cloth_bench.rs` |
| **M3** 2-Level Multi-Grid `Hanger` | **NO-GO** (`0.06 m`) | `5.40–5.66×` faster (`6,601 → 1,221 ms`, `10,126 → 1,788 ms`), `re-dye = 1.4 ms`, **`13` crossings** on `t-shirt` | `src/hanger.rs`, `examples/moonshot_m3_hanger_bench.rs` |
| **M4** Sleep/LOD `60 Hz` Crowd | **GO** | **`2.98×` faster** (`2,215.4 → 744.3 ms`), `5.0×` fewer sub-ticks (`23,600 → 4,720`), `near_max_err = 0.0000 mm`, `far_p99 = 0.039 mm` | `src/flesh_lod.rs`, `examples/moonshot_m4_sleep_bench.rs` |
| **M5** `16 B/bone` `DualBone16` | **GO** (`snorm16q_rel` probe) | `356,400 B` (**`85.96×`** smaller vs `30.6 MB`, `1.99×` vs `32 B`); `sm3` `4.73 mm` (`NO-GO`) → `snorm16q_rel` **`0.1527 mm` max / `0.0602 mm` rms** (`GO`) | `src/dual_pack.rs`, `examples/moonshot_m5_dual16_bench.rs` |
| **M6** GPU `MovingMuscles` | **GO** | **`TS p50 = 0.0202 ms` (`20.2 µs`!)** / `p99 = 0.0233 ms` (`19,200` strands), `effort_max_err = 0.000000`, `thick_max_err = 0.000000` (temporal filter vs CPU `read_at`) | `shaders/muscles_gpu.wgsl`, `examples/moonshot_m6_muscles_bench.rs` |

Stacked on `PR #1165` (`gemini/flesh-gpu-resident-1058` @ `ea4e4d54`). Unit tests: `11/12` passed (`dual_pack` `4/4`, `flesh_lod` `4/4`, `flesh_gpu` `1/1`, `hanger` `2/3` — `multigrid_hangs_cleanly_with_zero_crossings` honestly exposes M3's `13` crossings at `0.06 m`).
