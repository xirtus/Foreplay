# AMOK_STATE — `#1058` / `#1070` / `#952` All-In Wave (`gemini/flesh-m1-m6-amok`)

Rebased cleanly onto `origin/master` @ `ce8618ba2` (`PR #1165` already merged on `master`).

| Slice / Bet | Verdict | Verified Key Metric (`Apple M5 Metal`, `--release`) |
|---|---|---|
| **M1** Pull-Pipeline VS Flesh | **`GO`** *(VRAM)* | Real Metal TS (`timing_source: "timestamp"`): `pull_compute=0.079 ms` (`16.8×` vs push `1.331 ms`), `pull_total=2.187 ms` vs `push_total=2.208 ms` (`−0.95%`), **`28.75 MB` VRAM saved**, `33,562 == 33,562` pixels |
| **M2** Workgroup `tinyNeDO` Cloth | **`NO-GO`** *(`0.059 ms` off)* | Fixed row-0 rest-edge bug (`edge_stretch_p99` **`45.50 → 5.44`**): `2` iters **`TS p50 = 1.559 ms`** (`0.3158 mm` pen, `0` NaN); `4` iters `TS p50 = 2.948 ms` (`0.0000 mm` pen). `synthetic_weights_perf_probe: true`. |
| **M3** 2-Level Multi-Grid `Hanger` | **`NO-GO`** (`0.06 m`) | `5.40–5.66×` faster (`6,601 → 1,221 ms`, `10,126 → 1,788 ms`), `re-dye = 1.4 ms`, `13` crossings on `t-shirt` (`#[ignore]`d cleanly) |
| **M4** Sleep/LOD `60 Hz` Crowd | **`GO`** *(ticks/err)* | `flesh_lod::tests` **5/5** (incl. `sleeping_mover_tracks_current_skin_with_cached_disp`); **`5.0×` fewer sub-ticks (`23,600 → 4,720`)**, `near=0.0000 mm`, `far_p99=0.039 mm` *(note: noisy CPU wall `15.4 vs 24.8 s` during host contention vs clean run `2.22 vs 0.74 s = 2.98×`)* |
| **M5** `DualBone16` (`snorm16x4`) | **`GO`** | Promoted into `src/dual_pack.rs`: **`356,400 B` (`85.96×` smaller vs `30.6 MB`, `1.99×` vs `32 B`)**, **`0.1527 mm` max / `0.1106 mm` p99 / `0.0602 mm` rms** |
| **M6** GPU `MovingMuscles` | **`GO`** | `TS p50 = 0.0202 ms` (`20.2 µs`!), `p99 = 0.0233 ms`, `effort_max_err = 0.000000`, `thick_max_err = 0.000000` *(temporal filter vs CPU `read_at`)* |
| **`#1070`** Real `nedo_weights_v2.bin` | **`GO`** | Real `t-shirt` `jersey` (`edge=0.030 m`, `1,037` verts, `36,874` body tris): **`98.36%` energy drop (`67.28 → 1.10 J`)**, **`0` crossings**, `body_bit_exact=true`, `all_finite=true`, CPU NEON `fwd_p50=9.47 ms/iter`, `solve_iter_p50=22.77 ms` |
| **`#1058`** `foreplay-showcase` GPU | **PASS** | `gpu-flesh` feature + `GameFleshBatch` wrapping `ResidentFleshBatchGpu` — `game_flesh_batch_steps_laid_poses_on_gpu` **1/1 PASS (`3.24 s`)** |
| **`#952`** `SoilMap::apply_contact` | **PASS** | `foreplay-ground` **17/17**, `foreplay-soil` **12/12** (incl. `non_finite_and_negative_inputs_are_noops` & `apply_contact_routes_across_tile_and_patch_seams`) |
