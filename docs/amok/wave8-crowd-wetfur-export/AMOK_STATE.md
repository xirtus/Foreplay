# Wave 8 AMOK State — `wave8-crowd-wetfur-export`

- **Branch:** `gemini/megawave-w8-crowd-wetfur-export` (off `origin/master` @ `b52ec6ec5`, rebased onto latest `origin/master` on ship)
- **Status:** `COMPLETE — VERDICT: SHIP (0 P0 / 0 P1)`
- **5 Disjoint Parallel Slices Executed:**
  - **W1 (`nedo_gpu.rs`, `nedo_v2.wgsl`, `pose_capsules.wgsl`, `tests/nedo_v2_gpu.rs`):** Person-chunked `NedoNetGpu` (`TARGET_CHUNK_VERTS = 24,000`, `4.0x` 100p scratch VRAM cut `122.6 MB -> 30.8 MB` F16 with 1 barrier-free chunk for `20H`!) + shared `GpuCapsulePoser` (`4/8` SB, `0 B` SRAM, `7` WGs).
  - **W2 (`cloth_lod_gpu.rs`, `tests/cloth_lod_gpu.rs`, `crowd_100p_60fps_bench.rs`):** Wired zero-upload `GpuCapsulePoser` into `CrowdClothLodBatchGpu` (`cloth_upload_bytes`: **`54,528 B/f -> 128 B/f`**, **`-99.77%` / `426x` cut**; `100H`: **`80 B/f`**, `681x` cut) + single-encoder parity test + updated 100p 60 FPS bench.
  - **W3 (`foreplay-fauna/src/fur.rs`, `fur.wgsl`, `foreplay-showcase/src/shaders/scene.wgsl`, `foreplay-player/src/bin/rainline/environment.wgsl`):** Real-nature wet fur physics (`FurLook`, `wet_roughness` `0.62 -> 0.24`, `wet_darken` `1.00 -> 0.58`, `Body::furred_with`, `Body::apply_wetness`, river/sea/rain `fur_wet` in both main renderers with `CoveragePixel` depth/shadow cutout sync and anti-double-darkening guards).
  - **W4 (`foreplay-export/src/{bundle.rs,lib.rs}` + `foreplay-harness`/`foreplay-editor`/`foreplay-verifier` callers):** Eliminated 4 silent 14–24 B fake stub executables; added `RunnerSource::{None, BinaryPath, InlineBytes, CurrentExe, AllowTestStub}`, `ExportError::{MissingRunnerBinary, InvalidRunnerBinary}`, and strict `>= 64 B` ELF64 / Windows DOS+PE (`e_lfanew >= 0x40`, in-bounds `PE\0\0`) / 64-bit Mach-O & Fat validation.
  - **W5 (`scripts/collision_radar.py`, `scripts/test_collision_radar.py`):** Megawave Flywheel Factory CLI (Python 3 stdlib only, parallel open-PR pagination, `--worktree` self-branch exclusion, `< 2.2 s` live scan across 18 open PRs, `11/11` `unittest` PASS).

## Live Verified Evidence (`--release --locked`, Apple M5 Metal UMA; RTX 3070 unmeasured until x17 `#958`)
- `scripts/test_collision_radar.py`: **`11/11 PASS`** (`2.15 s` live scan across 18 open PRs).
- `foreplay-people` non-GPU check (`--lib --tests --examples`): **PASS** (0 warnings in `foreplay-people`).
- `foreplay-people` GPU unit (`10/10`) + integration (`cloth_lod_gpu` `3/3`, `nedo_v2_gpu` `5/5`, `crowd_100p_pipeline_gpu` `2/2`, `muscles_gpu` `2/2`, `flesh_resident_gpu` `2/2`): **`24/24 PASS`**.
- `crowd_100p_60fps_bench --json` (`TARGET_CHUNK_VERTS = 24,000`, `zero_cpu_capsule_upload = true`):
  - `f16_lod_20h_80w`: **`ts_p50 = 15.484 ms` (`64.6 FPS` GPU)**, `cloth_upload_bytes = 128 B/f` (`-99.77%`), `flesh_chained_upload_bytes = 4,848 B/f` (`-98.7%`), `nedo_chunk_people = 20`, `nedo_scratch_bytes = 27.23 MB`, `all_finite = true`.
  - `f16_100p_hero_4r`: `cloth_upload_bytes = 80 B/f` (`-99.85%`), `nedo_chunk_people = 23`, **`nedo_scratch_bytes = 30.82 MB` (`4.0x` VRAM cut vs `122.61 MB`)**, `all_finite = true`.
- `nedo_v2_gpu_bench --json`: `f16_1p_fwd_ts_p50 = 0.438 ms` (`4.18x` vs `1.831 ms` F32), `f16_100p_fwd_ts_p50 = 16.533 ms` (`1.21x`), exact `30.90%` energy drop, `0.0000 mm` capsule pen.
- `foreplay-fauna --lib -- fur`: **PASS** (dry bit-identity, wet roughness/darken/clump monotonicity, `apply_wetness` safety).
- `foreplay-export --lib -- bundle`: **`19/19 PASS`** (including all 4 PE `e_lfanew` rejection cases: `0`, `0x20`, `0x1000`, `u32::MAX`).
