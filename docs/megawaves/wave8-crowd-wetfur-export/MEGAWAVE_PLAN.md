# Megawave Plan — Wave 8 (`wave8-crowd-wetfur-export`)

## 1. Reality Anchor & Cynic Trial
- **Baseline (`origin/master` @ `b52ec6ec5`):** Wave 3 (`#1227`), Wave 6 (`#1228`, 100p 60 FPS GPU crowd), `#1215`, `#1230`, `#1231`, `#1234` are all MERGED; Wave 7 (`#1232`) is green/CLEAN on GitHub.
- **4 Cynic Indictments Cut Right Now (0 open-PR overlaps):**
  1. **Hardware Betrayal (`NedoNetGpu`):** `h_buf`/`tmp_w`/`tmp_w2` allocate `122.61 MB` (`F16`) / `144.63 MB` (`F32`) for all 100 people simultaneously, spilling Apple M5 SLC & desktop GPU L2 on every layer (`1.30x` at 100p vs `4.32x` at 1p!). **Cut:** Person-chunked execution (`chunk_people = (4200 / n_verts_tpl).clamp(1, n_people)` -> `4` people = `4,148` verts, **`7.96 MB` total scratch**, `15.4x` smaller, 100% SLC-resident + single-dispatch `tmp_mlp`!).
  2. **Last CPU Upload Bottleneck (`CrowdClothLodBatchGpu` / `NedoClothBatchGpu`):** Still poses `1,700` anatomy capsules on CPU and uploads `54,400 B/frame` despite `MovingMusclesBatchGpu` already holding `BoneAffine` + `pctrl` on GPU. **Cut:** Shared `GpuCapsulePoser` (`4/8` SB, `0 B` SRAM, `7` WGs `< 0.005 ms`) collapsing cloth upload from `54,528 B/f` -> `128 B/f` (`-99.77%`, `426x` cut).
  3. **Real-Nature Wet Fur Hardcoded `0.0`:** Both `foreplay-showcase/src/shaders/scene.wgsl:2114` and `foreplay-player/src/bin/rainline/environment.wgsl:362` hardcode `fur_lock(..., 0.0, wide)` and dry `rough = 0.62`, blocking the wet-fur bear/salmon river goal. **Cut:** Additive `FurLook` API in `foreplay-fauna/src/fur.rs` + river/sea/rain `fur_wet` wiring in both renderers with depth/shadow prepass sync and anti-double-darkening guards.
  4. **Fake Export Executables (`foreplay-export/src/bundle.rs`):** Silently writes 14–24 B fake ASCII strings (`\x7fELF_FOREPLAY_RUNNER_STUB`, etc.) on native exports. **Cut:** `RunnerSource::{None, BinaryPath, InlineBytes, CurrentExe, AllowTestStub}` + strict `>= 64 B` ELF64/PE/Mach-O validation; fail loudly by default on missing runner binaries.
  5. **Flywheel Mandate (Repetition Killer):** Build reusable zero-dependency `scripts/collision_radar.py` (+ `unittest` suite) so every future agent wave checks open-PR collisions across all crates in `< 3 s`.

## 2. Premortem & Tripwires
| Premortem Failure Mode | Concrete Prevention Baked into S0 |
|---|---|
| `NedoNetGpu` chunking breaks `nedo_rms_reduce` / `nedo_apply_moves` or misaligns `comp_off`/`vert_off` | Keep `nedo_rms_reduce` (pre-loop) & `nedo_apply_moves` (post-loop) global; reuse exact `_p0/_p1/_p2` in 32 B `NedoUniforms`; verify `< 1e-6` (`F32`) & `< 2.5e-3` (`F16`) parity on multi-chunk `n_people > chunk_people`! |
| `environment.wgsl` wet-fur cutout mismatches shadow/depth prepass or line `1716` raises glossy roughness | Add `@location(3) world: vec3<f32>` to `CoveragePixel`, share `fur_wetness(world)` across `coverage_fragment` & `scene_fragment`, clamp line `1716` via `min(m.rough, ...)`. |
| `foreplay-export` default `RunnerSource::None` breaks existing `foreplay-harness`/`editor`/`verifier` tests | Update all 6 audited caller sites to explicit `AllowTestStub` / valid `>= 64 B` headers AND fix hardcoded `exe_bytes[25]` in `bundle.rs:588`; keep empty-title/scene check before runner check. |
| W1 & W2 `GpuCapsulePoser` API drift | Exact `pub(crate)` signature frozen in S0 contract (`RestCapsule`, `GpuCapsulePoser`, `pack_rest_capsules`, `attach_gpu_capsule_poser`, `prepare_step_gpu_capsules`). |

## 3. Parallel Slice DAG (`NOW` Wave — 5 Disjoint Artisans)
| Slice | Owned Files | Acceptance Proof |
|---|---|---|
| **W1** | `crates/foreplay-people/{shaders/nedo_v2.wgsl,shaders/pose_capsules.wgsl,src/nedo_gpu.rs,tests/nedo_v2_gpu.rs}` | `cargo test --release --locked -p foreplay-people --features gpu --test nedo_v2_gpu` + `nedo_v2_gpu_bench --json` |
| **W2** | `crates/foreplay-people/{src/cloth_lod_gpu.rs,tests/cloth_lod_gpu.rs,examples/crowd_100p_60fps_bench.rs}` | `cargo test --release --locked -p foreplay-people --features gpu --test cloth_lod_gpu` + `crowd_100p_60fps_bench --json` |
| **W3** | `crates/foreplay-fauna/{src/fur.rs,shaders/fur.wgsl}`, `crates/foreplay-showcase/src/shaders/scene.wgsl`, `crates/foreplay-player/src/bin/rainline/environment.wgsl` | `cargo test --locked -p foreplay-fauna --lib fur` + WGSL Naga parse check |
| **W4** | `crates/foreplay-export/src/{bundle.rs,lib.rs}`, `crates/foreplay-harness/src/{rpc.rs,gates.rs}`, `crates/foreplay-editor/src/{modals/export_modal.rs,lib.rs}`, `crates/foreplay-verifier/src/wave2b_fuzzers.rs` | `cargo test --locked -p foreplay-export --lib` + harness/verifier/editor checks |
| **W5** | `scripts/collision_radar.py`, `scripts/test_collision_radar.py` | `python3 -m unittest scripts/test_collision_radar.py -v` + live run |
