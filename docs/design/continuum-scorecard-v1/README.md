# Continuum / Tessera / MatSynth trim scorecard v1

**Date:** 2026-12-22  
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)  
**Board item:** Wave I **P-08 — Scorecard rows** ([closure board](../continuum-tessera-closure-board.md))  
**Status:** 14 persisted, hash-pinned rows with a fail-closed evaluator and unit tests in `foreplay-verifier`.

Machine source: [`scorecard.json`](scorecard.json) (manifest schema `foreplay.continuum-scorecard.v1`).
Evaluator: `crates/foreplay-verifier/src/scorecard/continuum_evidence.rs` (`foreplay_verifier::ContinuumScorecard`).

| System | Rows | PASS | FAIL | NOT_MEASURED |
| :--- | ---: | ---: | ---: | ---: |
| Tessera | 4 | 2 | 0 | 2 |
| Continuum | 5 | 3 | 0 | 2 |
| MatSynth | 5 | 3 | 1 | 1 |
| **Total** | **14** | **8** | **1** | **5** |

`all_pass = false`: the aggregate **must** stay false while T-01, C-02, the T3 dense-truth gate, the 100k encoder-timing claim and the contended perf comparison are NOT_MEASURED, and while the v1 normal-truth gate is a measured FAIL. A scorecard that dropped those rows would be vacuously green; the unit test asserts they exist and that `all_pass()` is false.

## Verdict semantics (what these rows do and do not mean)

- **PASS** — the pinned receipt exists, its SHA-256 matches, it parses, every cited metric literal occurs verbatim in it, and the receipt supports the row's *proof-scoped* claim on the recorded host.
- **FAIL** — the receipt contradicts the claim, or a receipt integrity check failed. Integrity failure overrides any declared verdict (a `NOT_MEASURED` row whose receipt is missing also becomes an effective `FAIL`).
- **NOT_MEASURED** — no trustworthy measurement exists for the claim. NOT_MEASURED rows are still pinned and checked so the row is auditable.
- A PASS here is **not** a 'complete', 'supersedes' or 'AAA' claim. The completion report's §4 supersession rule additionally requires confidence intervals that exclude a threshold; none of these receipts reports a CI, so every row's `uncertainty` field says so explicitly and no row is labelled as satisfying that supersession gate. `hardware_accelerated=false` marks the CPU-only MatSynth dense-truth rows (no GPU claim).
- The single FAIL row is a **measured** T1 gate miss under the v1 uv-uniform truth convention (`p95 6.769945488086139° > 6°`); it is not a parse/integrity failure. The same receipt's area-weighted-truth row is a PASS and does not cancel the convention-dependent FAIL.

## How rows are checked (fail-closed)

`ContinuumScorecard::load(repo_root)` reads `docs/design/continuum-scorecard-v1/scorecard.json` and for each row:

1. Parses the manifest strictly: exact schema, known fields only, required non-empty strings, `PASS|FAIL|NOT_MEASURED`, lowercase 64-hex SHA-256 pin, `T0|T1|T2` host tier, relative `.json`/`.md` receipt path (no absolute path, no `..`), unique row ids, non-empty metric and limitation arrays.
2. Reads the receipt bytes at `repo_root / receipt_path` and computes SHA-256 (existing `foreplay_export::cook_artifact::Sha256Digest`; no new dependency). Missing file or digest mismatch -> effective `FAIL`.
3. Requires a `.json` receipt to parse as a JSON object; malformed JSON -> effective `FAIL` even if the manifest pinned the malformed bytes' hash.
4. Requires every `metric.value` string and the optional `asset_hash` to occur **verbatim** in the receipt bytes; a stale/fabricated number -> effective `FAIL`.
5. Sets `receipt_verified` and `effective_verdict`; `integrity_failures` records every reason. `all_pass()` is true only for a non-empty scorecard in which every row is a verified PASS.

`to_markdown_table()` is the reference dump: it includes receipt id/path/full hash, verdict, host tier, metrics with gates, scope, CI/uncertainty and every explicit limitation. The JSON manifest is the source of truth.

## Rows

| Row | System | Verdict | Host tier | Receipt | Metrics (raw value [gate]) |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `tessera.t01_closure` | Tessera | **NOT_MEASURED** | T0 | [`tessera-eframe-host-v1`](../../../docs/design/tessera-eframe-host-v1/receipt.json) | t01_closed = false [closure requires true]<br>g3g_actual_eframe_window_zero_copy_verified = false [requires true]<br>zero_copy_present_frames = 5 [headless same-device frames only] |
| `tessera.ta_gate_capture` | Tessera | **PASS** | T0 | [`tessera-gate-t-v1`](../../../docs/design/tessera-gate-t-v1/receipt.json) | mask_iou = 0.9990043014178748 [>= 0.995]<br>p95_abs_depth_ndc = 0.000012695789 [<= 5.0e-4]<br>zero_copy_present_frames = 5 [same-device gate host] |
| `tessera.gpu_hierarchy_sweep` | Tessera | **PASS** | T0 | [`tessera-gpu-hierarchy-v1`](../../../docs/design/tessera-gpu-hierarchy-v1/receipt.json) | views_matching_cpu_oracle = 50 [50/50 sweep views]<br>views = 50 [sweep size]<br>total_clusters = 20971 [DAG node count]<br>sweep_selection_hash_fnv1a64 = 0x0d3d3ad661c1ec44 [identical on repeat] |
| `tessera.perf_comparison` | Tessera | **NOT_MEASURED** | T0 | [`tessera-perf-comparison-v1`](../../../docs/design/tessera-perf-comparison-v1/receipt.json) | legacy_over_visbuf_cpu_submit_median = 73.6921 [descriptive ratio, no significance claim]<br>legacy_over_visbuf_sync_frame_median = 10.9448 [descriptive ratio, no significance claim]<br>legacy_over_visbuf_pipelined_wall_median = 5.7219 [descriptive ratio, no significance claim] |
| `continuum.c02_closure` | Continuum | **NOT_MEASURED** | T0 | [`continuum-subemitter-cascade-v1`](../../../docs/design/continuum-subemitter-cascade-v1/receipt.json) | checks_passed = 17 [slice checks only]<br>checks_total = 17 [slice checks only]<br>active_count = 100000 [capacity 100000]<br>max_generation = 2 [2-generation cascade slice] |
| `continuum.indirect_scale_100k` | Continuum | **PASS** | T0 | [`continuum-indirect-scale-v1`](../../../docs/design/continuum-indirect-scale-v1/receipt.json) | p95_gpu_particle_compute_ms = 0.732458 [<= 2.0 ms target]<br>p50_gpu_particle_compute_ms = 0.665417 [descriptive]<br>target_particles = 100000 [target capacity] |
| `continuum.production_producer` | Continuum | **PASS** | T0 | [`continuum-production-producer-v1`](../../../docs/design/continuum-production-producer-v1/receipt.json) | changed_pixels = 12399 [on vs same-tick off control]<br>total_pixels = 25600 [160x160 capture]<br>mean_abs_channel_delta = 0.08944055133464644 [descriptive]<br>max_abs_channel_delta = 1.6432031 [descriptive] |
| `continuum.gpu_timing_100k` | Continuum | **NOT_MEASURED** | T0 | [`continuum-gpu-timing-v2`](../../../docs/design/continuum-gpu-timing-v2/receipt.json) | receipt_status = fail [requires all trust checks to pass]<br>alive_vs_surface_overlay_pearson_r = -0.000039 [>= 0.8]<br>p95_spread_max_over_min = 3.517721 [<= 3.0] |
| `continuum.subemitter_cascade` | Continuum | **PASS** | T0 | [`continuum-subemitter-cascade-v1`](../../../docs/design/continuum-subemitter-cascade-v1/receipt.json) | checks_passed = 17 [17/17 slice checks]<br>checks_total = 17 [slice checks]<br>max_generation = 2 [2-generation cascade]<br>capacity = 100000 [100k capacity] |
| `matsynth.normal_gate_area_weighted` | MatSynth | **PASS** | T0 | [`matsynth-trim-dense-truth-v2`](../../../docs/design/matsynth-trim-dense-truth-v2/dense_truth_report_v2.json) | regenerated_from_prefiltered_height.p95_deg = 4.6624946529255595 [<= 6 deg (surface_area_weighted_mean_normal)]<br>regenerated_from_prefiltered_height.mean_deg = 1.0124159860623148 [<= 2 deg] |
| `matsynth.normal_gate_uv_uniform` | MatSynth | **FAIL** | T0 | [`matsynth-trim-dense-truth-v2`](../../../docs/design/matsynth-trim-dense-truth-v2/dense_truth_report_v2.json) | regenerated_from_prefiltered_height.p95_deg = 6.769945488086139 [<= 6 deg (uv_uniform_mean_of_unit_normals_v1)]<br>regenerated_from_prefiltered_height.mean_deg = 1.1897914468667323 [<= 2 deg] |
| `matsynth.t3_dense_truth` | MatSynth | **NOT_MEASURED** | T0 | [`matsynth-trim-dense-truth-v2`](../../../docs/design/matsynth-trim-dense-truth-v2/dense_truth_report_v2.json) | completion_report_6_5.status_v2 = NOT_MEASURED (unchanged) [requires T3 truth]<br>completion_report_6_5.status_v1 = NOT_MEASURED (T3 dense geometry / ray-traced reference absent) [requires T3 truth] |
| `matsynth.mip_tail_engine_proof` | MatSynth | **PASS** | T0 | [`matsynth-trim-mip-tail-engine-proof-v1`](../../../docs/design/matsynth-trim-mip-tail-engine-proof-v1/manifest.json) | regions_rendered = 12 [all 12 contract regions]<br>mip_levels_uploaded_on = 336 [12 regions x 7 levels x 4 maps = 336]<br>changed_pixels = 354088 [mip tail on vs off]<br>changed_pixel_ratio = 0.8352392814009661 [descriptive] |
| `matsynth.engine_proof` | MatSynth | **PASS** | T0 | [`matsynth-trim-engine-proof-v1`](../../../docs/design/matsynth-trim-engine-proof-v1/engine_proof_manifest.json) | trim_mid_medieval_blocks_05.flat_vs_full_changed_pixels = 450113 [of 524288 pixels]<br>trim_bottom_cobblestone_01.flat_vs_full_changed_pixels = 1391638 [of 1572864 pixels]<br>trim_mid_medieval_blocks_05.total_pixels = 524288 [1024x512]<br>trim_bottom_cobblestone_01.total_pixels = 1572864 [1024x1536] |

Host descriptions and the full claim/scope text are in [`scorecard.json`](scorecard.json). All rows are on the local Apple M5 host (`T0`); GPU receipts name Metal / IntegratedGpu, while the MatSynth dense-truth rows are CPU numpy/Pillow readouts with `hardware_accelerated=false`.

## Receipt pins (path + SHA-256 of the raw receipt bytes)

| Receipt id | Path | SHA-256 |
| :--- | :--- | :--- |
| `tessera-eframe-host-v1` | [`docs/design/tessera-eframe-host-v1/receipt.json`](../../../docs/design/tessera-eframe-host-v1/receipt.json) | `bd6773f2f5a5e41125870ce1461e6e55c28c84630e62b6b569a32149e1f2078f` |
| `tessera-gate-t-v1` | [`docs/design/tessera-gate-t-v1/receipt.json`](../../../docs/design/tessera-gate-t-v1/receipt.json) | `7a4c0acf00d44f564fae2a68db1527bbf0bc8ce72a05cbc82386aeb46d2ec541` |
| `tessera-gpu-hierarchy-v1` | [`docs/design/tessera-gpu-hierarchy-v1/receipt.json`](../../../docs/design/tessera-gpu-hierarchy-v1/receipt.json) | `795c770ccf2fa6372b094f1eafc258268055f4c3e6e4b02aeaea21d043a02d39` |
| `tessera-perf-comparison-v1` | [`docs/design/tessera-perf-comparison-v1/receipt.json`](../../../docs/design/tessera-perf-comparison-v1/receipt.json) | `36bdb5cfd44ada88519aee29a231d561ff069dfd06536134e87c6630bb95f57b` |
| `continuum-subemitter-cascade-v1` | [`docs/design/continuum-subemitter-cascade-v1/receipt.json`](../../../docs/design/continuum-subemitter-cascade-v1/receipt.json) | `d97362b38c841dfdbb6294b2b32769783f03fd7ef5071d6ce3c0b79f87266467` |
| `continuum-indirect-scale-v1` | [`docs/design/continuum-indirect-scale-v1/receipt.json`](../../../docs/design/continuum-indirect-scale-v1/receipt.json) | `ba9b3b7165ce4ab9a043883c4ecde67f2351976f059149687d9ef1f16945e219` |
| `continuum-production-producer-v1` | [`docs/design/continuum-production-producer-v1/receipt.json`](../../../docs/design/continuum-production-producer-v1/receipt.json) | `2260e721be4d92da253fcf63ac405566e55e554a4cd8de95e73d2761f88d5da8` |
| `continuum-gpu-timing-v2` | [`docs/design/continuum-gpu-timing-v2/receipt.json`](../../../docs/design/continuum-gpu-timing-v2/receipt.json) | `9bfb5694d635fb6f840ad6b274876e96e02b8512e0d6595abda6f5e4b7745e8b` |
| `matsynth-trim-dense-truth-v2` | [`docs/design/matsynth-trim-dense-truth-v2/dense_truth_report_v2.json`](../../../docs/design/matsynth-trim-dense-truth-v2/dense_truth_report_v2.json) | `55dec7517c82cc8859b1ece6ea5ea8e47932739725f9c7a217da2dffb743fbcc` |
| `matsynth-trim-mip-tail-engine-proof-v1` | [`docs/design/matsynth-trim-mip-tail-engine-proof-v1/manifest.json`](../../../docs/design/matsynth-trim-mip-tail-engine-proof-v1/manifest.json) | `1d553dc2fb728aea4a7dbf2063d4c0088f64479da49392fa324bda02cd51c59d` |
| `matsynth-trim-engine-proof-v1` | [`docs/design/matsynth-trim-engine-proof-v1/engine_proof_manifest.json`](../../../docs/design/matsynth-trim-engine-proof-v1/engine_proof_manifest.json) | `9de20c5785f7a3873e80da86636c3a30de7e0955075ae754ffc0ba5174683fad` |

SHA-256 is the hash of the file bytes on disk at the manifest's date, lowercase hex without a prefix. Re-pinning requires updating the row's metrics and `uncertainty` too; the evaluator will otherwise reject a stale cited literal.

## Explicit limitations per row

### `tessera.t01_closure` — **NOT_MEASURED**

**Claim:** Tessera T-01 full real-GPU draw gate is closed

**Scope:** T-01 closure. The receipt verifies only the headless same-device eframe host path and records t01_closed=false; an actual on-screen eframe window zero-copy capture is not verified.

**Baseline / control:** legacy UnifiedSceneRenderer control, same camera/scene (receipt records no new baseline run for T-01)

**CI / uncertainty:** No CI. Headless capture: 6 frames; no actual eframe window, winit surface or on-screen screenshot.

**Asset:** TesseraMainViewSphere, 168 triangles / 2 clusters; scene_digest 15434189039345706841; 512x300 visbuf

- This is a headless same-device host capture: no actual eframe window, winit event loop, surface, begin_pass or on-screen screenshot was produced.
- T-01 is still open: no DAG/hierarchical culling, no streaming, no 1M-triangle gate, no frame-time parity, one fixed 168-triangle sphere scene and the 2048-work-item compressed-visbuf cap.
- Only the ViewMode3D::TesseraVisBuf view mode's present path is studied. The rest of the editor's UnifiedSceneRenderer viewport path still uses its CPU readback route.
- The frame-0 CPU presentation copy is still made once per view creation/rebuild; the zero-copy path starts with the next frame.
- Single host (Apple M5 / Metal); no cross-backend or desktop-window evidence.

### `tessera.ta_gate_capture` — **PASS**

**Claim:** Tessera T-A gate capture: visbuf mask IoU and depth agree with the legacy control on the gate host

**Scope:** T-A gate capture only (ta_closed=true in this receipt). Does NOT close T-01 and does not cover the desktop eframe host.

**Baseline / control:** legacy UnifiedSceneRenderer::render_frame, uncompressed HardwareDrawItem3D, same camera and 512x300-class target

**CI / uncertainty:** No CI reported. Single gate capture: 6 Tessera frames, 5 steady-state; not a timing or distribution claim.

**Asset:** TesseraMainViewSphere (foreplay_polyamour::primitive_uv_sphere 12x8), 168 triangles / 2 clusters; scene_digest 15434189039345706841

- The frame is visible in the editor viewport's production ViewMode3D::TesseraVisBuf path, captured through headless egui frames. No on-screen desktop window was opened or screenshotted.
- Zero-copy presentation is proven only for this same-device host; the normal eframe desktop host still uses the CPU presentation copy.
- T-A gate is claimed closed by this capture (ta_closed); T-01 is NOT closed: no DAG, no GPU culling, no streaming, no skinning, fixed 7-material procedural shader, one fixed scene, no 1M-triangle gate, no second backend, no frame-time parity, 2048 work-item cap.
- mode=2 (near-plane crossing / >120 px screen extent) triangles are queued in hw_cluster_queue and not rasterized by any pass; hw_clusters_count records that gap for this camera/scene (0 here).
- The scene is one 168-triangle Polyamour sphere with a fixed procedural visbuf shade; shaded RGB differs from the legacy PBR control by design.
- Single host (Apple M5 / Metal), fixed scene, no CI.

### `tessera.gpu_hierarchy_sweep` — **PASS**

**Claim:** Tessera GPU compute top-down cluster-DAG hierarchy traversal matches the CPU oracle on 50/50 sweep views

**Scope:** Static selection-step proof on the deterministic 1,006,560-triangle sphere. Standalone culler, not wired to the main view; no GPU timing or steady-state zero-readback loop.

**Baseline / control:** CPU oracle and flat GPU cull over the same 50 camera specs as G3e; 4 level-synchronous compute dispatches per cull

**CI / uncertainty:** No CI; single host/backend, deterministic repeat hash only. Hierarchy wall times are CPU wall-clock including readback, not GPU frame time.

**Asset:** deterministic procedural displaced UV-sphere (700x720), 1,006,560 triangles / 505,421 vertices -> 20,971 clusters; sweep selection hash 0x0d3d3ad661c1ec44

- First GPU hierarchy traversal: one compute dispatch per LOD level with a level-synchronous frontier. It is a standalone proof-gated culler (NaniteClusterHierarchyCullerGpu), not wired into the main view or HardwareCompressedVisBufRenderer.
- The per-level dispatch grid is sized from the static level capacity; pruned frontiers still dispatch those workgroups. GPU-driven indirect dispatch / compaction of the grid is not implemented.
- No GPU Hi-Z occlusion in the hierarchy kernel; CULL_FLAG_HIZ_OCCLUSION is rejected by encode_cull.
- Readback is required to verify the cut (2 state/output readback submits per view); there is no steady-state zero-readback draw loop and no GPU timing.
- Single ClusteredMesh per culler; multi-mesh scene traversal is not implemented.
- hierarchy_encode_submit_readback_wall_ms and cpu_oracle_ms are CPU wall-clock timings including queue submission and staging maps; they are not GPU frame time.
- Single hardware adapter/backend; the mesh is a deterministic procedural sphere, not an authored asset; no claim about other GPUs, WebGPU browser backends or performance parity.

### `tessera.perf_comparison` — **NOT_MEASURED**

**Claim:** Tessera visbuf median CPU submit / frame wall is faster than legacy at 1024x576 with 1,006,560 triangles

**Scope:** Descriptive single-host timing table only. Host was load-contended and there is no CI/significance claim, so a reliable speedup verdict is NOT_MEASURED; not an app/presentation/editor frame claim.

**Baseline / control:** legacy UnifiedSceneRenderer full-LOD0 control with the same camera (G3i reduced control config)

**CI / uncertainty:** No CI; single run, host load-contended (loadavg 100.59 -> 122.23); p95 tails contention-contaminated; wall-clock includes OS scheduling noise; GPU timestamps validated but carry Metal caveats.

**Asset:** same deterministic 1,006,560-triangle displaced sphere; 7,923 LOD0 work items; 1024x576

- single backend / single host (Apple M5 Metal), single run; host load average is recorded and was not controlled — shared CI-style host contention biases especially the p95 tail
- warm-up frames are limited and GPU clocks/power state are not pinned
- samples are wall-clock (Instant) and include OS scheduling noise; p95 is nearest-rank from the sample count
- GPU timestamp numbers are validated only by the receipt checks (no independent hardware profiler); Apple Metal pass-boundary timestamps have been observed stale/inverted in this repo
- visbuf result covers the full LOD0 leaf cut only (no culling, no GPU hierarchy traversal); legacy renders the same triangles but through its standard unified pipeline
- this is not a full app-frame, presentation, editor-ui or readback-inclusive comparison
- ratios are descriptive of this host/run; no statistical significance claim and no CI

### `continuum.c02_closure` — **NOT_MEASURED**

**Claim:** Continuum C-02 full production runtime/renderer gate is closed

**Scope:** C-02 closure is not claimed by the latest receipt: this is a runner-level resident sub-emitter cascade slice only; unified renderer cascade pixels and GPU step time are not measured.

**Baseline / control:** none for the full C-02 gate; the slice checks its own deterministic resident expansion

**CI / uncertainty:** No CI; single host; gpu_step_ms and unified_renderer_cascade_pixels are NOT_MEASURED in this slice.

**Asset:** 100,000-capacity resident particle state, 5,000 parents + 95,000 child-ring slots, max_generation 2, 70 steps

- No claim of full C-02 / unified renderer pixel capture; this is the runner-level resident cascade slice.
- Determinism is for the deterministic resident expansion (4-pass snapshot path); the stateless GPU atomic event queue order remains nondeterministic when multiple events fire in one step.
- Per-step children are capped to child_pool_len; overflow is counted and trailing children are dropped.
- No cross-backend validation: Apple M5 Metal only.
- gpu_step_ms not measured in this slice: harness wall clock only.
- unified_renderer_cascade_pixels not rendered in this slice (runner-level proof).
- No unified_pipeline.rs / Tessera / editor / IR recipe / scene-node changes in this slice; no CI.

### `continuum.indirect_scale_100k` — **PASS**

**Claim:** Continuum 100k-particle GPU alive compaction + indirect draw: particle compute p95 is below the 2 ms target

**Scope:** G4c slice only: GPU particle compute stages at 100k particles / 192x192 on Apple M5. Not full-frame, presentation, or C-02 closure.

**Baseline / control:** same-scene off control; final on == off HDR hash after the alive count decays to 0; 22/22 checks pass

**CI / uncertainty:** No CI; single host/run. GPU particle compute timestamps only (runner), not a full frame; p50/p95 reference from receipt.

**Asset:** 100,000-particle capacity (trail_capacity 2, ribbon_sections 1); final frame HDR sha256 64a35fd470f2b4d212e3cb74ae972ad96d5c50a43bd3a11ca61b47287242cb9e

- no cross-backend run: measured on this Apple M5 / Metal host only (hardware_accelerated=true)
- compacted index-list order is atomic-scheduling order (no stable prefix sum); the alive set/count and indirect args are exact, additive blending is order-independent
- no per-frame spawn/burst channel: the authored 100k seed is uploaded once and stepped in place
- no single GPU timestamp span covers compute + render: particle compute timings are the runner timestamps; the render-encoder timings are the unified blocking-capture profile
- telemetry.triangles excludes the GPU-driven indirect particle triangles (only draw_calls is recorded for the indirect draws)
- profile_frame / profile_frame_blocking_capture allocate their own query sets/staging buffers per call and are verification-only, excluded from the steady-state zero-allocation claim
- no claim about C-02 closure beyond this slice: the remaining gate rows (game event / WorldField input, etc.) are untouched
- unified render-encoder GPU profile: NOT_MEASURED (UnifiedEncoderTimestamps failed on this backend); no CI

### `continuum.production_producer` — **PASS**

**Claim:** Continuum production producer injects the authored effect through PlayerRuntime::unified_scene_input into the unified renderer

**Scope:** G4b producer leg at proof level only: 160-particle authored spike, 160x160 capture, 13/13 checks. Not the full C-02 gate (no 100k/60Hz/timing).

**Baseline / control:** same-tick off control (producer disabled), aligned HDR capture; 12 enabled steps

**CI / uncertainty:** No CI; single capture. GPU timing NOT_MEASURED; timings are CPU wall clock including readback.

**Asset:** continuum.ember_shell.resident.v1 authored recipe sha256 41454f24a0c7942f0eb835073cd43482889108888aff2c073d2ac97efc7436e9; 160 particles; seed 1337

- 100k particles / 60 Hz / p95 GPU sim < 2 ms: NOT_MEASURED (160-particle authored spike)
- GPU timing NOT_MEASURED; timings are CPU wall clock around render_offscreen_unified_hdr, which reads pixels back; not a GPU sim or 60 Hz claim
- the production game/scene path beyond the player's offscreen unified HDR entry point (windowed zero-copy path shares unified_scene_input but is not captured here)
- 160x160 single scene, single host (Apple M5 / Metal); no CI
- Limitations are those of the 2026-12-21 receipt; later Continuum slices (indirect draw, spawn channel, IR recipe consumer, resident sub-emitters) are recorded as separate rows and do not retroactively change this row's scope.

### `continuum.gpu_timing_100k` — **NOT_MEASURED**

**Claim:** Continuum 100k-particle unified render-encoder GPU timestamps (p50/p95) are valid on Apple M5 Metal

**Scope:** Valid 100k encoder timing. NOT_MEASURED: receipt status=fail (15/18 checks), 100k Metal timestamp inversion persists; the receipt's p50/p95 numbers must not be used.

**Baseline / control:** same-frame off/on encoder profile; 1280-slot persistent query pool, disjoint 128-frame ranges, post-completion double resolve

**CI / uncertainty:** 15/18 checks pass; Pearson r -0.000039 (gate >= 0.8); p95 spread 3.517721 (gate <= 3.0); hard begin>end inversions survive retries. No CI; single host.

**Asset:** 100,000-particle capacity, seed 20261221, trail_capacity 2, 1 ribbon section; HDR hash 64a35fd470f2b4d212e3cb74ae972ad96d5c50a43bd3a11ca61b47287242cb9e

- No valid 100k encoder p50/p95 timing exists on this host; the receipt's numbers must not be used (README: STILL NOT MEASURED, status fail 15/18 checks).
- Hard inversions (begin>end) survive 8 retries; alive-vs-surface-overlay correlation r = -0.000039 and p95 spread 3.52 fail the pre-registered trust gates.
- presentation / swapchain / zero-copy viewport composition: not timed
- particle compute stages are a separate submission, not included in these encoder spans
- uploads, GPU allocations, pipeline creation and queue.submit gaps between encoders are outside command-encoder timestamps
- cross-backend comparison: Apple M5 / Metal only; presentation-level FPS or a full wall-clock frame budget claim: not measured
- driver-level fix / native command-buffer timestamps / alternate backend needed; no CI

### `continuum.subemitter_cascade` — **PASS**

**Claim:** Continuum resident sub-emitter cascade supports 2 generations at 100k capacity

**Scope:** Runner-level resident cascade slice only (17/17 checks); no renderer pixel capture, no GPU timing, not full C-02.

**Baseline / control:** deterministic resident expansion; two-run determinism; pre-G4h generation-1 shape

**CI / uncertainty:** No CI; single host; gpu_step_ms and unified_renderer_cascade_pixels NOT_MEASURED.

**Asset:** capacity 100000, 5000 parents + 95000 child-ring slots, max_generation 2, 70 steps, trigger OnDeath

- No claim of full C-02 / unified renderer pixel capture; this is the runner-level resident cascade slice.
- Determinism is for the deterministic resident expansion (4-pass snapshot path); the stateless GPU atomic event queue order remains nondeterministic when multiple events fire in one step.
- Per-step children are capped to child_pool_len; overflow is counted and trailing children are dropped.
- Generation is stored in the high 24 bits of state_meta[0]; max_generation above 0xFFFFFF is rejected.
- No cross-backend validation: Apple M5 Metal only.
- No unified_pipeline.rs / Tessera / editor / IR recipe / scene-node changes; gpu_step_ms not measured (harness wall clock only); no CI.

### `matsynth.normal_gate_area_weighted` — **PASS**

**Claim:** MatSynth trim height-regenerated normal p95 passes the 6-degree T1 gate under surface-area-weighted mean-normal truth

**Scope:** Owned T1 prefilter micro-gate on one region, one truth convention (surface_area_weighted_mean_normal). NOT T3 dense geometry truth and not a renderer proof.

**Baseline / control:** v1 uv-uniform mean-of-unit-normals truth (h-regen p95 6.769945488086139 deg FAIL); area-weighted truth p95 4.6624946529255595 deg PASS; authored normal_gl p95 3.2543736474312093 deg and fd-from-H0 p95 3.238215584940324 deg

**CI / uncertainty:** No CI; deterministic one-shot script output; single T1 region at 4x4 dense sampling. Truth definition choice flips the gate; NOT a T3 measurement.

**Asset:** region trim_mid_medieval_blocks_05 (768x384, seed 128034743844866) of docs/design/matsynth-trim-baseline-fixture; height16.png sha256 43c2ad8ffd9c72cd98bec357657b620108e9462471c7952d42d8baf01eb4c61b

- T1 prefilter self-consistency only, one region (trim_mid_medieval_blocks_05); not T3 dense geometry or ray-traced truth.
- v1's 'area-mean truth' averaged normals uniformly in UV space; v2's PASS is under the surface-area-weighted mean-normal convention — a convention-dependent T1 micro-gate, not the completion-report 6.5 T3 gate.
- POM 24-layer gates vs continuous truth: p95 pass, RMS fail, max fail; 1024-layer reference still fails max (one narrow crossing, 3.746 mm).
- No performance, GI, shadow, silhouette, AO, or external AAA comparison; no second verifier rerun.
- No CI; deterministic script (numpy 2.4.6 / Pillow 12.3.0); no external AAA matched-peer comparison.

### `matsynth.normal_gate_uv_uniform` — **FAIL**

**Claim:** MatSynth trim height-regenerated normal p95 passes the 6-degree T1 gate under v1 uv-uniform mean-of-unit-normals truth

**Scope:** Same T1 one-region normal-filter gate, evaluated under the v1 uv_uniform_mean_of_unit_normals truth. FAIL at p95 6.769945488086139 deg > 6 deg (v1 and v2 agree).

**Baseline / control:** v1 uv_uniform_mean_of_unit_normals truth; candidate regenerated_from_prefiltered_height; mean passes 1.1897914468667323 deg <= 2 deg but p95 6.769945488086139 deg > 6 deg

**CI / uncertainty:** No CI; deterministic script output; single T1 region. The failure is real under this truth convention (v1 and v2 reproduce it); the gate itself is T1 prefilter self-consistency, not T3.

**Asset:** region trim_mid_medieval_blocks_05 (768x384, seed 128034743844866) of docs/design/matsynth-trim-baseline-fixture; height16.png sha256 43c2ad8ffd9c72cd98bec357657b620108e9462471c7952d42d8baf01eb4c61b

- This is a T1 prefilter self-consistency gate on one region, not T3 dense geometry truth and not a renderer proof.
- The FAIL verdict is under the v1 uv-uniform mean-of-unit-normals truth; the area-weighted truth row is a separate PASS and does not cancel this convention-dependent failure.
- Other T1 candidates (authored normal_gl, fd-from-H0) pass this truth; only the height-regenerated normal fails p95.
- No CI; deterministic script (numpy 2.4.6 / Pillow 12.3.0); no second verifier rerun.

### `matsynth.t3_dense_truth` — **NOT_MEASURED**

**Claim:** MatSynth trim relief vs T3 dense-truth gate (completion report 6.5) is measured

**Scope:** T3 dense geometry / ray-traced truth gate: NOT_MEASURED (unchanged from v1); all v1/v2 numbers are T1 prefilter self-consistency.

**Baseline / control:** v1_report unchanged as evidence; T3 dense geometry truth absent

**CI / uncertainty:** No T3 dense geometry truth (displaced mesh / ray-traced implicit depth, supersampled, pinned camera) exists; no CI.

**Asset:** region trim_mid_medieval_blocks_05 (768x384, seed 128034743844866) of docs/design/matsynth-trim-baseline-fixture; height16.png sha256 43c2ad8ffd9c72cd98bec357657b620108e9462471c7952d42d8baf01eb4c61b

- T3 dense geometry truth (displaced mesh / ray-traced implicit depth, supersampled, pinned camera): NOT_MEASURED
- silhouette (POM never changes silhouette); AO error vs dense truth; GI / shadow / POM self-shadow: NOT_MEASURED
- performance (no timing / VRAM capture); second verifier rerun; external AAA matched-peer comparison: NOT_MEASURED
- holes for the parallax march (no hole signal); physically parameterised POM (the model still uses the fixed proof-harness max_uv_shift): NOT_MEASURED

### `matsynth.mip_tail_engine_proof` — **PASS**

**Claim:** MatSynth trim 12-region per-region mip-tail contract renders in the unified renderer with all 336 mip levels uploaded

**Scope:** 12-region real unified-renderer minified captures at 192px; diagnostic proof, not a quality ranking, performance claim, or gutter repack.

**Baseline / control:** mip tail off: level-0 maps only (48 uploaded) vs on: 336 levels uploaded; same camera/light/quad

**CI / uncertainty:** No CI; single host capture; no performance claim (frame timings include cold pipeline setup); hardware trilinear sampler chooses LOD from screen-space derivatives.

**Asset:** trim.baseline.matsynth_12region; contract manifest sha256 f5c169b5030337f25036ab73385a808340c5705a02b8188c16d011f68c21748e; fixture docs/design/matsynth-trim-baseline-fixture

- One textured quad in the real unified renderer, not a full scene or mesh bake.
- Per-region mip tail only: the packed 12-region atlas is not repacked, still has 0 px gutter, and is not sampled across regions here.
- Sampler uv_sampler uses the region wrap bits (U Repeat, V ClampToEdge); no anisotropic filtering, mip bias or compressed textures.
- No POM/parallax, GI, shadow, streaming, quality-ranking or performance claim; frame timings include cold pipeline setup.
- AO is uploaded and sampled on the same with_mip_levels path but only attenuates indirect lighting, so its 8-bit contribution in this lighting rig is small.
- The higher mip levels are validated and uploaded; the hardware trilinear sampler chooses its LOD from screen-space derivatives (estimated_lod is a width ratio, not an instrumented sampler read).
- Single host (Apple M5 / Metal), no CI.

### `matsynth.engine_proof` — **PASS**

**Claim:** MatSynth trim authored albedo/normal/roughness render through the production ImportedPbrTextures path; normal+roughness change real pixels

**Scope:** Single textured quad proof with 2 captures; not a mesh bake, atlas UV assignment, full scene, or runtime feature; no AO/POM/GI/perf claim.

**Baseline / control:** albedo-only flat material vs albedo+tangent normal+roughness full material, same camera and directional light

**CI / uncertainty:** No CI; single capture per material; frame ms includes cold pipeline creation and is not a performance measurement.

**Asset:** authored trim fixture docs/design/matsynth-trim-baseline-fixture; regions trim_mid_medieval_blocks_05 and trim_bottom_cobblestone_01; artifact sha256 80bef12d0eb7a62d1287c885c3ebdfe616ea659aba2828b84ab2a35b28955fe8

- One textured quad in the real unified renderer, not a full scene or mesh bake.
- ImportedPbrTextures has no AO map: local AO is not part of this render.
- No POM/parallax, mip/gutter chain, GI, shadow map, texture streaming or performance claim.
- No comparison to external AAA references.
- Single host (Apple M5 / Metal); no CI.

## How to verify

```sh
CARGO_TARGET_DIR=/tmp/foreplay-scorecard-target \
  cargo test -p foreplay-verifier --lib scorecard:: -- --nocapture
```

Targeted tests cover: present receipt -> verified PASS; missing receipt and hash mismatch -> effective FAIL; malformed JSON manifest/malformed JSON receipt -> rejected/failed; stale metric literal -> effective FAIL; the real repository scorecard loads with all 14 receipts verified, 8 PASS / 1 FAIL / 5 NOT_MEASURED and `all_pass() == false`.

## Files

| File | Role |
| :--- | :--- |
| [`scorecard.json`](scorecard.json) | Persisted rows: receipt id/path/sha256, verdict, host tier/host, asset, baseline, uncertainty, metrics, limitations |
| [`README.md`](README.md) | This document (semantics, summary, receipt pins, explicit limitations) |
| `crates/foreplay-verifier/src/scorecard/continuum_evidence.rs` | Typed loader, fail-closed receipt evaluation, Markdown dump, 4 unit tests |
| `crates/foreplay-verifier/src/scorecard.rs` | Re-exports the new types from `foreplay_verifier::scorecard` |

## What remains open (must not be read as closed by this scorecard)

- **Tessera T-01**: `tessera.t01_closure` NOT_MEASURED — actual eframe window zero-copy capture unverified, `t01_closed=false` in the newest tessera host receipt; no frame-time parity.
- **Continuum C-02**: `continuum.c02_closure` NOT_MEASURED — runner-level cascade slice only; no unified renderer cascade pixel capture, no GPU step timing.
- **100k encoder timing**: `continuum.gpu_timing_100k` NOT_MEASURED — receipt `status: fail` (15/18 checks), Metal timestamp inversion persists; its p50/p95 must not be used.
- **MatSynth trim T3 dense truth**: `matsynth.t3_dense_truth` NOT_MEASURED — T1 prefilter self-consistency only; completion-report §6.5 gate unchanged.
- **Tessera perf comparison**: `tessera.perf_comparison` NOT_MEASURED — descriptive single-host ratios from a load-contended run, no CI/significance claim.

