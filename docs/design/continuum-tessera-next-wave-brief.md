# Continuum / Tessera / REA — next-wave continuation brief (R7)

**Date:** 2026-12-21
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Authority:** [completion report](continuum-tessera-rea-completion-report.md) ·
[remediation plan](matsynth-trim-review-remediation-plan.md) ·
[evidence index](matsynth-trim-evidence-index.md) ·
[proof report](matsynth-trim-proof-report.html)
**Base inspected:** `a7192f7` (2026-12-21); unrelated worktree edits exist, do not stage them.
**Scope of this document:** R7 only — owners, first slices, gates and exclusions for the four
still-open lanes. No code was written and no tests were run for this brief; every measurement
quoted below, and every code fact, is marked with the report that recorded it or the file/line
inspected at the base commit.

The review remediation Wave A closed its listed code fixes (R1, R2) and formalised R4's safe path;
it explicitly did **not** start R5–R7. The completion report's verdict is therefore unchanged:
the product paths do not exist yet, and neither Tessera nor Continuum can be called live,
superseding, or complete. This brief tells the next owner what to open first, what "done" means
for one slice, and which sentences are off-limits until a receipt exists.

---

## 0. Truth at the start of the next wave

**Closed or advanced by Wave A** (see the plan's Wave A outcome and the completion report's
Wave A section; those are the recorded results, not re-run here):

| Item | What changed | Evidence |
|---|---|---|
| R1 fntc 128× gate | Nonlinear Chebyshev-KAN + quality-gated 1-bit residual, blob v2→v3; 128×128 **SSIM 0.98660, 17.0845×, 3836 B**; 96 B uniform row accounted (512 result 15.0045×); verifier gate is back at 128, not 512 | plan §Wave A; `fntc_v2_128_wave_fixture_meets_ssim_and_15x_ratio` |
| R2 CausalEcs TPS | `CausalEcsWorld` runs one exclusive causal dispatch (digest-equivalent via paired probe); TPS gate = median of 7 fresh-world samples, threshold 10,000; full nine-suite gate **1 passed, 0 failed, 845.54 s**; `median_tps=64375.8, min_tps=31275.4` on that host | plan §Wave A; `crates/foreplay-sim/tests/causal_ecs_tps_bench.rs` |
| R3 relief parity | **Not fixed.** No lobe budget/amplitude restores parity; 24 lobes best at SSIM 0.818789; candidate cause is the loose Gaussian slope bound feeding AO/shadow shading (shader work outside the wave) | [sweep README](matsynth-causal-relief-parity-sweep-v1/README.md) |
| R4 gutter / mip tail | Safe path formalised as per-region **mip tails**: 12 regions × 7 levels = 84, 336 PNGs, 0 mismatches. Packed 3072×1536 atlas **still 0 px gutter** and was not repacked | [contract README](matsynth-trim-mip-tail-contract-v1/README.md) |
| R5, R6 | Not started in Wave A (mesh/AO/POM proof; external-reference + dense-truth readout) | plan §Wave A final line |
| R7 | This brief | this file |

**Still true after re-inspecting source at `a7192f7`** (the report's fail-closed ledger is not
out of date on these):

- `TesseraClusterPipeline::execute_frame_plan` is still CPU-only and takes no `Device`/`Queue`
  ([tessera.rs:1833](../../crates/foreplay-render/src/tessera.rs#L1833)); the editor still ignores
  the `register_cluster` result and hands the render callback an empty closure
  ([polyamour_model.rs:3128](../../crates/foreplay-editor/src/tabs/polyamour_model.rs#L3128));
  the player's `TesseraFramePlan` is stored and never consumed
  ([megawave_runtime.rs:929](../../crates/foreplay-player/src/megawave_runtime.rs#L929)).
- There is still **no** `docs/ports/convergence/rea/` ledger/source manifest, **no** test or GPU
  CI job (only [.github/workflows/release.yml](../../.github/workflows/release.yml)), and the
  verifier receipt is still `{suite_name, cases_executed, invariants_held}`
  ([lib.rs:250](../../crates/foreplay-verifier/src/lib.rs#L250)).
- `foreplay-ir` still has no `ContinuumRecipe` / `TesseraGeometryRecipe` symbol.
- **Two source-level deltas the report did not spell out — verify them before designing the slice:**
  1. the unified renderer already has an HDR particle draw path fed by
     `AdvancedParticlesGpuRunner` (`UnifiedRenderFrameInput.particles` at
     [unified_pipeline.rs:850](../../crates/foreplay-render/src/unified_pipeline.rs#L850),
     runner created at line 3400, drawn at 4968–4978) — but no production caller ever sets
     `particles: Some(...)`; only tests do (lines 8088 and 8382), and the runner re-uploads all
     particle state every call (see L2);
  2. near-plane-crossing and oversized clusters are now marked `mode = 2` and appended to
     `hw_cluster_queue` ([nanite_compressed_visbuf.rs:646-657, 695-699, 789-805](../../crates/foreplay-render/src/nanite_compressed_visbuf.rs#L646-L699))
     instead of being dropped — but nothing outside that file consumes `hw_cluster_queue` or
     `hw_indirect_args`, so they are still not rasterized (T-06 remains open).

---

## 1. Lane L1 — Tessera real GPU draw (T-01)

**First slice, in one sentence:** one static real mesh, uploaded as attribute-bearing
`PackedClusterPool` clusters, drawn by the existing hardware compressed-visibility compute
pipeline into a **GPU texture that is composited into one real view**, with a legacy control
frame from the same camera. No DAG cull, no streaming, no skinning, no new material system.

### Open these first

| File / function | Why |
|---|---|
| [nanite_compressed_visbuf.rs:1484](../../crates/foreplay-render/src/nanite_compressed_visbuf.rs#L1484) `HardwareCompressedVisBufPipeline::{new, execute, execute_on_device}`, output `CompressedVisBufFrameOutput` (line 296) | **The renderer base.** `new` compiles 4 compute pipelines once; `execute` runs clear → SW raster → finalize HW args → shade. Read lines 1628–2040 before changing the signature. |
| [nanite_cluster_codec.rs:668](../../crates/foreplay-render/src/nanite_cluster_codec.rs#L668) `PackedClusterPool::push_cluster` (688) | Attribute-bearing cluster source (position/normal/UV); this is the path Wave 1 chose. `DgfBlockPool` lacks attributes — do not start there. |
| [tessera.rs:1802](../../crates/foreplay-render/src/tessera.rs#L1802) `register_cluster`; [1833](../../crates/foreplay-render/src/tessera.rs#L1833) `execute_frame_plan` | The CPU orchestrator you are **replacing**, not the path to call. `register_cluster` pushes both pools; `execute_frame_plan` does CPU cull/VSM/skinning/workgraph. |
| [nanite_cluster_gpu.rs:592](../../crates/foreplay-render/src/nanite_cluster_gpu.rs#L592) `ClusterDagBuilder`; [nanite_virtual_stream.rs:731](../../crates/foreplay-render/src/nanite_virtual_stream.rs#L731) `ResidentClusterPool::service_page_faults` | Known-unwired; READ only to see what the slice deliberately defers (DAG, streaming). |
| [wgpu_backend.rs:387](../../crates/foreplay-render/src/wgpu_backend.rs#L387) `impl Default for HardwareCapabilities` (`device_type: Cpu`, line 394); `WgpuRenderDevice::new_or_fallback` | Default is the software fallback. A slice is only hardware if the receipt names the real adapter. |
| [arbor_flora_visual_render.rs:941](../../crates/foreplay-verifier/tests/arbor_flora_visual_render.rs#L941) `render_nanite_compressed_visbuf_omm_forest_and_save_png` | The working template: 1280×720, ≤2040 work items, several material IDs, OMM, writes a PNG. Test-only — read it, don't call the test a live path. |
| [polyamour_model.rs:3071–3193](../../crates/foreplay-editor/src/tabs/polyamour_model.rs#L3071) and [megawave_runtime.rs:318, 929](../../crates/foreplay-player/src/megawave_runtime.rs#L318) | The two live call sites to fix once the slice works. Today the editor's `render_3d_into_native_texture` closure is empty (~3178); its `hardware_draw_*` fields are the old uncompressed mesh arrays. |
| Destination: [unified_pipeline.rs:3081](../../crates/foreplay-render/src/unified_pipeline.rs#L3081) `render_frame_zero_copy` / [runtime.rs:808](../../crates/foreplay-player/src/runtime.rs#L808) `render_offscreen_unified_hdr` | Pick and name **one** main view for the receipt (editor `viewport_3d.rs` also uses `UnifiedSceneRenderer`). Do not call the test PNG writer "the view". |

### Slice T-A (smallest shippable)

1. Load one real authored mesh (a repo GLB through
   `foreplay_assets::glb::load_glb_or_gltf_bytes`, or the active Polyamour mesh) and chunk it
   into `GpuVisBufVertex` clusters → `PackedClusterPool::push_cluster`.
2. Build **one** `HardwareCompressedVisBufPipeline` at startup. Add a **GPU texture output**
   variant / small render pass (or copy the existing visibility resolve result into a texture)
   so the result can be composited into the chosen main view. Keep `execute()`'s CPU-vector
   return for tests only.
3. Submit the static cluster list as `work_items` (≤2048) and instances; draw the legacy
   uncompressed mesh with the same camera as the control.
4. Capture the in-app frame plus the legacy frame; record adapter name/backend/device type,
   build, scene hash, camera, command.

**Gate for T-A (all must hold):**
- the frame is visible **in the chosen app path** (test capture may also be saved);
- adapter is a real `DeviceType::DiscreteGpu`/`IntegratedGpu` (not `Cpu` fallback); wgpu error
  scope clean; record actual dispatch counts (do not use struct fields as counts);
- after warmup no new pipeline and no per-frame buffer creation; no CPU **geometry/vertex**
  readback — if the composite still copies the final RGBA to CPU, label it and do not close T-01;
- depth/payload agrees with the legacy control within a stated tolerance; non-trivial coverage;
- limits stated in the receipt: 2,048-work-item cap, fixed 7-material procedural shader, no DAG.

**Wave 1 closure gate still owed after T-A:** a real ≥1M-triangle mesh through a DAG →
GPU cull → raster → resolve → shade → main view, with actual API draw counts, zero steady-state
geometry readback, depth/ID/payload reference agreement, p95 frame no worse than the current
path, and either a second non-Apple backend pass or an explicit unsupported fallback
(completion report §Wave 1). T-A **cannot** close T-01 by itself.

### Likely blockers (checked in source)

- `execute` still reads back RGBA/depth/payload/routing staging buffers to CPU
  ([nanite_compressed_visbuf.rs:2003-2006](../../crates/foreplay-render/src/nanite_compressed_visbuf.rs#L2003))
  and has no texture/render-target output. Presentation needs a new GPU-resident output.
- `execute` allocates its uniform/storage buffers and bind groups **per call**
  (`create_buffer_init` at 1755+); `execute_on_device` constructs `Self::new(device)` every call
  (2042–2052). Neither is a persistent per-frame path (T-02).
- `MAX_COMPRESSED_WORK_ITEMS = 2048` (line 71). At ≤128 tris/cluster that is at most 262,144
  triangles per frame — the 1M-triangle gate cannot pass through this cap, and the work-item
  count is *not* a triangle count.
- Triangles that cross the near plane or exceed the SW screen extent are set to `mode = 2` and
  only counted in `hw_cluster_queue` / `hw_indirect_args`; no hardware raster pass consumes them
  (grep shows no consumer outside the file). Large/near geometry will show holes until that pass
  exists. Pick a camera/mesh that does not hide this, or implement the pass.
- The shading path is a fixed procedural 7-material shader with no texture/normal/UV material
  binding (T-07); `nanite_compressed_visbuf` reads payloads back to CPU. Don't bind MatSynth to it.
- Codec/DAG gaps: `ClusterDagBuilder` is never called by a live flow; `service_page_faults`
  changes resident-slot integers only (no page bytes/I/O); the editor discards whole-pool state
  and ignores `register_cluster`'s `Result`; the player plan is telemetry.
- `HardwareCapabilities::default()` is CPU; `new_or_fallback` can silently take it.

### Must NOT be claimed until proven

- "Tessera is drawing", "Tessera is live", "Nanite replacement", "Tessera parity/supersession".
  A test-only visbuf PNG or a GPU test under `foreplay-verifier/tests/` is not the main view.
- "GPU culling / cluster DAG / streaming / virtual shadows / GPU skinning" — none is in T-A.
- "Zero readback", "no per-frame allocation" while `CompressedVisBufFrameOutput` is a CPU
  readback and `execute` re-creates buffers each call.
- "≤3.5 B/tri", "0 B uncompressed VRAM", ">10× triangle reduction", "1M+ triangles": the DGF
  number is input-class-dependent (8×8 grid fixed −10 = 5.000 B/tri; adaptive picks −7 = 3.000),
  the other fields are struct arithmetic or capped by 2,048 work items.
- "Materials/textures work" (fixed 7-material shader, no texture bind, no MatSynth in this path).
- "W2 closure gate passed" — it isn't; only T-A is proposed here.

---

## 2. Lane L2 — Continuum persistent GPU runtime + renderer consumer (C-02)

**First slice, in one sentence:** make the existing cached `AdvancedParticlesGpuRunner` actually
**stateful** (stop re-uploading particles and resetting counters every step), add one authored
effect as input to the unified renderer's existing particle draw, and show its pixels in the
real unified view with effect-off/on captures.

### Open these first

| File / function | Why |
|---|---|
| [gpu_particles_advanced.rs:1502](../../crates/foreplay-render/src/gpu_particles_advanced.rs#L1502) `AdvancedParticlesGpuRunner`; `new` 1515; `run` 1598; `run_inner` 1617; buffers 1578–1595 | The chosen persistent runner. **`new` builds pipelines once, but `run_inner` calls `pool.write_slice("pt_p", input.particles)` and resets `pt_tr`/`pt_cnt` every call (1663–1702) — state is still CPU-authoritative.** `debug_readback` defaults false (507/536) so there's no mandatory readback, but that alone is not a persistent simulation. |
| [gpu_particles_advanced.rs:491](../../crates/foreplay-render/src/gpu_particles_advanced.rs#L491) `AdvancedParticleSimInput`; 1906–1913 WGSL (`particles`/`trail_ring`/`counters` are `read_write`) | Input struct and the compute shader glue. In-place stepping looks plausible because the WGSL bindings are RW — verify before assuming. No indirect args exist for this runner (grep). |
| [unified_pipeline.rs:827](../../crates/foreplay-render/src/unified_pipeline.rs#L827) `UnifiedRenderFrameInput`; field 850; `new` sets `particles: None` at 878; `UnifiedGpuCache.particles_runner` 2826; creation 3400; draw 4859–4980 | **The consumer already exists**: `UNIFIED_PARTICLE_HDR_WGSL` (2384) draws additive billboards + ribbon trails straight from the runner's buffers. But draw is a full-array `rpass.draw(0..count*6)` (4968–4978) — not indirect, no alive compaction; dead particles are degenerate in-shader. |
| [runtime.rs:808, 852](../../crates/foreplay-player/src/runtime.rs#L808) `render_offscreen_unified_hdr` / `unified_scene_input` | The player unified path that builds `UnifiedRenderFrameInput` and never sets `particles`. Only tests set it (`unified_pipeline.rs:8088, 8382`). This is the producer gap. |
| [continuum.rs:1958, 1969, 2011](../../crates/foreplay-render/src/continuum.rs#L1958) `ContinuumWorld`, `new`, `advance_tiers`; `flip_gpu: None` 1504, `tier2: new_cpu()` 1976 | Do **not** build on `ContinuumWorld::step_gpu` for this slice: it recreates pipelines/buffers per call, copies outputs back and has no renderer consumer. `ContinuumStepOutput` ([continuum_vfx.rs:280](../../crates/foreplay-render/src/continuum_vfx.rs#L280)) still has none. |
| [continuum_vfx.rs:2550](../../crates/foreplay-render/src/continuum_vfx.rs#L2550) `ContinuumVfxWorld::step_gpu`; its per-call pipeline/buffer creation at 829–920 and readback at 937–952 | The parity oracle to keep; not the frame path. |
| [fluid_particles_gpu.rs:4162](../../crates/foreplay-render/src/fluid_particles_gpu.rs#L4162) `FluidParticlesGpu`; live use in [hyper_draw.rs:2296](../../crates/foreplay-player/src/hyper_draw.rs#L2296) | The existing first-party live VFX. Do not touch, and do not create a third particle stack (C-19 migration is later). |

### Slice C-A (smallest shippable)

1. Add a stateful entry point on `AdvancedParticlesGpuRunner` (e.g. `step_resident`) that, after
   a one-time allocation: does **not** rewrite `pt_p` from a CPU `Vec`, does not reset
   `pt_cnt`/`pt_tr` to zero every frame, and only uploads new spawn/burst input. Keep `run()` /
   `run_with_readback()` as the parity oracle.
2. Land one authored effect as **data** (the minimal versioned `ContinuumRecipe` in `foreplay-ir`
   — a new file; no GPU structs in IR) with seed, units, count, emitter params, budget. A literal
   Rust-only constant is a spike, not "authored".
3. In `runtime.rs::unified_scene_input`, produce `input.particles = Some(...)` for that effect
   and step it once per tick from the chosen persistent runner (not `step_advanced_particles_cpu`).
   Reuse the existing HDR billboard/ribbon draw; do not add a new renderer for this slice.
4. Capture the real unified view with the effect off and on, plus a legacy control.

**Gate for C-A (all must hold):**
- visible pixels in the real unified view, effect-off/on delta recorded (frame hash, pixel diff);
- after warm-up: zero new pipelines/buffers per frame, zero `map_and_wait`/map readback in
  steady state, and no whole-particle-array CPU→GPU rewrite per frame (instrument the pool
  writes or the buffer generation);
- one-step and N-step (≥ 8) CPU/GPU parity through the shared reference, using readback only in
  the test;
- hardware adapter recorded (not the CPU fallback); sim timing recorded or explicitly
  `NOT_MEASURED` (no GPU timestamp exists in this path yet);
- 100k particles is the target; a smaller first count is allowed only as an explicitly labelled
  spike, not as a closure.

**Wave 1 closure gate still owed after C-A:** 100k live particles at 60 Hz on the target, GPU
sim p95 < 2 ms, zero per-frame shader/pipeline/buffer creation, zero steady-state `map_and_wait`,
correct **alive compaction + indirect draw**, visible pixels and before/after, one game event or
WorldField input visibly changes the result. C-A does not close C-02.

### Likely blockers

- **State is re-uploaded.** `run_inner` writes `pt_p` from `input.particles` and resets
  `pt_tr`/`pt_cnt` each call; the CPU currently owns particle state. Add a true in-place step;
  separate spawn events from the step; make sure the WGSL reads/writes the same RW buffers safely
  across frames (double-buffer if needed).
- **No compaction/indirect draw.** The runner emits no indirect args and the unified draw is full
  array. Alive/dead behaviour is in-shader; `state_meta` alive flag only hides dead vertices.
  This must be fixed for the closure gate.
- **No producer.** `UnifiedRenderFrameInput.particles` is set only in tests; `runtime.rs` never
  sets it. Profile/telemetry from the existing no-particle frame proves nothing about Continuum.
- **No recipe type.** No `ContinuumRecipe` in `foreplay-ir`; `ContinuumEmitterConfig` has no
  serde; effects are Rust structs.
- **ContinuumWorld defaults do not step the rest** (FLIP `None`, tier-2 CPU-only, VPFM only if
  seeded, no MPM). Do not present this slice as unified Tier 0–2.
- **Hardware identity.** `ContinuumWorldReceipt.used_gpu` is true when a device exists and a
  dispatch returns — not an adapter identity or a timestamp (report Appendix A).
- **Existing GPU test precedent reads back** and runs one step on 512 particles; there is no
  multi-step, pixel or timing test for this path.
- **Timing infra absent**: no GPU timestamp queries in the particle path; wall-clock dispatch
  timing is CPU-side only. Add/declare `NOT_MEASURED`.

### Must NOT be claimed until proven

- "Continuum has a persistent runtime", "zero readback", "100k at 60 Hz", "p95 GPU sim <2 ms",
  "alive compaction/indirect draw" — the runner re-uploads state and the draw is full-array.
- "Continuum consolidates Niagara / Vellum / MPM / OTiS / Tier 0–2 unified"; "100,000 live
  particles in 4.8 MB"; "2,000,000× smaller" — struct arithmetic, not measured.
- "Renderer consumer exists for Continuum": the unified pipeline's particle input is an
  `AdvancedParticlesGpuRunner` consumer with a test-only producer, not a Continuum consumer.
- "Used GPU = hardware" (receipt is not adapter identity).
- "A test render is the main view."

---

## 3. Lane L0 — REA evidence ledger

**First slice, in one sentence:** one machine-readable source manifest for one declared boundary
plus a claim-ledger skeleton covering every family in §2, validated fail-closed by a stdlib
script; **no row may say verified** until observed evidence and a runtime gate exist.

### Open these first

| File | Why |
|---|---|
| [completion report §3.3](../../docs/design/continuum-tessera-rea-completion-report.md#L171) | The exact required row fields and the six closure rules; this is the schema source of truth. |
| [completion report §3.2](../../docs/design/continuum-tessera-rea-completion-report.md#L158) | Declared boundary scale: Nanite shaders 61 files/~29,520 lines; Nanite renderer C++ 40 files/~31,031 lines; Niagara 4,140 files; NiagaraFluids 551 files; SimCaching 53; NiagaraNanite 63; UE 5.9.0 CL 61469031. Re-measure, don't trust. |
| New: `docs/ports/convergence/rea/README.md`, `source_manifest.json`, `continuum-tessera-ledger.json` (directory does **not** exist) | The deliverable. Do not copy UE source; store relative paths + hashes. |
| [scripts/verify_matsynth_trim_evidence.py](../../scripts/verify_matsynth_trim_evidence.py) | Working precedent for a stdlib-only manifest checker ("OK, 86 files checked"). |
| `docs/persona/city-crowd-reference-rea-evidence.json` | An actual exported REA evidence bundle shape (`evidence_id`, records, providers…): evidence IDs must come from a real bundle; never hand-write `ev_…`. |
| [verifier lib.rs:250](../../crates/foreplay-verifier/src/lib.rs#L250) `VerificationReceipt` | Only three fields today; this is what the L8 gate must extend. |

### Slice L0-A (smallest shippable)

1. Write the ledger schema + README (fields from §3.3), and one row per declared family —
   T-01…T-18, C-01…C-19, P-01…P-08, M-01…M-13 — each with an owner, a target Rust symbol/test,
   state (`missing`/`unknown` is fine), coverage and unknowns. No verification claims yet.
2. Build `source_manifest.json` for **one** boundary only — the 40-file Nanite renderer C++
   directory is the smallest of the large ones. Pin `UE 5.9.0 CL 61469031`, enumerate every file
   (relative path, bytes, lines, SHA-256, kind), and give every file a disposition
   (`unread` is honest; `out-of-scope` needs the recorded approval). Confirm the count you get
   against the report's 40 before publishing a total.
3. Commit `scripts/verify_continuum_tessera_rea_ledger.py` (exit non-zero): duplicate/missing
   entry ids; missing owner; row missing target symbol/test; `verified` without an evidence id
   and runtime gate receipt; required unknown still open; manifest file without disposition;
   family row absent; coverage total ≠ manifest total. Print counts.
4. Seed only the rows that have real, citable evidence today (e.g. the Wave A DGF/fntc/TPS
   results with their exact commands and test names), as `observed`/`partial` — not `verified`.

**Gate for L0-A:** verifier passes on the delivered files and fails on a deliberately broken copy
for each rule above; the one boundary has 100% dispositions and its totals match the manifest;
the ledger shows zero `verified` rows and zero orphan targets. Do not attempt all 4,000+ Niagara
files in the first slice.

### Likely blockers

- No source manifest or ledger exists; the UE tree path is local-machine state and may not be
  present in CI → the manifest must be committed so verification doesn't need UE.
- Pin drift: UE version/CL and the Foreplay commit must be recorded; a source/target change
  reopens rows.
- Decide evidence-ID provenance before writing rows (exported REA bundle vs deterministic
  manifest hash). Invented `ev_` ids would be a truth regression.
- Existing prose audits are not coverage: a cited symbol or a passing unit test is not a claim.
  UE reading is `derived`/`inferred`, never `observed` runtime evidence.
- The ledger gate belongs in CI (L8); until then it is a script, not enforcement.

### Must NOT be claimed until proven

- "REA port complete", "every feature family dispositioned", "source coverage complete"; file
  counts are surface, not semantics.
- `verified` / `superseded` from source reading, a unit test, or a design note. "Superseded"
  needs a named replacement row + evidence.
- Any `ev_…`/`unk_…` id not backed by a real exported evidence record.
- Clean-room boundary: cite names/paths/line ranges/equations/measurements; no UE code or assets.

---

## 4. Lane L8 — CI and performance gates (P-05, P-08)

**First slice, in one sentence:** replace the three-field receipt with a fail-closed receipt that
can say `PASS | FAIL | SKIPPED_UNAVAILABLE` **and fail a GPU claim when no hardware adapter is
present**, add one test workflow that runs it, and record one honest `NOT_MEASURED` scorecard row
for Tessera and one for Continuum.

### Open these first

| File | Why |
|---|---|
| [.github/workflows/release.yml](../../.github/workflows/release.yml) | The **only** workflow: tag/dispatch builds packages; no test job, no GPU. |
| [verifier lib.rs:250](../../crates/foreplay-verifier/src/lib.rs#L250) `VerificationReceipt`; report row P-05 | The receipt has only three fields; the report records that GPU tests can early-return and the verifier can keep `invariants_held: true` when the adapter is absent. |
| [megawave_suites.rs:2475](../../crates/foreplay-verifier/src/megawave_suites.rs#L2475) `megawave_all_nine_suites_pass_100_percent`; `crates/foreplay-sim/tests/causal_ecs_tps_bench.rs` | The existing pass gate (845.54 s integrated run). Use for the CPU job, not as proof of GPU work. |
| [scorecard.rs:67–103](../../crates/foreplay-verifier/src/scorecard.rs#L67) `ForeplayScorecard` | Has no Tessera or Continuum rows (grep). Add them. |
| [continuum.rs:1941, 2060](../../crates/foreplay-render/src/continuum.rs#L1941) `used_gpu` | Not adapter identity or a timestamp. |
| [scripts/verify_matsynth_trim_evidence.py](../../scripts/verify_matsynth_trim_evidence.py) plus the manifests under `docs/design/matsynth-*` | Existing receipt/hash pattern to copy. |

### Slice CI-A (smallest shippable)

1. Add a required-check receipt type in `foreplay-verifier` (new module, e.g.
   `required_gate.rs`): check name, status, skip reason, adapter name/backend/device type,
   `is_hardware`, build SHA, command, UTC timestamp, evidence SHA-256. A helper that returns a
   hard FAIL / `NOT_MEASURED` when a GPU-required check has no hardware device. Apply it first to
   the new gates; do not silently flip every existing suite.
2. Add `.github/workflows/verification.yml`: one CPU job running the cheap deterministic checks
   (evidence script; `cargo test -p foreplay-ir --lib trim_sheet`; `cargo test -p foreplay-render
   --lib -- tessera continuum`; the target verifier test), and one GPU-required job on a
   **self-hosted GPU runner label** that fails if no hardware. Mark both required in branch
   protection only when they exist (document it; workflow alone is not enforcement).
3. Add the first two scorecard rows (Tessera T-01, Continuum C-02) with `NOT_MEASURED` verdicts
   and required fields (scene/asset hash, baseline, host tier, metric + CI, raw receipt hash).
4. **Baseline before optimizing:** one existing live scene + one legacy control on the target
   16 GB Apple Silicon Mac — adapter/build/resolution/settings/seed, 5 runs × ≥1,000 frames after
   warmup, p50/p95/p99 GPU time (or explicit "timestamp query unavailable"), CPU, resident
   memory, draw calls, upload/read bytes, fallback state; raw per-frame JSONL + manifest.

**Gate for CI-A:** a forced no-adapter run makes the GPU-required check fail (not skip/pass);
a PASS receipt contains all fields and names a hardware adapter; the workflow runs on a PR and
the CPU job is green; the scorecard has the two `NOT_MEASURED` rows; the baseline manifest exists
with raw JSONL and hash. Only after a required GPU check actually runs may anyone say
"CI enforces the GPU gates".

### Likely blockers

- GitHub-hosted runners have no GPU; a self-hosted GPU runner (this Mac or another) is required
  and may not exist / be online. Until then the honest state is `NOT_MEASURED`, not green.
- wgpu timestamp queries need `Features::TIMESTAMP_QUERY` (and backend support); this path has no
  timing instrumentation yet. Record `unavailable` rather than inventing ms.
- The full gate is ~845 s and builds are multi-minute → split fast PR checks from nightly full
  runs; at most two concurrent Cargo builds, lane-specific `CARGO_TARGET_DIR` (plan §7.2).
- Many existing GPU tests return early without a device and the verifier can still say
  `invariants_held: true`. Fixing the pattern suite by suite is the work.
- `ForeplayScorecard::run_all` has five unrelated metrics; no Tessera/Continuum rows (grep).
- `used_gpu` is not hardware identity; "elapsed_ms"/wall clock is not a GPU timestamp.
- CPU-lane evidence script is Python and outside `cargo test` — wire both.

### Must NOT be claimed until proven

- "CI is green / gates enforced" without a real GPU-required check and branch protection;
  release packaging is not a test gate.
- "Skipped = pass"; "CPU fallback = hardware".
- "Measured VRAM / frame time / GPU ms" from struct arithmetic or CPU wall time; "TPS gate holds
  everywhere" from one host's median-of-7 run (it is a recorded variable result; 7606–9480 before
  the fix, median 64375.8 after on this host).
- "Performance improvement" from any Wave A measurement (none was measured as a comparison).

---

## 5. Reconciliation after DGF / fntc / TPS

DGF 5.0 B/tri, fntc 11.26×, and the CausalEcsWorld TPS gate are no longer blockers. What still
remains from the main plan:

| Family | State today | Next lane |
|---|---|---|
| **Tessera T-01…T-18** | All open. T-03 is *partially* advanced: adaptive exponent fallback makes the 8×8 grid 3.000 B/tri at exponent −7 (fixed −10 still 5.000), but the 1,000-mesh corpus / combined p99 / attribute-stream gate is still owed. T-06 routing improved in source (`mode=2` queue) but no consumer draws it. | L1 starts T-01; T-02/04/05/06/07 are the blockers inside it |
| **Continuum C-01…C-19** | All open. No authored recipe, no persistent state path, no producer for the existing unified particle draw, no FLIP/Vellum/etc. in `ContinuumWorld`, no renderer coverage for Continuum. | L2 starts C-02; `C-01` recipe is a dependency |
| **Product/tooling P-01…P-08** | All open. No `ContinuumRecipe`/`TesseraGeometryRecipe` in `foreplay-ir`; no cook artifact; no single owner; no test/GPU CI; legacy node/export paths; no scorecard rows. | L6 (separate lane), L8 for P-05/P-08, L0 for P-01/P-03 ledger rows |
| **Texture M-01…M-13** | M-01 fixed (height lineage, test). M-02/M-03 landed as schema + validators (authored rectangles: 12 regions, 768 px/m, 100% within ±5%); M-04 foil adapter landed, not wired. M-05 partial: per-region mip-tail contract/336 PNGs, **zero-gutter atlas not repacked**. M-06…M-13 open (layer stack, bake, material path, POM, variation, proof harness, budgets, weather). | separate trim lane; M-05 gutter is still an explicit blocker |
| **R3 relief parity** | Not fixed; 24 lobes best 0.818789 SSIM; candidate cause needs render-shader work. | relief owner, outside this brief |
| **R5 / R6** | Not delivered in Wave A (mesh/AO/POM proof; external reference + dense truth). | separate Wave B agents |
| **Wave 0 items** | Ledger/manifest missing; fail-closed verifier missing; benchmark baseline missing; corrected claims exist only in prose (no machine-checkable claim register). | L0 + L8 |
| **Waves 2–5** | Not started (Tessera core coverage, Continuum core coverage, matched supersession campaign, productize/retire). | after L1/L2 pass their first gates |

**Explicitly not a result:** every "target" figure in the completion report (§Wave 1 gates, §4
protocol, §6.5 quality thresholds) remains a proposal until a calibrated, pre-registered run
stores its receipt. The only recorded numbers are the Wave A test outputs quoted in §0.

---

## 6. Order, ownership and stop conditions for this wave

1. **Lanes in parallel (one writer each):** L1 owns `tessera.rs` + the visbuf path; L2 owns
   `continuum*.rs` / `gpu_particles_advanced.rs` / the unified particle consumer; L0 owns
   `docs/ports/convergence/rea/**`; L8 owns workflow + receipt/scorecard files. The lead owns
   interfaces, merge and closure decisions; shared manifests (`Cargo.toml`, `Cargo.lock`) change
   only through the lead. Do not dispatch L5/L7/L9 before the slices have receipts (plan §7.3).
2. **Batch discipline:** lane-specific `CARGO_TARGET_DIR`; max two Cargo builds at once; one
   owner per file; record base commit, diff, exact commands, hashes, skipped hardware and new
   unknowns. A lane without a receipt is not "done".
3. **Stop conditions:** if either slice cannot produce a visible pixel without a CPU geometry
   readback, stop adding features to that system and fix the path (report §Wave 1 exit gate).
4. **Closure rule:** a ledger row moves to `verified` only with observed evidence, a passing
   runtime gate on the named hardware/path and no open high-severity unknown. Anything not
   measured is `unknown`/`NOT_MEASURED`, never passed.
5. **Next wave's first question to answer with a receipt:** which single view was chosen for
   each slice (editor viewport / player unified HDR path), what was the hardware, what was the
   scene hash, and which claim is still explicitly not made.
