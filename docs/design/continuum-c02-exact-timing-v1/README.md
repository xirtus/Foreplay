# Continuum C-02 exact-production timing — Wave L G4m

**Date:** 2026-12-22 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave L **G4m**
(C-02 exact-production timing: measure the real 100k recipe on the `PlayerRuntime` path with
native Metal timestamps)

**Status: timing proof PASS — 20/20 checks** in [receipt.json](receipt.json). **No C-02 gate is
closed by this run: G2 FAIL, G3 FAIL.** The C-02 gate dossier, scorecard and closure board were
not edited.

## Verdict

| gate | result | evidence |
|---|---|---|
| **G2 — 100k particles 60 Hz** | **FAIL (still)** | The exact recipe now measures with **100,000 alive at step 1 → 47,420 at step 24**, dt = 1/60 s, trail 8, sections 6, seed 1337, via `PlayerRuntime`. But this 192×192 `render_offscreen_unified_hdr` (BlockingCapture) path has **cpu_wall p50 247.13 ms / p95 586.11 ms** against a 16.666668 ms budget. No presented / swapchain / zero-copy frame was measured. |
| **G3 — p95 GPU sim < 2 ms** | **FAIL** | `particle_step` stage-bundle busy union, pooled over **72** measured enabled frames (3 rounds × 24 steps): **p50 3.158501 ms, p95 3.591958 ms** — 1.80× the 2 ms threshold. Including the particle draw: p95 **11.221250 ms**. |

The previous `particle_step` p95 (1.146875 ms) was measured on a different workload — 90,000
alive, trail 2, 1 ribbon section, seed 20261221 through the direct `UnifiedSceneRenderer`
capture — and does not transfer to the production recipe. With the exact recipe the gate metric
now fails on its own definition too.

## What changed vs G4i

| | G4i native timing ([README](../continuum-gpu-timing-native-v1/README.md)) | **this proof (G4m)** |
|---|---:|---:|
| alive at first measured frame | 90,000 | **100,000** (step 1) |
| alive at last measured frame | 0 | **47,420** (step 24) |
| capacity | 100,000 | 100,000 |
| trail_capacity | 2 | **8** |
| ribbon sections | 1 | **6** |
| seed | 20261221 | **1337** |
| frame API | `UnifiedSceneRenderer::capture_frame_with_blocking_readback` | **`PlayerRuntime::render_offscreen_unified_hdr`** |
| frame path | direct renderer | **`PlayerRuntime` → `unified_scene_input` → `ContinuumParticleProducer::frame_input` → cached `UnifiedSceneRenderer` → `step_resident`** |
| measured on frames | 357 (3 × 119, after 1 warm-up) | **72** (3 fresh `PlayerRuntime` rounds × 24 enabled steps) |
| scene / config | minimal dark direct renderer config | **same `IrScene` + default `UnifiedPipelineConfig` as the 100k runtime proof** |
| extra GPU stage | — (SSGI/SSR disabled in `minimal_dark_config`) | **`screen_space_gi_ssr`** (runtime default config enables SSGI+SSR) |
| pure GPU proof run | PASS 16/16 | **PASS 20/20** |

The `IrScene` is identical to
[continuum_100k_runtime_proof.rs](../../../crates/foreplay-player/src/bin/continuum_100k_runtime_proof.rs)
(`EffectStage`, `FloorSlab`, `Key` directional light with shadows off, `ProofCamera`), built
from the validated recipe
[continuum.ember_shell.runtime_100k.v1.json](../continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json)
(sha256 `8e8b1c6e27529bc35209f63853657496103b76380c02d7b5fc23117897e5696e`), with the same
production producer and the same `render_radius_scale = 0.16`.

## Headline numbers (ms, nearest-rank, pooled n = 72 unless noted)

Stage busy union = union of the `[GPUStartTime, GPUEndTime]` windows of all command buffers
assigned to that stage (Metal command-buffer granularity). `cpu_wall_ms` is the wall time of
`render_offscreen_unified_hdr` only, including its BlockingCapture pixel readback.

| measure | p50 | p95 | max | min |
|---|---:|---:|---:|---:|
| **particle_step** stage bundle | **3.158501** | **3.591958** | 6.064419 | 2.866208 |
| surface_overlay stage bundle | 6.542999 | 7.629291 | 8.421459 | 3.879792 |
| surface_overlay pass-only CB | 6.504416 | 7.577667 | 8.387500 | 3.841542 |
| screen_space_gi_ssr | 0.801334 | 0.888748 | 0.935956 | 0.462416 |
| geometry_shadows | 0.314874 | 0.454666 | 3.317209 | 0.275793 |
| deferred_lighting | 0.128251 | 0.142375 | 0.153749 | 0.117918 |
| hdr_resolve_and_tonemap | 0.059457 | 0.061584 | 0.065583 | 0.034709 |
| **particle_step + surface_overlay** | 9.654083 | **11.221250** | 14.421375 | 6.749167 |
| **total GPU busy union** (all CBs) | **11.059082** | **12.493292** | **15.342208** | 7.999460 |
| total GPU envelope (idle-inclusive) | 167.671458 | 290.394542 | 541.740375 | 71.115125 |
| cpu_wall (render call, incl. pixel readback) | **247.130791** | **586.110292** | 1032.193833 | 114.628041 |

**Steady window (steps 2..24, n = 69):** `particle_step` p50 **3.157834** / p95 **3.411376** ms;
`surface_overlay` p50 6.524083 / p95 7.547458 ms; sim+draw p50 9.652209 / p95 10.897749 ms;
total GPU busy union p50 11.048248 / p95 12.172042 ms; `cpu_wall` p50 240.724666 / p95
392.073708 ms.

**Alive:** step 1 = **100,000**, step 24 = **47,420** (p50 81,913, min 47,420, max 100,000);
the GPU-compacted alive count equals the independent seed-lifetime predicate on **all 72**
measured frames. At every step the GPU-written indirect args are consistent; the alive/trail
index lists are strictly ascending and in range.

### Per-round reproducibility (particle_step busy ms)

| round | p50 | p95 |
|---|---:|---:|
| 0 | 3.144708 | 3.435001 |
| 1 | 3.171667 | 3.473043 |
| 2 | 3.157834 | 3.591958 |

p50 spread **1.008573×**, p95 spread **1.045693×** (gates ≤2.0 / ≤3.0). Each round is a fresh
`PlayerRuntime`, and all three reproduce the same alive series and the same final HDR hash
`15359df131510a7ec732bdbbace9d09f82d06e436b6a51c267a462e2b9d5e174`, which is also the on-frame
HDR hash recorded by the C-02 100k runtime receipt. Every measured frame has 79 Metal command
buffers; 22 distinct labels occur and all are classified.

## Gate detail

### G3 — p95 GPU sim < 2 ms — FAIL

Gate metric used: the **`particle_step` stage bundle** (same definition the G4i proof and the
C-02 dossier used for “GPU sim”): all command buffers of its submit — `cs_particles_step_pass`,
`cs_consume_sub_emitters_pass`, `cs_compact_block_counts_pass`, `cs_compact_scan_blocks_pass`,
`cs_compact_scatter_pass`, `cs_build_trail_geometry_pass`, `cs_reset_sub_step_counters_pass` —
plus the wgpu-internal bookkeeping CBs belonging to that submit, measured as the union of their
`MTLCommandBuffer.GPUStartTime..GPUEndTime` windows.

* **p95 = 3.591958 ms > 2 ms → FAIL** (p50 3.158501 ms, max 6.064419 ms).
* Steady-only subset (steps 2..24): p95 **3.411376 ms** — still FAIL.
* The three round p95s are 3.435001 / 3.473043 / 3.591958 ms (no single round passes).
* If “GPU sim” is instead read to include the particle draw (`surface_overlay`):
  per-frame `particle_step + surface_overlay` p95 = **11.221250 ms** (FAIL); the overlay stage
  alone is p95 7.629291 ms (also > 2 ms). Every plausible definition fails now.
* The whole-frame total GPU busy union is p95 12.493292 ms (max 15.342208 ms), below the 16.67
  ms budget as GPU-busy time, but the delivered frame wall is far above it (see G2).

Why it rose: this is the production recipe's workload — 100,000 alive at the seed, trail
capacity 8 and 6 ribbon sections — which adds roughly 6× the ribbon/trail geometry work over the
G4i 90k / trail-2 / section-1 series. The measured ratios to the old numbers are particle_step
p95 3.13×, overlay p95 2.84×, total busy p95 2.94×.

### G2 — 100k particles 60 Hz — FAIL (still)

What this run *does* establish for G2: the exact production recipe and runtime path run with
**100,000 alive at step 1**, dt = 1/60 s (0.016666668) for 24 enabled steps to 47,420 alive,
with 24 distinct HDR states per round, and deterministic replay across three fresh runtimes.

What it does not establish: a 60 Hz **frame**. This proof times the same
`PlayerRuntime::render_offscreen_unified_hdr(192, 192)` BlockingCapture call as the 100k runtime
receipt, so:

* `cpu_wall_ms` (the delivered render call, including the blocking HDR/RGBA readback) is
  **p50 247.13 ms / p95 586.11 ms** — **14.8× / 35.2×** the 16.666668 ms budget.
* Total GPU busy union p95 is **12.493292 ms** and every one of the 72 measured frames is under
  16.666668 ms by the GPU-busy-only measure (max 15.342208 ms), but that excludes the CPU
  readback stalls and still is not pacing: the idle-inclusive GPU envelope is p50 167.67 ms /
  p95 290.39 ms, and the measured frame wall is > 100 ms even at its fastest (min 114.63 ms).
* No swapchain/present command buffer exists in this measurement
  (`render_windowed_raster` / zero-copy path not exercised), so no 60 Hz claim can follow.

This is consistent with (and numerically no better than) the C-02 100k runtime README's
`cpu_wall` p50 140.74 ms / p95 242.25 ms, which the dossier already scored as not 60 Hz. The
absolute wall in this run is higher than that receipt (247/586 ms); the host was concurrently
running other agents' builds/proofs, and CPU wall is sensitive to host load. Neither verdict
depends on it: the GPU-busy measure is unaffected by CPU scheduling, and the 60 Hz budget is
missed by more than an order of magnitude either way.

## Method

```
PlayerRuntime::new(proof_scene())                       // same 4-node IrScene as the 100k runtime proof
PlayerRuntime::attach_continuum_particle_effect(producer) // producer from the exact recipe JSON
  3 x (step_frame(1/60) + render_offscreen_unified_hdr)    // effect OFF: warm renderer caches
PlayerRuntime::set_continuum_particle_effect_enabled(true)
for step in 1..=24:
    PlayerRuntime::step_frame(1/60)
    boundary = continuum_metal_timing::mark()
    out = PlayerRuntime::render_offscreen_unified_hdr(192, 192)
        -> unified_scene_input -> ContinuumParticleProducer::frame_input
        -> WgpuRenderDevice::render_scene_unified_hdr
        -> cached UnifiedSceneRenderer -> cached AdvancedParticlesGpuRunner::step_resident
    wait_complete_since(device, boundary, 5 s)
    records = take_since(boundary)                    // classify stages, compute unions
    harness verification: particle_compaction_readback_with_device -> alive + args
    take_since(0)                                      // drop readback CBs, never timed
```

* **Exact recipe.** The binary `include_str!`s the 100k recipe JSON and validates it (format 1,
  `particle_count == budget.particle_cap == 100000`, tier `target_100k_60hz`, trail 8, sections 6,
  seed 1337, 100000×64 B seed state + 100000×8 trail slots). The recipe file on disk must hash to
  the embedded bytes. There is no retuned config in this proof.
* **Exact runtime path.** Producer attach/enable, `step_frame`, and
  `render_offscreen_unified_hdr` are the same public `PlayerRuntime` calls the 100k runtime
  proof made. No renderer API was called directly, and no renderer/runtime code was modified.
* **Warm-up.** 3 effect-off frames per round, exactly as in the 100k runtime proof. Off frames
  contain no particle-stage labels (`cs_particles_step_pass`, `cs_build_trail_geometry_pass`,
  `unified_gdshader_particle_pass`) and no resident runner exists before enable.
* **Native timestamps (reused interposition).** `continuum_metal_timing` is the G4i proof-local
  Objective-C interposition on the two `MTLCommandQueue` command-buffer factories installed on
  the production runtime's `wgpu::Queue` (`MTLCommandQueue` subclass
  `AGXG17GFamilyCommandQueue`). Every returned `MTLCommandBuffer` gets the proof's
  `addCompletedHandler:` block, which reads `GPUStartTime` / `GPUEndTime`, `label`, `status` and
  `error` from Metal itself. **No wgpu timestamp query / `QuerySet` / `write_timestamp` is created.**
  The hook is installed once per process (before any measured frame) and is class-method based,
  so the fresh `PlayerRuntime` in each of the 3 rounds is covered.
* **Boundary.** `mark()` is taken after `step_frame` and immediately before the render call;
  `take_since(boundary)` contains only that render's command buffers. `cpu_wall_ms` is measured
  around `render_offscreen_unified_hdr` only (same convention as the 100k runtime receipt);
  `step_frame` CPU work is outside it. `wait_complete_since` runs after the wall stopwatch.
* **Alive readback.** The GPU-compacted alive count / indirect args come from the same
  verification-only `particle_compaction_readback_with_device` the 100k runtime proof uses. It
  happens **after** the `take_since(boundary)`, its command buffers are drained with
  `take_since(0)`, and it is never part of a timed frame. The frame-path compaction-readback and
  indirect-arg-CPU-upload deltas are 0 on all steady steps.
* **Stages.** Same five-stage classification as G4i plus one stage this runtime path adds:
  `screen_space_gi_ssr` = `cs_hiz_init_pass`, `cs_hiz_downsample_pass`,
  `cs_visibility_bitmask_gi_pass`, `cs_hiz_ssr_pass`, `cs_ssr_temporal_resolve_pass`. It exists
  because the production default `UnifiedPipelineConfig` enables SSGI+SSR, which G4i's
  `minimal_dark_config` explicitly disabled. All 22 command-buffer labels seen across 72 frames
  map to one of the six stages or a wgpu-internal CB; none are unclassified.
* **Stage overlap.** On 6 of 72 frames the `geometry_shadows` bundle begins before the
  `particle_step` bundle's last GPU end (the runtime path does not put a blocking readback
  between every-stage submit the way the G4i direct capture did). Each stage number is still its
  own union of command-buffer GPU windows, but **stage busy unions must not be summed**, and
  `total_gpu_busy_union_ms` is the union over **all** command buffers, not the sum of stages.
  Per-frame per-stage GPU start/end positions are in [series.json](series.json).
* **Percentiles.** Nearest-rank over the pooled sorted samples: p50 = sorted[ceil(0.5·n)−1],
  p95 = sorted[ceil(0.95·n)−1]. Pooled n = 72 for the headline; the steady subset excludes
  step 1 (the seed frame) and has n = 69.
* **Round protocol.** 3 independent rounds, each a fresh `PlayerRuntime` with the same proof
  scene/producer, 3 off warm-up frames, 24 enabled steps. Round 0 installs the timing hook;
  rounds 1–2 reuse the class-level interposition. All rounds end at tick 27, alive 47,420 and
  the same final HDR hash.

## Checks — 20/20 PASS

Measurement trust / exact-path checks in [receipt.json](receipt.json):

`exact_production_100k_recipe`, `metal_backend_and_hardware_adapter`,
`native_metal_command_buffer_hook_installed`, `no_wgpu_timestamp_queries_used`,
`runtime_path_is_production_player_runtime`,
`alive_first_is_100000_and_matches_seed_predicate`, `alive_compaction_and_args_consistent`,
`seed_frame_uploads_100k_state_once`, `steady_frames_no_state_upload_or_counter_reset`,
`steady_frames_zero_gpu_allocations`, `all_command_buffers_completed_successfully`,
`gpu_times_are_fresh_not_stale`, `stage_union_and_envelope_are_consistent`,
`all_labels_classified`, `every_measured_frame_has_particle_step_and_overlay_stages`,
`gpu_clock_advances_between_frames`, `gpu_envelope_within_cpu_wall`,
`kernel_scheduling_fields_are_distinct_from_gpu_window`,
`multi_round_stability_bounded_spread`,
`independent_rounds_reproduce_identical_state_and_frame`.

Key facts behind those checks: adapter Apple M5 / Metal / `IntegratedGpu`,
`hardware_accelerated = true`; every measured command buffer completed with status
`MTLCommandBufferStatus(4)`, error `None`, GPU start > 0 and end ≥ start; the GPU times read at
creation were 0.0 for every CB (fresh, not stale); the GPU clock advances between consecutive
frames; the whole-frame GPU envelope is ≤ the `render_offscreen_unified_hdr` CPU wall on every
frame; stage union ≤ command-duration sum and envelope ≥ union; `kernel*` fields (CPU scheduling
times) are recorded only as ordering evidence, never used as GPU time. Seed step uploads
100,000×64 = 6,400,000 B state and 12,800,000 B trail ring once; steps 2..24 upload zero state/trail
bytes, do zero counter resets/seeds, one resident step + one uniform upload, and allocate zero
buffers/textures/bind groups. Alive at step 1 = 100,000; step 24 = 47,420; all 72 frames match the
independent seed-lifetime predicate; GPU indirect args consistent on all 72 frames.

Sanity signal: per-frame `alive` correlates strongly with `surface_overlay` busy (Pearson
r = 0.973 over 72 frames) but weakly with `particle_step` (r = 0.357) — the particle-step bundle
in this recipe is capacity/trail-sections dominated, so it does not scale strongly with the
narrow 100k→47k alive range. That is reported, not used as a trust gate; the timer's
work-response was separately established by G4i's capacity ladder and synthetic compute ladder.

## What this is not

* **Not C-02 closure, and no gate dossier edits.** [C-02 closure gates](../continuum-c02-closure-v1/gates.json)
  and [README](../continuum-c02-closure-v1/README.md) still say NOT CLOSED; this proof only
  supplies numbers for G2/G3. It does not resolve G1, G4, the WorldField criterion, or the
  windowed/presented path.
* **Not a presented frame.** This is the 192×192 offscreen BlockingCapture `PlayerRuntime`
  entrypoint, same as the 100k runtime receipt. `render_windowed_raster` and the new
  readback-free zero-copy path were not measured here; they are the subject of board item G4n.
* **Not cross-GPU/cross-backend.** One host: Apple M5 / Metal / macOS 27.0.1 (wgpu 30.0.2 on
  this host exposes METAL only).
* **Not per-dispatch GPU time.** Granularity is an `MTLCommandBuffer`; a stage's union covers
  its command buffers. GPU idle gaps from CPU readbacks are excluded from busy union, counted by
  the envelope but not GPU time. `cpu_wall_ms` includes BlockingCapture pixel readback, and the
  harness alive readback is excluded (it happens after the boundary).
* **Not a steady 100k-live loop.** 100,000 alive holds for steps 1–7 and the recipe then decays
  to 47,420 at step 24 (the same authored recipe as the 100k runtime proof).
* **Not a claim about the earlier 90k numbers.** Those remain valid G4i evidence for that
  workload; they are not the production recipe.

## Files

* [README.md](README.md) — this document.
* [receipt.json](receipt.json) — status (pass), 20/20 checks, recipe identity, adapter, hook
  install facts, per-stage and total aggregates, per-round rows, gate evaluation (G2/G3).
* [series.json](series.json) — per-frame per-stage GPU busy union, envelope, sum, record counts,
  GPU start/end positions, label counts, alive/args, residency/compaction/alloc deltas, HDR hash.
* [manifest.json](manifest.json) — sha256/bytes for receipt/series and the source files
  (proof binary, timing module, runtime, producer, renderer, recipe, prior proofs).
* [continuum_c02_exact_timing_proof.rs](../../../crates/foreplay-player/src/bin/continuum_c02_exact_timing_proof.rs)
  — new proof binary (macOS-only).
* Reused unchanged: [continuum_metal_timing.rs](../../../crates/foreplay-player/src/continuum_metal_timing.rs),
  [continuum_gpu_timing_native_proof.rs](../../../crates/foreplay-player/src/bin/continuum_gpu_timing_native_proof.rs),
  [continuum_100k_runtime_proof.rs](../../../crates/foreplay-player/src/bin/continuum_100k_runtime_proof.rs).
  No renderer or runtime source was changed by this proof.

Recorded base commit: `5815225421b97892aeb161528f0eb1498be9fd9f` (Round 62). Source hashes at the
run are in [manifest.json](manifest.json).

## Commands

```bash
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
export CARGO_TARGET_DIR=/tmp/foreplay-c02-exact-timing-target

cargo build -p foreplay-player --bin continuum_c02_exact_timing_proof
/tmp/foreplay-c02-exact-timing-target/debug/continuum_c02_exact_timing_proof \
    --out docs/design/continuum-c02-exact-timing-v1 --rounds 3 --steps 24 --size 192 --repo-root .

# quick single-round diagnostic (fails only the >=3-round stability check)
/tmp/foreplay-c02-exact-timing-target/debug/continuum_c02_exact_timing_proof \
    --out /tmp/c02-exact-diag --rounds 1 --steps 24 --size 192 --repo-root .
```

Observed: exit 0, `status=pass checks=20/20`; G2 FAIL (`cpu_wall` p50 247.13 / p95 586.11 ms
vs 16.666668 ms), G3 FAIL (`particle_step` p95 3.591958 ms vs 2 ms). The full run took about a
minute on this host; the isolated target directory builds the workspace from scratch (the first
build took ~12 min with several other agents active).
