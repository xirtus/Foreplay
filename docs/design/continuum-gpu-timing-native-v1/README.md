# Continuum GPU timing native v1 — Wave J G4i

**Date:** 2026-12-22 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave J **G4i**
(native Metal command-buffer timing for the 100k Continuum particle path)

**Status: PASS — 16/16 checks** in [receipt.json](receipt.json). wgpu timestamp queries are
not used: a proof-local Objective-C interposition on the real `MTLCommandQueue` reads Metal's
own `MTLCommandBuffer.GPUStartTime` / `GPUEndTime` for every command buffer wgpu submits.

Headline (100k capacity, 90,000 alive seed decaying to 0, 192×192, 3 rounds × 119 measured
frames = 357 on frames, same scene/seed as G4g v2; all ms):

| measure | p50 | p95 |
|---|---:|---:|
| **surface_overlay** stage bundle (GPU busy union) | **1.4620** | **2.6903** |
| surface_overlay pass only (`unified_gdshader_particle_pass` CB) | 1.4228 | 2.6488 |
| particle_step stage bundle (step + sub-emitters + compaction + trail) | 1.0713 | 1.1469 |
| total GPU busy union, whole on-frame | 2.9826 | 4.2475 |
| off control, total GPU busy union | 0.4191 | 0.4765 |

Alive count vs surface_overlay busy: Pearson **r = 0.9666** over the 357 measured on frames
(0.9631 over the 345 alive>0 frames). Three-round p50 spread **1.030×**, p95 spread **1.019×**.
Scale ladder (capacity 1k/10k/100k): surface_overlay p50 **0.0915 / 0.3114 / 2.5657 ms**.
Synthetic compute ladder (262,144 threads, 1/64/1024/16384 iterations): **0.0243 / 0.4708 /
3.8557 / 30.6195 ms**. The same numbers with full per-frame detail are in
[receipt.json](receipt.json) (aggregate, rounds) and [series.json](series.json) (per-frame).

Authority: [closure board](../continuum-tessera-closure-board.md) · why the wgpu path is
unusable: [continuum-gpu-timing-v1](../continuum-gpu-timing-v1/README.md),
[continuum-gpu-timing-v2](../continuum-gpu-timing-v2/README.md) · indirect scale context:
[continuum-indirect-scale-v1](../continuum-indirect-scale-v1/README.md) ·
proof: [continuum_gpu_timing_native_proof.rs](../../../crates/foreplay-player/src/bin/continuum_gpu_timing_native_proof.rs) ·
module: [continuum_metal_timing.rs](../../../crates/foreplay-player/src/continuum_metal_timing.rs).

## 1. Why a native path

The two earlier timing waves showed that `wgpu::QueryType::Timestamp` pass-boundary samples on
this Apple M5 / macOS 27.0.1 host go stale/inverted even after a persistent shared query set,
disjoint per-frame ranges, completion-await + double bit-identical re-resolve (v2: 15/18
checks, `status: fail`, two inverted pairs survived eight post-completion re-resolves, and the
accepted values did not correlate with alive work at r ≈ 0). Those numbers are not valid timing
and are not used here.

Two options were investigated for this slice:

1. **Reach the raw wgpu-hal Metal command buffer.** `wgpu::Queue::as_hal::<wgpu::hal::api::Metal>()`
   and `wgpu::hal::metal::Queue::as_raw()` are public, but in wgpu-hal 30.0.2
   `metal::CommandEncoder.raw_cmd_buf` and `metal::CommandBuffer.raw` are private fields with
   no public accessor; a wgpu submission's `MTLCommandBuffer` cannot be reached through the
   public wgpu-hal API.
2. **Interpose the Objective-C factory (chosen, implemented).** `wgpu-hal` creates every
   command buffer through `-[MTLCommandQueue commandBuffer]` or
   `-[MTLCommandQueue commandBufferWithUnretainedReferences]`. The proof replaces those two
   instance-method IMPs with a shim (objc2 `Method::set_implementation`), calls the original
   IMP, records the returned `MTLCommandBuffer`, and adds an `addCompletedHandler:` block
   (in addition to wgpu-hal's own handler) that reads the timing fields when Metal reports
   completion. The original return value and ownership are passed through unchanged.

This is a **proof-local diagnostic**: it is installed once per process on one queue by the
proof binary. No renderer source is modified, the hook is not called from engine/runtime code,
and it must not be used in production.

## 2. What is read from Metal

| field | meaning used here |
|---|---|
| `MTLCommandBuffer.GPUStartTime` / `GPUEndTime` | GPU execution window (host time, seconds). The duration is `(GPUEndTime − GPUStartTime) × 1000 ms`. |
| `MTLCommandBuffer.status` | final `MTLCommandBufferStatus(4)` = Completed for every measured CB |
| `MTLCommandBuffer.label` | wgpu pass/encoder label (read in the completion handler; wgpu sets it after the factory call) |
| `MTLCommandBuffer.error` | `None` for every measured CB |
| `kernelStartTime` / `kernelEndTime` | Apple documents these as **CPU scheduling** times (when the CPU begins/finishes scheduling), not GPU kernel time. Recorded only as supporting ordering evidence and **not used** for any number. |

Every measured CB had `GPUStartTime == GPUEndTime == 0.0` at **creation** (Metal's "not
started" value) and got nonzero window only at completion — the check
`gpu_times_are_fresh_not_stale` rules out stale/reused values. All 357×2 measured frames'
command buffers completed (`all_command_buffers_completed_successfully`).

## 3. Command-buffer granularity and stage classification

wgpu 30.0.2 emits **each compute/render pass as its own hal command buffer** and wraps the
list with wgpu-internal CBs: `(wgpu internal) Pre Pass` (post-pass fixup), `Transit` (resource
transitions at the front of a submit), `PendingWrites` (queue writes before the stage), and it
relabels the **last** command buffer of every submit to `(wgpu internal) Signal`. So the
`MTLCommandBuffer.label` of a stage is e.g. `unified_gdshader_particle_pass`, not
`unified_gdshader_particle_encoder`.

`continuum_metal_timing` therefore maps every CB of a frame to one of five stages by sequence
order: a directly-labelled pass sets the current stage; `Pre Pass` / `Signal` / `Transit`
inherit the current stage; a `PendingWrites` CB is assigned to the next explicitly-labelled
stage. This is deterministic and fully covered by the `all_labels_classified` check (no unknown
labels). Per measured frame these are, e.g. on: 5 `PendingWrites`, 19 `Pre Pass`, 5 `Signal`,
5 `Transit`, 6 `unified_shadow_layer_pass`, 1 each of `unified_cluster_bin_pass`,
`unified_gbuffer_mrt_pass`, `unified_gbuffer_unpack_pass`, `unified_direct_pbr_pass`,
`unified_probe_gi_pass`, `unified_gdshader_particle_pass`, `unified_tonemap_resolve_pass`, and
the 5 particle-step pass CBs (`cs_particles_step_pass`, `cs_consume_sub_emitters_pass`,
`cs_compact_block_counts_pass`, `cs_compact_scan_blocks_pass`, `cs_compact_scatter_pass`).
Off frames have the same geometry/lighting/tonemap CBs but no overlay/particle-step CBs.

Stages (direct labels):

| stage | pass labels |
|---|---|
| `particle_step` | `cs_particles_step_pass`, `cs_consume_sub_emitters_pass`, `cs_compact_block_counts_pass`, `cs_compact_scan_blocks_pass`, `cs_compact_scatter_pass`, `cs_build_trail_geometry_pass`, `cs_reset_sub_step_counters_pass` |
| `geometry_shadows` | `unified_cluster_bin_pass`, `unified_shadow_layer_pass`, `unified_gbuffer_mrt_pass`, `unified_gbuffer_unpack_pass` |
| `deferred_lighting` | `unified_direct_pbr_pass`, `unified_probe_gi_pass`, `unified_baked_lightmap_gi_pass` |
| `surface_overlay` | `unified_gdshader_particle_pass`, `unified_post_gdshader_depth_unpack` |
| `hdr_resolve_and_tonemap` | `unified_gpu_hdr_combine_pass`, `unified_source_alpha_pass`, `unified_tonemap_resolve_pass` |

## 4. Metric definitions (read before quoting a number)

* **`stage_busy_union_ms` (headline)** — measure of the **union** of the
  `[GPUStartTime, GPUEndTime]` windows of all command buffers assigned to that stage's submit
  bundle (labelled pass CBs + the wgpu-internal CBs that belong to the same submit + the
  relabelled `Signal` tail). Command buffers inside a stage overlap in GPU time (e.g. the six
  shadow-layer passes), so a union — not a sum — is the GPU-busy measure. It does **not** count
  GPU-idle gaps.
* **`surface_overlay_pass_only_ms`** — the duration of the single
  `unified_gdshader_particle_pass` CB alone (the render pass containing both
  `draw_indirect` particle/ribbon draws). Reported separately from the stage bundle.
* **`total_gpu_busy_union_ms`** — union over every CB in the frame (all stages + bookkeeping).
* **`total_gpu_envelope_ms`** — last `GPUEndTime` − first `GPUStartTime` of the frame. This
  is **not** GPU busy: the BlockingCapture path does CPU readback waits between encoders, so
  the GPU is idle for most of the envelope (`p50 104.3 ms` vs busy union `p50 2.98 ms`).
* **`sum_record_durations_ms`** — plain sum of CB durations; double-counts overlapping CBs and
  is reported only as a consistency figure (union ≤ sum holds).
* **`cpu_wall_ms`** — wall time of the whole capture call, including CPU readbacks. Not GPU
  time.

The pooled p95 is over a **mixed** series: alive decays from 90,000 at the first measured frame
to 0 at the last (median alive over the 357 measured frames is 44,284; 345 frames have
alive>0). The p95 therefore reflects the highest-alive frames near the start of the decay
rather than a fixed-alive steady-state latency. The alive-vs-overlay correlation is reported
for exactly this reason.

## 5. Results (final receipt)

Per-frame GPU times: `(GPUEndTime − GPUStartTime) × 1000`. The whole-frame GPU envelope is ≤ CPU
wall for every frame (`gpu_envelope_within_cpu_wall`), and the GPU clock advances between
consecutive frames (`gpu_clock_advances_between_frames`). Stage order is always
`particle_step → geometry_shadows → deferred_lighting → surface_overlay →
hdr_resolve_and_tonemap` by GPU start time (`stage_order_is_...`): the BlockingCapture
readbacks separate the five submits.

**Stage busy union (ms), on vs off, n = 357 each (nearest-rank percentiles):**

| stage | on p50 | on p95 | off p50 | off p95 |
|---|---:|---:|---:|---:|
| particle_step | 1.071292 | 1.146875 | — | — |
| geometry_shadows | 0.245958 | 0.293125 | 0.230333 | 0.284124 |
| deferred_lighting | 0.129417 | 0.141749 | 0.129708 | 0.138332 |
| surface_overlay | 1.462041 | 2.690333 | — | — |
| hdr_resolve_and_tonemap | 0.059999 | 0.061708 | 0.059376 | 0.061374 |
| **total_gpu_busy_union** | **2.982629** | **4.247460** | **0.419122** | **0.476462** |

`—` = the off series has no such stage (no particle step, no overlay encoder); this is omitted
from the per-stage aggregates, not reported as zero.

Additional on-series numbers:

| item | p50 | p95 | max |
|---|---:|---:|---:|
| surface_overlay pass-only CB | 1.422750 | 2.648792 | 3.279542 |
| surface_overlay stage busy union | 1.462041 | 2.690333 | 4.374751 |
| total_gpu_busy_union | 2.982629 | 4.247460 | 5.925961 |
| total_gpu_envelope (idle-inclusive) | 104.276875 | 227.966417 | 379.206832 |
| sum of record durations (overlap double-counted) | 3.572120 | 4.799461 | 6.526419 |
| cpu_wall (blocking capture + readback) | 119.130792 | 252.984833 | 383.744125 |
| off total_gpu_busy_union | 0.419122 | 0.476462 | 0.521332 |
| off cpu_wall | 40.019792 | 177.046709 | 362.584500 |

Per-round surface_overlay busy p50 / p95 (rounded, from receipt `rounds`):
round 0 **1.462041 / 2.690333**, round 1 **1.482918 / 2.737499**, round 2
**1.439917 / 2.687334** ms → p50 spread **1.029864**, p95 spread **1.018667** (gates ≤2.0 / ≤3.0).
Alive: 90,000 at the first measured frame → 0 at the last, in all three rounds; the
GPU-written indirect args are consistent on every frame.

**Work-response controls (same native CB timer, no wgpu queries):**

* scale ladder — fresh renderer with capacity 1,000 / 10,000 / 100,000 (192×192, 23 measured
  frames each): surface_overlay busy p50 **0.091541 / 0.311375 / 2.565668 ms**;
  particle_step p50 **0.093084 / 0.176792 / 1.075001 ms**. Monotonic.
* synthetic compute ladder — 262,144 threads × iteration count 1 / 64 / 1,024 / 16,384:
  median CB duration **0.024250 / 0.470750 / 3.855667 / 30.619500 ms**. Strictly increasing.
  (The control pipeline uses plain wgpu compute with no timestamp queries; only the same
  MTLCommandBuffer hook produces the value.)

Pooled alive-vs-surface_overlay Pearson **r = 0.966617** (all 357 measured on frames),
**0.963147** over the 345 alive>0 frames. The alive series is the same Wave E G4c / G4g seed
(seed 20261221, dt 1/60 s, trail cap 2, 1 ribbon section, radius scale 0.16, dim cube slab +
one directional light + minimal ambient, camera (0, 0.55, 3.6) → (0, 0.2, 0)).

## 6. Trust gates (all 16 pass — see receipt `checks`)

`metal_backend_and_hardware_adapter`, `native_metal_command_buffer_hook_installed`,
`no_wgpu_timestamp_queries_used`, `all_command_buffers_completed_successfully`,
`gpu_times_are_fresh_not_stale`, `stage_union_and_envelope_are_consistent`,
`all_labels_classified`, `stage_order_is_step_geometry_lighting_overlay_tonemap`,
`gpu_clock_advances_between_frames`, `gpu_envelope_within_cpu_wall`,
`kernel_scheduling_fields_are_distinct_from_gpu_window`,
`alive_correlates_with_surface_overlay_busy`, `multi_round_stability_bounded_spread`,
`scale_ladder_overlay_increases_with_capacity`, `synthetic_compute_ladder_responds_to_work`,
`alive_reaches_zero_and_args_consistent`.

Key gate details from the recorded receipt: creation-time GPU times are 0.0 for every CB;
all CBs completed with status `MTLCommandBufferStatus(4)`, no error, GPU start > 0 and end ≥
start; per stage union ≤ sum of durations and envelope ≥ union; for consecutive frames the
next frame's earliest `GPUStartTime` is strictly greater than the previous frame's latest
`GPUEndTime`. The `kernel*` fields are CPU scheduling times; the fraction with
`kernelEndTime ≤ GPUStartTime` is reported as 0.9697 (one run) and is **not** a timing number.

## 7. Alternate backend probe (none available)

Recorded in receipt `alternate_backend`:

* `wgpu::Instance::enabled_backend_features()` = `Backends(METAL)` (the wgpu 30.0.2 build for this
  macOS target enables only Metal; `cargo tree` shows the `wgpu`'s `vulkan` *Cargo feature*
  enabled, but the platform's compiled backend set is METAL only).
* `enumerate_adapters(Backends::all())` → exactly 1 adapter: `Apple M5`, `IntegratedGpu`,
  `Metal`.
* An explicit `Instance::new(InstanceDescriptor { backends: VULKAN, .. })`:
  0 adapters; `request_adapter` fails with
  `No suitable graphics adapter found; ... vulkan support not compiled in ...`.

No alternate wgpu backend exists on this build/host, so no cross-backend timing is claimed.
(A MoltenVK `libvulkan` + ICD file are installed on the machine, but wgpu was not compiled
with that backend and enumerating returns nothing.)

Host: Apple M5 (10-core GPU), macOS 27.0.1 (26A434), Metal, `IntegratedGpu`,
`is_hardware_accelerated() == true`. Device features: `TIMESTAMP_QUERY=true` (not used),
period 1 ns.

## 8. What is NOT measured / not claimed

* **Not the wgpu query path.** This proof never creates a `QuerySet` / `write_timestamp`; every
  measured frame uses `UnifiedSceneRenderer::capture_frame_with_blocking_readback` (the
  unprofiled BlockingCapture path). The G4g v2 wgpu timestamp numbers are untouched and remain
  invalid.
* **BlockingCapture offline path, not presentation.** No swapchain/present CB is timed; no
  FPS/frame-budget claim follows from a 2.98 ms GPU busy union (the CPU readback path's wall
  time is ~119 ms p50 on this host and is not GPU time).
* **No fixed-alive steady state.** The 100k series is a decaying seed: 90,000 alive at the
  first measured frame → 0; median alive 44,284. p95 in particular reflects the high-alive
  start of the decay, not tail latency at fixed work.
* **Granularity is a Metal command buffer.** Overlap inside a stage (six shadow layers) is real;
  the union is the busy measure and the sum of durations is separately reported (and larger).
  A stage bundle includes the wgpu-internal bookkeeping CBs submitted with that encoder
  (`Pre Pass`, `Transit`, `PendingWrites`, relabelled `Signal`); `surface_overlay` is therefore
  the whole overlay encoder submit (two `draw_indirect` draws + copy-out + bookkeeping), not
  only the two draw calls. The pass-only figure is reported alongside.
* **One host, one GPU, one backend** (Metal). No cross-GPU/cross-backend claim.
* **Instrumentation caveat:** the hook interposes two Objective-C instance methods for the
  lifetime of the proof process; it is diagnostic-only and not wired into the renderer/runtime.
* These numbers are not one-to-one comparable to G4g v2's wgpu query numbers (different
  acquisition path and granularity).
* The command-buffer windows include any GPU-side scheduling delay within the window assigned
  by the driver (GPUStartTime is when the GPU actually starts executing); no per-dispatch
  breakdown inside a pass is available from `MTLCommandBuffer` timestamps.

## 9. Commands

```bash
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
export CARGO_TARGET_DIR=/tmp/foreplay-continuum-timing-native-target

cargo check -p foreplay-player --lib
cargo build -p foreplay-player --bin continuum_gpu_timing_native_proof

# the recorded full run (3 rounds, 100k, 192x192, ladder included; ~1 m 37 s here)
/tmp/foreplay-continuum-timing-native-target/debug/continuum_gpu_timing_native_proof \
    --out docs/design/continuum-gpu-timing-native-v1

# quick single-round diagnostic (100k, 192px, 20 frames, no ladder; ~10 s)
/tmp/foreplay-continuum-timing-native-target/debug/continuum_gpu_timing_native_proof \
    --out /tmp/ct-native-diag --frames 20 --rounds 1 --no-ladder
```

Observed results: full run **status pass, 16/16 checks**. Quick diagnostics with fewer
frames/rounds fail only the expected gates (a `--rounds 1` run fails the ≥3-round stability
gate; a 20-frame run does not reach alive=0). An earlier full run (before adding the
alive-positive/headline summary block) also passed 16/16 (overlay p50 1.4596 ms, r = 0.9931);
the recorded receipt is the second run.

## 10. Files

* `crates/foreplay-player/src/continuum_metal_timing.rs` — new macOS-only module: the objc2
  interposition (`install_metal_command_buffer_timing`), completion-handler records,
  `mark()` / `take_since()` boundary API, `wait_complete_since()`.
* `crates/foreplay-player/src/bin/continuum_gpu_timing_native_proof.rs` — new proof binary
  (main series, ladder, synthetic control, checks, receipt/series/manifest writers).
* `crates/foreplay-player/src/lib.rs` — one cfg-gated `pub mod continuum_metal_timing;`.
* `crates/foreplay-player/Cargo.toml` — macOS-only `block2`, `objc2`, `objc2-metal`
  (features `block2`, `MTLCommandBuffer`, `MTLCommandQueue`, `objc2-core-foundation`) deps.
* `docs/design/continuum-gpu-timing-native-v1/` — this README, `receipt.json`,
  `series.json` (per-frame per-stage numbers), `manifest.json` (hashes).
* Not modified by this slice: `crates/foreplay-render/src/unified_pipeline.rs`,
  `crates/foreplay-render/src/gpu_particles_advanced.rs` (the renderer is untouched; the
  proof uses its existing public `capture_frame_with_blocking_readback` and
  `particle_compaction_readback` APIs). The temporary development probe binary was removed.
