# Continuum C-02 closure dossier — Wave K G4k

**Date:** 2026-12-22 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave K **G4k**
(C-02 closure dossier: evaluate every C-02 gate against the existing 100k runtime, native
timing, no-alloc and pixel evidence; mark closed only if all gates pass)

## Verdict

**C-02 is NOT CLOSED.** The seven-gate evaluation is **3 PASS, 4 PARTIAL, 0 FAIL,
0 NOT_MEASURED**:

| # | C-02 gate | Verdict | Bottom line |
|---|---|---|---|
| G1 | production scene path | **PARTIAL** | Real `PlayerRuntime` → `unified_scene_input` → cached unified renderer → `step_resident` path and a real `IrScene`, 24 frames. Effect is attached by proof API, not scene data; no windowed/zero-copy or editor capture at 100k. |
| G2 | 100k particles 60 Hz | **PARTIAL** | 100,000 capacity and 100,000 alive seed, dt = 1/60 for 24 steps (to 47,420 alive). No 60 Hz frame: steady CPU wall p50 140.74 ms / p95 242.25 ms. |
| G3 | p95 GPU sim < 2 ms | **PARTIAL** | Native Metal `particle_step` p95 **1.146875 ms** (357 frames) — but the timed series is **90,000 alive**, trail 2 / 1 section, `BlockingCapture`; not the 100k-live trail 8 / 6 production recipe (whose GPU timing is NOT_MEASURED). `surface_overlay` p95 is 2.690333 ms (> 2 ms). |
| G4 | zero map/readback per frame | **PARTIAL** | Frame-path particle readbacks = 0; harness does **1 verification readback per step** (24 total, staging buffers allocated once). The captured offscreen frame uses default `BlockingCapture` pixel readback; zero-copy windowed path not run at 100k. |
| G5 | zero per-frame pipeline/buffer creation | **PASS** | 23 post-seed frames: 0 buffers/textures/bind groups/bytes created; pipeline counts constant 6/7/12. |
| G6 | visible pixels | **PASS** | 19,842 / 36,864 pixels changed (53.82 %), aligned same-tick control, deterministic replay. 192×192 offscreen, saturated. |
| G7 | no fallback counted as pass | **PASS** | Apple M5 / Metal / IntegratedGpu, `hardware_accelerated = true`; all 24 on frames `particles_output_present = true`, draw calls 4. Software fallback would have `particles_output = None`. |

No closure claim is made. The scorecard row `continuum.c02_closure` was not changed
(and must not be set to PASS from this dossier alone).

## Gate text under evaluation

From [the completion report](../continuum-tessera-rea-completion-report.md) row **C-02 P0** (line
111), verbatim:

> One production scene path; 100k particles 60 Hz; p95 GPU sim cost < 2 ms; zero map/readback
> per frame; zero per-frame pipeline/buffer creation; visible pixels; no fallback counted as pass

The companion brief ([next-wave brief §2](../continuum-tessera-next-wave-brief.md)) adds
"correct alive compaction + indirect draw" and "one game event or WorldField input visibly
changes the result". Alive compaction + indirect draw is present here (two GPU-written indirect
args, 72 compaction dispatches over 24 steps, 0 CPU arg uploads). The WorldField/game-event
criterion is **not exercised** by these receipts and is recorded under cross-cutting findings;
it is not one of the seven gates in the tally above.

## Method (what was checked, and what was not)

This is a **read-only re-evaluation of the recorded evidence**, not a new GPU run. The primary
inputs are the [100k runtime receipt](../continuum-100k-runtime-v1/receipt.json) (status pass,
19/19 checks), the [native Metal timing receipt](../continuum-gpu-timing-native-v1/receipt.json)
(status pass, 16/16 checks) with its [per-frame series](../continuum-gpu-timing-native-v1/series.json),
plus the [indirect-scale receipt](../continuum-indirect-scale-v1/receipt.json) and the
[production-producer receipt](../continuum-production-producer-v1/receipt.json) for the
earlier legs and cross-checks.

Checked mechanically by [the gate verifier](../../../scripts/verify_continuum_c02_closure.py):

* all 15 evidence files cited in the gate table still match their recorded SHA-256 and byte
  sizes (the upstream manifests' evidence-file hashes also verify);
* the 100k receipt's 24 step rows recompute to: frame-path readbacks 0, harness readbacks 24,
  CPU indirect-arg uploads 0, post-seed buffers/textures/bind groups/bytes created 0, constant
  pipeline counts 6/7/12, one uniform upload + one resident step per post-seed frame;
* the native timing per-frame series recomputes to the receipt p95s (nearest-rank):
  `particle_step` 1.146875 ms, `surface_overlay` 2.690333 ms, total busy union 4.247460 ms;
* the timed series' max alive is 90000 (0 frames at 100000), while the production recipe's
  step-1 alive is 100000 and step-24 is 47420;
* receipt status/checks/adapter, source anchors (`runtime.rs`, `unified_pipeline.rs`,
  `continuum_producer.rs`, `gpu_particles_advanced.rs`), and the documented source-manifest
  drift are unchanged;
* the verdict logic is fail-closed: `closed` is true only if all seven gates are PASS.

New GPU work was **not** run for this dossier. No feature code was changed. The unresolved
items below are exactly what would need measurement; they are not inferred.

Evidence is catalogued in [gates.json](gates.json); hashes are in [manifest.json](manifest.json).

## Gate detail

### G1 — production scene path — PARTIAL

The [100k runtime README](../continuum-100k-runtime-v1/README.md) and receipt record the actual
production path:

```
PlayerRuntime::render_offscreen_unified_hdr(192,192)      // 24 enabled frames, ticks 4..27
  -> PlayerRuntime::unified_scene_input
       -> ContinuumParticleProducer::frame_input(camera_pos, tick)   // particles: Some
  -> WgpuRenderDevice::render_scene_unified_hdr
       -> cached UnifiedSceneRenderer
            -> cached AdvancedParticlesGpuRunner::step_resident
```

`runtime.rs` still contains the hook
`input.particles = producer.frame_input(camera_position, self.tick_count as u32)` (inside
`unified_scene_input`) and the unified renderer's Stage 3 still calls
`runner.step_resident(device, queue, part_in)` for a `resident_state` input when
`debug_readback` is false (the producer default at this receipt); a later Round 59 addition
also allows the explicit `step_resident_with_readback` opt-in, which this receipt did not use.
The producer is owned by `PlayerRuntime` (`PlayerRuntime.continuum_particles`), attached once before off warm-up,
disabled by default, enabled by `set_continuum_particle_effect_enabled(true)`, and the off →
on → off-again sequence, aligned never-enabled control and deterministic replay all pass. This
is a real `IrScene` (EffectStage, FloorSlab, Key light, Camera3D), not a synthetic unit test.

**Why not PASS.** The effect attachment is a **public API call made by a proof binary**, not a
scene node, cook artifact or `IrScene` property (the 100k README lists "no editor/catalog/cook/
scene-node binding"). It is the player's **offscreen** entrypoint; the zero-copy windowed
`render_windowed_raster` and the editor viewport share `unified_scene_input` but were not
captured at 100k. "One production scene path" is therefore demonstrated only for the offscreen
PlayerRuntime entrypoint, not for the presented scene path.

**Remaining evidence.** A 100k capture through the windowed zero-copy/present path (or the
editor viewport) with the same producer/frame path and pixels; and either a scene/cook-level
trigger for the effect or an explicit scope statement that this gate means the offscreen
PlayerRuntime entrypoint. If that narrower scope is accepted, G1 could be scored PASS; this
dossier conservatively leaves it PARTIAL.

### G2 — 100k particles 60 Hz — PARTIAL

The validated IR recipe
([continuum.ember_shell.runtime_100k.v1.json](../continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json),
sha256 `8e8b1c6e27529bc35209f63853657496103b76380c02d7b5fc23117897e5696e`)
has `particle_count = budget.particle_cap = 100000`, `dt_seconds = 0.016666668`,
`trail_capacity = 8`, `ribbon.sections = 6`, seed 1337. With the production producer:

* step 1 = 100,000 alive; step 24 = 47,420 alive; every step's GPU-compacted alive count equals
  the independent seed-lifetime predicate;
* 24 enabled frames at the 1/60 s runtime clock, 24 distinct HDR hashes;
* alive/trail compacted index lists are strictly ascending and in range; billboard args at step
  24 are `[284520, 1, 0, 0]` and ribbon args `[1707120, 1, 0, 0]`.

**Why not PASS.** `dt = 1/60` is a simulation timestep, not a measured 60 Hz frame rate. The
recipe's `budget.tier = target_100k_60hz` and `budget.target_frame_time_ms = 16.666668` are
authored declarations; the receipt itself says they are not a measured 60 Hz claim. The 23
post-seed frames measure CPU wall-clock around `render_offscreen_unified_hdr`:

| steady window (steps 2..24, n = 23) | ms |
|---|---:|
| p50 | **140.735875** |
| p95 | **242.246083** |
| min / max | 76.669917 / 433.991125 |
| seed frame (step 1) | 747.887792 |

These walls include the frame's HDR pixel readback and the 19.2 MB producer seed clone
(and exclude the harness verification readback). They are **not** GPU time, but they are far
outside the 16.666668 ms budget. The native-timing run is a blocking, offline 192×192 sequence
with `cpu_wall` p50 119.130792 ms / p95 252.984833 ms and explicitly records presentation as
not measured (no swapchain/present command buffer).

**Remaining evidence.** A production-path measurement that sustains 100,000 live particles
with real 60 Hz pacing (`render_windowed_raster` or equivalent), or a clear frame-budget
statement that separates CPU (including the per-frame clone and scratch copy) from GPU time.
The 19.2 MB/frame seed clone + 12.8 MB/step trail scratch copy in
`ContinuumParticleProducer::frame_input` / `step_resident` are CPU copy traffic that need
headroom analysis before a 60 Hz CPU claim.

### G3 — p95 GPU sim < 2 ms — PARTIAL

The [native Metal timing README](../continuum-gpu-timing-native-v1/README.md) and receipt use
a proof-local Objective-C interposition on `MTLCommandQueue` to read
`MTLCommandBuffer.GPUStartTime/GPUEndTime` (no wgpu timestamp queries). It passes 16/16 trust
checks, 3 rounds × 119 measured on frames = **357**, Apple M5 / Metal, hardware accelerated.
The `particle_step` stage bundle (`cs_particles_step`, sub-emitters, block-counts, scan,
scatter, trail geometry, counter reset) has:

| stage busy union (ms) | p50 | p95 | max |
|---|---:|---:|---:|
| particle_step (n=357) | 1.071292 | **1.146875** | 1.233167 |
| surface_overlay (particle draw) | 1.462041 | **2.690333** | 4.374751 |
| total_gpu_busy_union (whole frame) | 2.982629 | **4.247460** | 5.925961 |

p95 round spread 1.018667 (p50 spread 1.029864); pooled alive-vs-surface_overlay Pearson
r = 0.966617; GPU clock advances between frames; all measured command buffers completed
successfully.

**Why not PASS — the config does not match the production recipe.**

| | native GPU timing | 100k production runtime recipe |
|---|---:|---:|
| capacity | 100,000 | 100,000 |
| alive at first measured frame | **90,000** | **100,000** (step 1) |
| alive at end | 0 | 47,420 at step 24 |
| alive distribution | max 90,000, median 44,284, 345/357 alive>0, 12 zero-alive | 100,000 → 47,420 |
| trail_capacity | **2** | **8** |
| ribbon sections | **1** | **6** |
| seed | **20261221** | **1337** |
| capture | `UnifiedSceneRenderer::capture_frame_with_blocking_readback`, 192×192 | `PlayerRuntime::render_offscreen_unified_hdr`, 192×192 |

The native timing run's `not_measured` list includes presentation/swapchain. The 100k runtime
receipt records `gpu_full_frame_timing = NOT_MEASURED` and
`gpu_particle_compute_timing_for_this_path = NOT_MEASURED` (its `step_resident` calls are
untimed). So the 1.146875 ms p95 is **not** a measurement of the 100k-live, trail-8/section-6
production recipe.

**Why the wording matters.** If "GPU sim" is the `particle_step` bundle only, the measured p95
is 1.146875 ms (< 2 ms) but on the wrong configuration. If it includes the particle draw
(`surface_overlay`), the measured p95 is **2.690333 ms (> 2 ms)**; total GPU busy union p95 is
4.247460 ms. The gate metric must be fixed (and would fail on the latter definition).

**Remaining evidence.** GPU timing for the exact production 100k recipe (100,000 alive at the
seed, trail 8, sections 6, seed 1337) through the production `PlayerRuntime` path, and an
explicit definition of whether "GPU sim" includes the draw. A non-blocking/present full-frame
GPU measurement would answer the 60 Hz frame question.

### G4 — zero map/readback per frame — PARTIAL

The production particle frame path is `step_resident`; the 100k receipt's per-step deltas show
`compaction_metrics_delta.compaction_readbacks = 0` and
`compaction_metrics_delta.indirect_arg_cpu_uploads = 0` across all 24 steps (sum 0). At the
receipt snapshot the producer sets `debug_readback = false` (current source still defaults
false and adds an explicit `set_debug_readback_enabled(true)` opt-in, not used by this
receipt), and `frame_input` returns `resident_state = true`, so the stateless readback oracle
`run()` is not used. This part is clean.

**What the 24 readbacks are.** After every step's metrics snapshot, the proof harness calls
`particle_compaction_readback_with_device` → `read_compaction_state`, which copies the two
indirect-arg blocks and two alive-index lists to staging buffers, submits, and does
`map_and_wait_read_buffers` (**1 readback per step, 24 total**). The 4 staging buffers
(800,032 B) are allocated **once on the seed step** and reused; subsequent steps create no new
buffers. The harness readback happens **after** the timed render call (the wall-clock stops
before it) and is excluded from the frame-path counters. It is not part of the engine's frame
path.

**Why not PASS.**

1. The 100k run as executed is not map-free: it performs one verification readback per step
   (24 readbacks / 24 steps). That readback is harness-only, so it does not invalidate the
   engine-side "frame path has zero readbacks" statement — but it means the evidence does not
   demonstrate a zero-readback 100k loop end-to-end.
2. `render_offscreen_unified_hdr` calls `UnifiedSceneRenderer::render_frame` with
   `input.config.readback_mode`, whose default is `UnifiedReadbackMode::BlockingCapture`; it
   returns HDR + RGBA8 pixels and therefore does a **blocking pixel readback every captured
   frame**. `render_windowed_raster` / `render_scene_unified_zero_copy` is the zero-readback
   present path, but it was not exercised at 100k.
3. Therefore the zero-readback property is demonstrated only for the particle-step/state path,
   not for the whole delivered 100k frame loop or a live presented view.

**Remaining evidence.** Run the 100k effect through the windowed zero-copy path (or a
zero-copy viewport) for a steady-state window and show readbacks = 0 with a counter, without
the harness readback. Alternatively, state explicitly that the gate excludes capture pixel
readback and harness verification readback, and keep the claim scoped to the simulation frame
path.

### G5 — zero per-frame pipeline/buffer creation — PASS

From the 100k runtime receipt (`step_rows` 2..24, 23 frames):

* `buffers_created` 0 · `textures_created` 0 · `bind_groups_created` 0 ·
  `buffer_bytes_allocated` 0 (sums over the post-seed rows; includes the harness readback's
  allocation delta, which is 0 after the seed);
* pipeline cache counts constant at **6 render / 7 compute / 12 shader** for all 24 rows;
* the seed frame is the only allocation: 1 state upload 6,400,000 B, 1 trail upload
  12,800,000 B, 1 counter reset, 1 seed; enabled-window 17 buffers / 197,908,112 B / 4 bind
  groups / 1 texture, plus 4 harness staging buffers / 800,032 B once;
* every post-seed frame still uploads 1 uniform block and runs 1 resident step — these are
  uploads into existing buffers, not creations.

**Limits.** 24 enabled frames at 192×192 only (no long soak). None required for the literal
gate; a longer soak would be useful future hygiene.

### G6 — visible pixels — PASS

The aligned same-tick control at tick 27 (capture step 24) is the never-enabled twin runtime;
the runtime's effect-off-again frame also equals the same-tick control. The on frame:

* **19,842 / 36,864 pixels changed (53.82 %)** at 192×192;
* mean abs channel delta **0.868690**, max **13.32875**;
* on peak **13.34375** vs off peak 1.000 (additive ember output saturates at the centre);
* on HDR `15359df1…d5e174`, RGBA8 `65608ef8…622bd68`;
* 24 enabled frames → 24 distinct HDR hashes; deterministic replay matches off HDR, all 24
  per-step HDR hashes, final on HDR/RGBA8, and the alive series;
* GPU indirect args at capture: billboard 284,520 vertices, ribbon 1,707,120 vertices,
  alive 47,420, `args_consistent = true`.

Captures: [capture-off.png](../continuum-100k-runtime-v1/capture-off.png),
[capture-on.png](../continuum-100k-runtime-v1/capture-on.png),
[capture-on-minus-off.png](../continuum-100k-runtime-v1/capture-on-minus-off.png). This is an
existence/pixel-delta proof, not an art-directed look; it is 192×192 offscreen, not an
on-screen window.

### G7 — no fallback counted as pass — PASS

The runtime receipt reports `Apple M5`, backend `Metal`, `device_type IntegratedGpu`,
`hardware_accelerated = true`; the `hardware_adapter` check passes. All 24 on-step rows have
`particles_output_present = true` and `draw_calls = 4` (2 scene + 2 GPU-indirect particle
draws); the run has 1 resident seed and 24 resident steps (0 post-seed state uploads,
0 counter resets). The native timing receipt is also hardware accelerated.

The software branch in `render_frame_inner` (`render_unified_software_fallback`, selected when
there is no hardware device) returns `particles_output: None`; the proof's `hardware_adapter`
and `particles_output` checks would fail. The recipe's `fallback: "cpu_reference"` is a
declared reference capability (the stateless oracle), not the executed path; the producer's
`resident_state = true` selects `step_resident`, not `run()`. **No CPU/software fallback is
counted in the pass evidence.** Single host/backend only (Apple M5 / Metal); no cross-backend
validation was performed.

## Cross-cutting findings

### 1. The timing is 90k-class, not the 100k-live production class

Native timing: capacity 100000, but max alive **90,000**, median 44,284, 12 zero-alive frames
of 357, trail 2 / 1 section, seed 20261221, `BlockingCapture` direct renderer. Production
runtime: 100000 alive at step 1, 47,420 at step 24, trail 8 / 6 sections, seed 1337,
`PlayerRuntime`. These are different workloads; the 1.146875 ms p95 does not transfer.

### 2. Full-frame time

| measure (native run, n=357 unless noted) | p50 ms | p95 ms |
|---|---:|---:|
| total GPU busy union | 2.982629 | 4.247460 |
| total GPU envelope (idle-inclusive) | 104.276875 | 227.966417 |
| cpu_wall (BlockingCapture + readback) | 119.130792 | 252.984833 |
| runtime steady wall (n=23, 100k) | 140.735875 | 242.246083 |

`total_gpu_busy_union` excludes GPU idle gaps; the envelope includes the CPU readback stalls;
neither is a present/swapchain frame. The whole-frame GPU busy number is under 16.67 ms, but
the measured CPU wall is > 100 ms — **no 60 Hz full-frame claim follows**. The 60 Hz budget
comparison must specify which clock is being measured.

### 3. Harness verification readbacks vs frame path

Frame path: 0 readbacks (the claim is true for the particle step). Executed 100k loop: 1
readback per step (24 total, 4 staging buffers 800,032 B allocated once then reused). The
readback is outside the timed render call and is harness-only. The captured offscreen frame
itself also does a blocking pixel readback (default `BlockingCapture`). So the gate is only
partially evidenced: state path clean, delivered frame loop/live view not clean; the
windowed zero-copy path was not run at 100k.

### 4. Producer / CPU overhead

`ContinuumParticleProducer::frame_input` clones the entire seed each enabled frame:
6,400,000 B particle state + 12,800,000 B trail ring = **19,200,000 B/frame**. The resident
step also refills its trail scratch ring by copying the input ring: **12,800,000 B/step**.
Both are CPU memory traffic, not GPU uploads, and are included in the 100k wall. Not separately
timed; they are an obvious next cost to remove before a 60 Hz CPU claim.

### 5. Extra brief criterion: game event / WorldField input

The next-wave brief's Wave 1 closure gate also requires "one game event or WorldField input
visibly changes the result". These receipts only seed the authored state once and step it
(plus the runner-level sub-emitter slices); no game-event / WorldField channel is exercised.
The 100k README explicitly lists no scene-node/cook binding. This is **not measured** and
would need its own proof before C-02 could close, independent of the seven gates above.

### 6. Source-manifest drift

All evidence/receipt/README/manifest hashes verify. Some recorded **source-file** hashes no
longer match HEAD, so the receipts are historical evidence at their recorded snapshots, not a
reproduction of current source:

* `continuum-100k-runtime-v1`: `crates/foreplay-player/src/continuum_producer.rs`,
  `crates/foreplay-player/src/runtime.rs`, `crates/foreplay-player/src/lib.rs`,
  `crates/foreplay-render/src/unified_pipeline.rs`
* `continuum-indirect-scale-v1`: `crates/foreplay-render/src/gpu_particles_advanced.rs`,
  `crates/foreplay-render/src/unified_pipeline.rs`
* `continuum-production-producer-v1`: producer/runtime/proof sources (4 files)
* `continuum-gpu-timing-native-v1`: `crates/foreplay-render/src/unified_pipeline.rs`

The exact list at evaluation time is in `source_manifest_drift` in [gates.json](gates.json);
it includes concurrent Round 52–59 edits made after the receipts (for example the optional
`debug_readback` opt-in and the producer sub-emitter accessors).

The post-receipt `runtime.rs` change at `c76ed577` is the additive
`portable_personas_mut` accessor, unrelated to the Continuum path; the source anchors quoted
in [gates.json](gates.json) are still present. A fresh run at the closing commit is required
for a final closure claim. See `source_manifest_drift` in gates.json for the exact list.

## What would close C-02

1. **Production-path GPU timing for the real 100k recipe**: 100,000 alive, trail 8 / 6
   sections, through `PlayerRuntime` (not only direct `UnifiedSceneRenderer::capture_frame_with_blocking_readback`),
   with the gate metric defined (particle_step-only vs + surface_overlay). Current
   particle_step p95 1.146875 ms is on 90k/trail2; surface_overlay p95 is 2.690333 ms.
2. **A real 60 Hz / full-frame measurement** and a CPU budget that accounts for the 19.2 MB
   clone + 12.8 MB scratch copy. Current steady wall p50/p95 140.74/242.25 ms.
3. **A zero-readback steady-state run of the presented path** at 100k (windowed zero-copy), or
   an explicit scope statement excluding capture pixel readbacks and harness verification
   readbacks. Current frame path is readback-free; the executed harness does 24 readbacks and
   the offscreen capture is BlockingCapture.
4. **A scene/cook-level trigger and a presented/window capture** (G1), or an explicit scope
   waiver for the offscreen PlayerRuntime path.
5. **The brief's extra criterion**: a game-event or WorldField input that visibly changes the
   result. Not measured.
6. Fresh replay at the closing commit (source drift noted above), then update the scorecard /
   closure board separately.

## Commands and files

```bash
python3 scripts/verify_continuum_c02_closure.py          # read-only gate-table verification
cd scripts && python3 -m unittest test_verify_continuum_c02_closure -v   # 4 tests
```

* [gates.json](gates.json) — machine-readable gate table (7 gates, verdicts, numbers,
  remaining evidence, cross-cutting findings, evidence hashes).
* [manifest.json](manifest.json) — this dossier's evidence + script hashes.
* `scripts/verify_continuum_c02_closure.py` — read-only verifier, exits 1 on any drift.
* `scripts/test_verify_continuum_c02_closure.py` — its unit tests.

No feature code, receipts, scorecard or closure board were modified by this dossier.
