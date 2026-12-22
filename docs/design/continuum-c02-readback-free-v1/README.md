# Continuum C-02 readback-free 100k frame path — Wave L G4n

**Date:** 2026-12-22 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave L **G4n**
(remove the per-capture `BlockingCapture` frame readback from the 100k runtime path; render to a
same-device GPU target; verification readback only outside the timed loop; measure zero
map/readback in the frame path)

**Status:** **PASS — 20/20 checks** in [receipt.json](receipt.json) (proof-level scope; this is
not full C-02 closure).

The 100k `PlayerRuntime` Continuum effect now runs a real **readback-free whole-frame loop**:

* **29 timed zero-copy frames** (3 off warm-up + 24 enabled resident steps + 2 off-again):
  **0 blocking map/readback batches, 0 mapped buffers** — checked on every frame with a
  process-wide probe around `map_and_wait_read_buffers`. The frame output's `rgba8`,
  `hdr_rgba32f` and `depth_ndc` vectors are also empty on every enabled frame.
* **6 verification map batches total** (4 bridge `readback_rgba8` + 2 compaction readback), all
  *after* the timed frame window: warm-up off frame, step 1, capture step, and off-again.
  Probe accounting closes exactly: 6 measured = 6 explicit verification readbacks.
* **100,000 → 47,420** GPU-compacted alive at the verified checkpoints (matches the independent
  seed-lifetime predicate); billboard args `[284520, 1, 0, 0]` / ribbon args
  `[1707120, 1, 0, 0]` at step 24; the two indirect particle draws are issued in the
  zero-copy path (`draw_calls` 2 → 4).
* **Visible evidence:** aligned same-tick never-enabled twin vs on = **19,612 / 36,864 pixels
  changed (53.20 %)** on the verified `Rgba8Unorm` target, mean |Δ| 39.93, max |Δ| 147.
* **Deterministic verified hashes:** fresh runtime + producer replay matches off, off-again and
  both verified checkpoint hashes (step 1 `9f26554f…`, step 24 `7f81dd83…`); replay alive
  counts match.
* **Zero per-frame creation** survives the new path: 23 post-seed frames show 0 buffers /
  textures / bind groups / bytes created; seed allocates once (16 buffers, 197,613,200 B, 4 bind
  groups, 0 textures); pipeline counts stay 6 render / 7 compute / 12 shader.
* **Perf vs BlockingCapture, valid part only:** per-frame blocking map batches **0 vs 5** (same
  probe, same runtime). Host CPU wall around the render call (steady n=23, this recorded run):
  zero-copy p50 **82.14 ms** / p95 **134.32 ms** vs BlockingCapture p50 **107.48 ms** / p95
  **131.16 ms** — noisy host wall, **not equal-content and not GPU timing** (see
  [Timing](#timing-vs-blockingcapture)).

## Why this was needed

The Wave K C-02 closure dossier scored G4 **PARTIAL** because the delivered 100k runtime frame
loop still used `PlayerRuntime::render_offscreen_unified_hdr`, which routes to
`UnifiedReadbackMode::BlockingCapture` and blocks on HDR/RGBA8 staging maps every captured frame
(plus one harness compaction readback per step). The engine already had a `ZeroCopyGpuOnly`
mode and a `ZeroCopyViewportBridge`, but the unified renderer's Stage 8
(`.gdshader` + particle/trail HDR overlay pass) was gated behind `blocking_cpu`: a zero-copy
frame would have **skipped the particles completely**. A zero-readback frame that shows no
effect is not evidence that the effect is still drawn without readback.

## What landed (scope: new proof + minimal runtime/unified changes)

| file | change |
|---|---|
| [crates/foreplay-player/src/bin/continuum_c02_readback_free_proof.rs](../../../crates/foreplay-player/src/bin/continuum_c02_readback_free_proof.rs) | **new** proof binary. Runs the production `PlayerRuntime` + 100k producer through `render_offscreen_unified_zero_copy` for 24 enabled steps, probes blocking map calls per timed frame, verifies checkpoints after the timed window, aligned never-enabled off control, deterministic replay, and a BlockingCapture map/wall reference. |
| [crates/foreplay-player/src/runtime.rs](../../../crates/foreplay-player/src/runtime.rs) | additive `PlayerRuntime::render_offscreen_unified_zero_copy(width, height, &mut ZeroCopyViewportBridge)`: builds the same `unified_scene_input`, ensures the GPU target, calls `render_scene_unified_zero_copy`. Returns the normal `UnifiedRenderFrameOutput` with empty CPU pixel vectors. |
| [crates/foreplay-render/src/unified_pipeline.rs](../../../crates/foreplay-render/src/unified_pipeline.rs) | particle-overlay uniform/bind-group staging extracted to run in both modes; new **GPU-only additive particle/ribbon overlay** in `ZeroCopyGpuOnly`: after the GPU HDR combine (`s_direct + s_ind_diff + s_ind_spec -> s_linear_hdr, u_final_hdr`), the existing cached particle / ribbon **indirect** pipelines additive-blend directly onto `u_final_hdr` (`Rgba16Float`, `RENDER_ATTACHMENT`) against `u_depth`. No staging buffer, no `map_async`, no CPU composition. BlockingCapture path unchanged. |
| [crates/foreplay-render/src/zero_copy_viewport.rs](../../../crates/foreplay-render/src/zero_copy_viewport.rs) | additive verification-only `ZeroCopyViewportBridge::readback_rgba8(&Device, &Queue)`: copies the `Rgba8Unorm` target through a staging buffer and maps it once. Not called by any render path. |
| [crates/foreplay-render/src/gpu_scratch.rs](../../../crates/foreplay-render/src/gpu_scratch.rs) | additive process-wide observability probes: `blocking_readback_map_batches()` and `blocking_readback_mapped_buffers()`; `map_and_wait_read_buffers` increments them. Counter only; no GPU state read. |
| [docs/design/continuum-c02-readback-free-v1/](.) | this README, [receipt.json](receipt.json), [manifest.json](manifest.json), 5 PNG captures |

No `gpu_particles_advanced.rs`, `continuum_producer.rs`, IR recipe, Tessera, nanite, or editor
change was needed. The 100k IR recipe, particle state, seed hash and step semantics are
unchanged.

### The readback-free frame path (as executed)

```text
PlayerRuntime::render_offscreen_unified_zero_copy(192, 192, &mut ZeroCopyViewportBridge)
  -> PlayerRuntime::unified_scene_input(192, 192)                  // same production builder
       -> ContinuumParticleProducer::frame_input(camera_pos, tick) // particles: Some (resident)
  -> WgpuRenderDevice::render_scene_unified_zero_copy
       -> cached UnifiedSceneRenderer::render_frame_zero_copy      // UnifiedReadbackMode::ZeroCopyGpuOnly
            -> cached AdvancedParticlesGpuRunner::step_resident     // unchanged, no readback
            -> GPU HDR combine compute pass
            -> GPU-only particle/ribbon indirect overlay -> u_final_hdr (additive, depth-tested)
            -> tonemap resolve -> GPU copy to ZeroCopyViewportBridge Rgba8Unorm texture
  -> returned output: rgba8 = [], hdr_rgba32f = [], depth_ndc = []  // no CPU pixel readback
```

Per timed frame the proof reads the two probe counters around exactly this render call and
records the delta; `PlayerRuntime::step_frame(1/60)` is outside the timed window (same as the Wave
I G4i receipt's CPU wall scope). After the timed window, checkpoint verification uses
`ZeroCopyViewportBridge::readback_rgba8` (1 map batch / 1 buffer) and the existing
`particle_compaction_readback_with_device` (1 map batch / 4 buffers).

## Measured result (this run)

`Apple M5 (Metal) — [IntegratedGpu]`, `hardware_accelerated=true`, 192×192; 3 off warm-up frames
→ verify off → enable → 24 enabled steps (ticks 4–27) → 2 off frames → verify off-again.

| item | value |
|---|---|
| recipe | `continuum.ember_shell.runtime_100k.v1` (same validated 100k recipe, sha `8e8b1c6e…`): 100,000 particles, trail 8, ribbon sections 6, dt 1/60, seed 1337, radius scale 0.16 |
| **timed frames** | 29 zero-copy frames (3 off + 24 enabled + 2 off-again): **blocking map batches 0, mapped buffers 0** |
| **frame outputs** | `rgba8.len()=0`, `hdr_rgba32f.len()=0`, `depth_ndc.len()=0` on all 24 enabled frames |
| **verification readbacks** | 4 bridge (`readback_rgba8`) + 2 compaction = **6 map batches / 12 mapped buffers**, all after the timed window; process probe delta for run A = 6 = accounted |
| seed frame (tick 4, step 1) | state uploads 1 (6,400,000 B), trail upload 1 (12,800,000 B), counter reset 1, resident seed 1, resident step 1, uniform 1; alloc 16 buffers / 197,613,200 B / 4 bind groups / 0 textures; verification adds 4 staging buffers / 800,032 B (once, step 1) |
| 23 post-seed frames (steps 2–24) | particle state uploads 0, trail uploads 0, counter resets 0, seeds 0; uniform 1 + resident step 1 each; **0 buffers/textures/bind groups/bytes created**; pipeline counts constant 6/7/12 |
| **GPU compaction** | checkpoint step 1 alive **100,000**, step 24 alive **47,420**; both equal the independent seed-lifetime predicate; step 24 billboard args `[284520,1,0,0]` / ribbon args `[1707120,1,0,0]`; args consistent, indices strictly ascending in range, trail count == alive count |
| compaction counters | per step delta: `alive_compaction_steps=1`, `compaction_dispatches=3`, `indirect_arg_cpu_uploads=0`, `compaction_readbacks=0`; cumulative 24 steps / 72 dispatches / 0 arg uploads / **2 readbacks** (only checkpoint verification) |
| draw calls | off **2** → seed **4** → on **4** (two GPU-indirect particle draws: billboard + ribbon) |
| verified hashes | off `6d586e61…`, step 1 `9f26554f…`, step 24 `7f81dd83…`, off-again `6d586e61…`; step 1 ≠ step 24; all RGBA8 (`Rgba8Unorm` target) |
| aligned off→on pixel delta | tick 27, capture step 24, alive 47,420: **19,612 / 36,864 px changed (53.20 %)**, mean abs channel Δ 39.933865, max Δ 147; never-enabled twin through the same zero-copy sequence |
| deterministic replay | fresh runtime + producer: off sha match, off-again sha match, both checkpoint sha256 match, checkpoint alive match; verified-checkpoint replay exact |
| off again (tick 29) | sha equals same-tick never-enabled twin `6d586e61…`; residency frozen at 24 steps; producer `frames_emitted=24`, `last_frame_index=27` |
| checks | **20 passed, 0 failed** (`receipt.json` → `checks`) |

Captures (verified readback images): [capture-off.png](capture-off.png) (tick 3),
[capture-off-control.png](capture-off-control.png) (aligned twin, tick 27),
[capture-on-step01.png](capture-on-step01.png) (step 1, 100,000 alive),
[capture-on.png](capture-on.png) (step 24, 47,420 alive),
[capture-on-minus-off.png](capture-on-minus-off.png) (sqrt-scaled LDR |Δ|).

### What the zero-copy path renders — and what it skips

The GPU-only overlay reuses the same cached particle/ribbon pipelines, GPU-compacted alive
lists, indirect args, depth test and additive blend as the BlockingCapture overlay. It does
**not** restore the rest of BlockingCapture's blocking-only stages: in `render_frame_inner`,
decals, SSGI/SSR, SSS, volumetric fog, TAA, transparent capture, `.gdshader` draws and authored
grooms are still behind `blocking_cpu` branches. The zero-copy mode therefore remains a
**reduced** unified pipeline (pre-existing behaviour, not introduced here). That is why the
zero-copy capture-step rgba8 hash (`7f81dd83…`) differs from the BlockingCapture hash
(`65608ef8…`) and why the CPU-wall comparison below is not equal-workload. This proof's
off→on attribution uses a twin that goes through the *same* zero-copy path, so the visible
delta is attributable to the Continuum producer.

## Timing vs BlockingCapture

| same recipe / steps / scene, one 100k run | zero-copy (this proof) | BlockingCapture reference |
|---|---:|---:|
| blocking map batches per enabled frame | **0** (all 24) | **5** (all 24) |
| steady render wall p50 (n=23) | 82.138 ms | 107.479 ms |
| steady render wall p95 (n=23) | 134.321 ms | 131.159 ms |
| steady render wall min / max | 25.040 / 149.332 ms | 61.160 / 138.829 ms |
| seed frame render wall | 610.03 ms | (same reference run, not compared) |
| output CPU pixels per frame | 0 bytes | HDR + RGBA8 + depth materialised |

**Valid comparison:** the map count (zero vs five blocking map batches per frame) — the same
process-wide probe and the same boundary, so this directly measures the removed readback work.
**Also valid, with scope:** host CPU wall around the render call on this loaded dev host, for
the two real entrypoints.
**Not valid / not claimed:** this is not a GPU-time comparison and not an equal-content
comparison: BlockingCapture additionally runs blocking-only post effects and CPU composition
(SSGI noise is visibly present in its off frame). `dispatch_ms` in step rows is CPU encode time.
No full-frame GPU timestamp or 60 Hz claim is made (`gpu_full_frame_timing: NOT_MEASURED`).

The host wall is noisy: because the blocking path is far outside its 60 Hz budget anyway, these
numbers show only the removed map batches clearly; the wall comparison is indicative and not a
speed-up claim. (A previous recorded run of the same proof on this loaded host measured
zero-copy p50 70.96 / p95 221.74 ms vs BlockingCapture 155.43 / 217.19 ms.)

The zero-copy steady wall still includes the pre-existing per-frame CPU seed clone
(`ContinuumParticleProducer::frame_input`: 6.4 MB particles + 12.8 MB trail ring = 19.2 MB) and
the per-step trail scratch copy; those are not GPU uploads and were not optimised here.

## Verification readbacks are deliberate and outside the timed window

Checkpoints (step 1 and the capture step) are the only per-step frames for which pixels and
compaction state were read back. `host timing` per frame is recorded around the one render call;
the checkpoint readbacks happen after it, and the probe delta of the render call was already
all-zero. Counts in this run:

* `ZeroCopyViewportBridge::readback_rgba8`: 1 batch / 1 buffer at warm-up off, step 1, capture
  step (same as final for `--capture-step 24`), off-again → **4**.
* `particle_compaction_readback_with_device`: 1 batch / 4 buffers at step 1 and capture step →
  **2** (the 4 staging buffers are created once on step 1, +800,032 B; step 2+ allocates 0).
* Total probe delta run A = **6 batches / 12 mapped buffers**; timed-frame contribution = **0**.
  This accounting is itself a passed check (`blocking_map_probe_accounts_only_for_verification_readbacks`).

Per-step intermediate RGBA8 hashes are deliberately **not** claimed: only the two verified
checkpoints (plus off / off-again) were read back. Replay determinism is checked for exactly
those verified hashes and checkpoint alive counts.

## Regression: BlockingCapture path is unchanged

The previous [Wave I G4i proof](../continuum-100k-runtime-v1/README.md) was rerun after these
changes (to `/tmp`, not overwriting its recorded receipt): **19/19 checks pass**, and its
recorded evidence is bit-identical — on HDR `15359df1…`, on RGBA8 `65608ef8…`, the 24-step alive
series, and the 19,842-pixel aligned HDR diff all match the recorded receipt. So moving the
particle bind-group setup out of the blocking branch did not alter the BlockingCapture path.

## Commands

```bash
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
export CARGO_TARGET_DIR=/tmp/foreplay-c02-readback-free-target

# new readback-free proof; writes receipt.json, manifest.json + PNGs into this directory
cargo run -p foreplay-player --bin continuum_c02_readback_free_proof -- \
    --out docs/design/continuum-c02-readback-free-v1 --steps 24 --size 192

# relevant existing tests (all passed)
cargo test -p foreplay-render --lib zero_copy_gpu_only_and_async_ring_eliminate_blocking_readbacks
cargo test -p foreplay-render --lib unified_particles_indirect_alive_compaction_and_dead_control_metal
cargo test -p foreplay-player --lib continuum_producer

# previous BlockingCapture proof regression (temp output; 19/19, hashes match the Wave I receipt)
cargo run -p foreplay-player --bin continuum_100k_runtime_proof -- \
    --out /tmp/continuum-100k-regression --steps 24 --size 192
```

Recorded result of the new proof: **PASS, 20/20 checks**, exit 0. The command writes the receipt
and manifest and exits 1 when any check fails.

Manifest verification:

```bash
python3 - <<'EOF'
import json, hashlib
m = json.load(open("docs/design/continuum-c02-readback-free-v1/manifest.json"))
for group, prefix in (("evidence_files", "docs/design/continuum-c02-readback-free-v1/"),
                      ("source_files", ""), ("linked_inputs", "")):
    for e in m[group]:
        if "sha256" not in e:
            continue
        assert hashlib.sha256(open(prefix + e["path"], "rb").read()).hexdigest() == e["sha256"], e["path"]
print("manifest OK")
EOF
```

## Limits / NOT claimed

* **Not full C-02 closure.** This delivers the G4n readback-free frame-path evidence (G4's
  remaining frame-path item) at proof level. Other C-02 gates remain as recorded in the
  [Wave K dossier](../continuum-c02-closure-v1/README.md): G1 effect attachment is still a
  proof API (no scene/cook trigger), G2/G3 GPU timing and 60 Hz remain not measured / out of
  budget, and the windowed present/swapchain path is not exercised. The bridge target is an
  offscreen same-device GPU texture, not a window surface; there is no present command buffer.
* **Zero-copy is not pixel-parity with BlockingCapture.** The reduced stage set above is
  pre-existing; zero-copy skips SSGI/SSR/SSS/fog/TAA/decals/`.gdshader`/transparent/grooms. The
  only pixel attribution here is zero-copy off vs zero-copy on (aligned twin).
* **Only two checkpoint frames were read back and hashed.** No per-step pixel hashes for all 24
  frames; replay determinism is verified at those checkpoints (plus off / off-again), not for
  every intermediate frame.
* **CPU wall only; not GPU time, not 60 Hz.** Dev-profile host-only numbers on a loaded machine
  (other agents were building concurrently); the 23 steady zero-copy samples have min 23.95 ms
  / p95 221.74 ms, so no frame-budget claim. No GPU timestamp is recorded for this path.
* **The new GPU-only overlay covers particle/ribbon draws only** (that is the Continuum
  evidence); `.gdshader` draws remain skipped in zero-copy. Zero-copy with Rays House enabled
  also does not get the overlay (the overlay is gated to the non-ray GPU combine branch).
* **Single host/backend:** Apple M5 / Metal; no cross-backend validation.
* Seed clone / trail scratch CPU traffic (19.2 MB + 12.8 MB per frame), alive compaction
  verification at only two checkpoints, no windowed capture, no editor bind, no spawn/burst
  channel: unchanged from the Wave I receipt's stated limits.
* The process-wide readback probe is diagnostic for this single-threaded proof binary; it is
  not a per-renderer metric and would count other threads' `map_and_wait_read_buffers` calls.

## Files

* [receipt.json](receipt.json) — machine receipt (20 checks, per-step timing/map/alloc/residency
  rows, verified checkpoints, comparison, timing, limits).
* [manifest.json](manifest.json) — sha256/bytes for evidence, source files and the recipe.
* PNG captures listed above.
* [Wave L G4n closure row](../continuum-tessera-closure-board.md) is owned by the lead/board
  update; this directory records the evidence it should cite.
