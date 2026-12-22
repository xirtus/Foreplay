# Continuum spawn / burst channel v1 — Wave F G4d

**Date:** 2026-12-21 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave F **G4d**
(Continuum spawn channel: GPU spawn/burst input + alive list update to the resident runner,
without a per-step full-state upload)

**Status:** **PASS — 25/25 checks** in [receipt.json](receipt.json).

The resident `AdvancedParticlesGpuRunner` can now **grow its active particle range after the
seed**: reserve spare slots once (`resident_capacity`), then append host-authored records or
expand a burst descriptor **on the GPU** into the resident tail. The next step runs the new
slots and the existing GPU alive compaction writes the refreshed alive list and both
`draw_indirect` argument blocks — no re-seed, no whole-array upload, no CPU indirect args.

Authority: [closure board](../continuum-tessera-closure-board.md) ·
[Wave E indirect/scale](../continuum-indirect-scale-v1/README.md) ·
[Wave D producer](../continuum-production-producer-v1/README.md).
Machine receipt: [receipt.json](receipt.json) · hash manifest: [manifest.json](manifest.json).

![off](capture-off.png) ![pre-spawn](capture-pre-spawn.png) ![spawn frame](capture-spawn.png) ![sqrt-normalised |ΔHDR| spawn − aligned control](capture-spawn-minus-control.png)

Unified renderer (`UnifiedSceneRenderer::render_frame`, 160×160, Apple M5 / Metal): off →
pre-spawn (256 alive) → spawn frame (448 alive, +96 direct append +96 GPU burst) → normalized
`sqrt(|HDR(spawn) − HDR(aligned control)|)` — **6,815 / 25,600 pixels changed (26.62 %)**.

## What landed

### 1. Reserve-once, append-later resident slot bookkeeping — `gpu_particles_advanced.rs`

* `AdvancedParticleSimInput` gained three additive fields + builders:
  * `resident_capacity: u32` (`with_resident_capacity`) — spare slots reserved **at the seed**.
    The seed uploads `max(particles.len(), resident_capacity)` slots: the authored records plus
    a dead-filled tail, and sizes `pt_p` / `pt_tr` / `pt_ribbon` / `pt_alive` /
    `pt_trail_alive` / `pt_block_counts` for the full capacity.
  * `resident_spawns: Vec<AdvancedGpuParticle>` (`with_resident_spawns`) — one-shot direct
    append batch, applied **before** the step on a non-seed `step_resident` call.
  * `resident_bursts: Vec<ParticleBurst>` (`with_resident_bursts`) — one-shot list of GPU burst
    descriptors, same timing.
* The resident **layout key is now the reserved slot capacity** `(capacity, trail_capacity,
  sections)`; the active slot range is a separate runner field (`resident_active`,
  `resident_capacity`). `u.counts.x` / `u.counts.y` (step range + parent limit) are written
  from it. Growing the active range therefore never looks like a new layout → **no re-seed**
  and `particle_state_uploads` stays at the one seed upload.
* `AdvancedParticlesGpuRunner::append_resident_particles(device, queue, &[AdvancedGpuParticle])
  -> ParticleSpawnReceipt` — writes **only** the new 64-byte records at
  `slot_offset * 64` (a `queue.write_buffer` at a byte offset) and the initial trail-ring rows
  for exactly those slots. No new device resource, no new bind group.
* `AdvancedParticlesGpuRunner::burst_resident(device, queue, &ParticleBurst) ->
  ParticleSpawnReceipt` — uploads **one 80-byte `ParticleBurstUniforms` block** and dispatches
  the new `GPU_PARTICLES_BURST_WGSL::cs_expand_particle_burst`: the GPU writes `count`
  consecutive records (`pos/vel/lifetime/color/radius/flags/seed`) and their trail-ring rows
  from `seed + k * 977` (same integer hash as the sub-emitter oracle). `ParticleBurst` has
  `origin`, `velocity`, `color`, `radius`, `lifetime`, `count`, `seed`, `position_spread`,
  `speed_spread`, `lifetime_jitter`, `emit_trail` and `new(...)` / `with_color` /
  `with_spread` / `with_emit_trail` builders. `particle_state_bytes_uploaded == 0`.
* After either call the **next `step_resident` steps the new slots and the same-frame
  (already existing) 3-pass GPU compaction** fills `pt_alive` / `pt_trail_alive` and rewrites
  `pt_args` / `pt_ribbon_args` from the new active count. No CPU argument upload, no extra
  dispatch in the step path.
* Invalid input is rejected without touching state and counted in `spawn_rejections`: no
  resident seed yet, empty batch, capacity overflow, non-finite records/params, or spawn
  batches on the seeding call.
* New additive telemetry: `ParticleSpawnMetrics { spawn_requests, spawn_slots_appended,
  append_state_uploads, append_state_bytes_uploaded, append_trail_uploads,
  append_trail_bytes_uploaded, burst_descriptor_uploads, burst_descriptor_bytes_uploaded,
  burst_dispatches, spawn_rejections }` via `spawn_metrics()`; `ParticleSpawnReceipt`;
  `resident_active_count()`, `resident_capacity()`, `resident_remaining_capacity()`.
  The existing `ParticleResidencyMetrics` / `ParticleCompactionMetrics` structs are
  **unchanged** (old proofs compile without edits): `particle_state_uploads` still counts only
  whole-array uploads.

### 2. Unified renderer — no particle logic change needed

`step_resident` consumes the one-shot batches on the per-step `AdvancedParticleSimInput` the
unified frame path already builds, so the frame a spawn is attached to does append/burst →
step → compaction → indirect draw in the same `render_frame`. The only `unified_pipeline.rs`
change is one additive accessor:

```rust
pub fn particle_spawn_metrics(&self) -> Option<ParticleSpawnMetrics>
```

(+ its import). No shaders, bind groups, draw code or input struct changed. Buffer capacities
are preallocated at the seed, so `bg_particle` (keyed on the draw-buffer generation hash) is not
rebuilt on a spawn frame: the spawn frame allocates exactly the burst uniform (80 B) and its
bind group, and the following frames allocate nothing.

### 3. Proof binary — `crates/foreplay-player/src/bin/continuum_spawn_channel_proof.rs`

1. **100,000-slot runner script (`--seed 20261221`, dt = 1/60 s).**
   Seed 60,000 slots (every 10th dead → 54,000 alive; lifetimes uniform in 0.4–2.0 s;
   2 trail rows, 1 ribbon section) with `resident_capacity = 100,000` → 90 resident steps.
   At step 21 append 10,000 host-authored records; at step 31 GPU-burst 20,000 slots.
   Readbacks at steps 1/20/21/30/31/60/90 (compacted lists + args + full particle-state
   digest). The whole script is run on a **second fresh runner** and the checkpoint digests
   are compared.
2. **Real unified renderer, aligned control + replay.** A 256-slot seed with
   `resident_capacity = 512` at 160×160 (slab + key light + camera; same scene as the Wave C/D
   proofs). Frame sequence: off ×2 → seed (step 1) → pre-spawn (step 2) → spawn frame
   (step 3: 96-slot direct append + 96-slot GPU burst attached to the per-step input) →
   after_spawn_1 → after_spawn_2. A twin renderer runs the identical frames **without
   spawns**; a third renderer replays the spawn sequence from scratch. Off/on HDR + RGBA8
   hashes, compacted alive counts and args are recorded for every frame.

The proof refuses to report `status: pass` unless the adapter is hardware accelerated
(`Apple M5`, Metal, `IntegratedGpu`); it exits 1 on any failed check.

## Evidence — 100k runner script (`receipt.json.scale_runner`)

| step | event | alive | trail | billboard args | ribbon args | alive-set sha256 (12) | particle-state sha256 (12) |
|---|---|---|---|---|---|---|---|
| 1 | seed (60,000 slots, 6,000 dead) | **54,000** | 6,000 | `[324000,1,0,0]` | `[36000,1,0,0]` | `73a5c0d50de6` | `18f4a7303116` |
| 20 | before append | 54,000 | 6,000 | `[324000,1,0,0]` | `[36000,1,0,0]` | `73a5c0d50de6` | `d45bfd451f5b` |
| 21 | **+10,000 direct append** | **64,000** (+10,000) | 7,250 | `[384000,1,0,0]` | `[43500,1,0,0]` | `0a28daed34a0` | `9b5842e5bc02` |
| 30 | before burst | 60,611 | 6,878 | `[363666,1,0,0]` | `[41268,1,0,0]` | `c4c351a50d96` | `d929836ea7b1` |
| 31 | **+20,000 GPU burst** | **80,048** (+19,437) | 26,823 | `[480288,1,0,0]` | `[160938,1,0,0]` | `06b2a8f96db4` | `57a0661fa5c6` |
| 60 | decay | 63,728 | 24,974 | `[382368,1,0,0]` | `[149844,1,0,0]` | `42f707fd3daf` | `2ee3164ce5a3` |
| 90 | decay | 34,236 | 12,863 | `[205416,1,0,0]` | `[77178,1,0,0]` | `101b7ccd0427` | `2f30ea450f73` |

* **append receipt** — `slot_offset 60000`, `slot_count 10000`, active 70000: `pt_p` **640,000 B**
  (partial, at byte offset 3,840,000), `pt_tr` 320,000 B, `gpu_burst=false`.
  `spawn_metrics.append_state_uploads = 1`, `append_state_bytes_uploaded = 640000`.
* **burst receipt** — `slot_offset 70000`, `slot_count 20000`, active 90000:
  `particle_state_bytes_uploaded = 0`, `burst_descriptor_bytes_uploaded = 80`,
  `gpu_burst = true`, `spawn_metrics.burst_dispatches = 1`.
* **new slots are in the alive list / stepped in the same frame** — slots 60000 & 69999 are in
  the step-21 alive list, slots 70000 & 89999 in the step-31 list; slot 60000 `age =
  0.016666668`, seed 900000; slot 70000 `age = 0.016666668`, seed 777777; slot 89999 seed
  20316800 = `777777 + 19999 * 977`.
* **no full-state upload** — whole-array `pt_p` uploads 1 (6,400,000 B at the seed only),
  `resident_seeds 1`, `trail_ring_uploads 1`, `counter_resets 1`, `particle_state_uploads`
  stays 1 after append and after burst. Incremental bytes: 640,000 + 320,000 (append) + 80
  (burst descriptor) = **960,080 B**, vs 6,400,000 B for a whole-state upload.
* **steady after the burst** (steps 32..90, 59 steps): `particle_state_uploads 0`,
  `trail_ring_uploads 0`, `counter_resets 0`, `resident_seeds 0`, `uniform_uploads 59`,
  `resident_steps 59`; allocations `buffers_created 0`, `textures_created 0`,
  `bind_groups_created 0`, `buffer_bytes_allocated 0`.
* **compaction still GPU-driven** — 90 steps → `alive_compaction_steps 90`,
  `compaction_dispatches 270`, `indirect_arg_cpu_uploads 0`; `args_consistent` on all 7
  checkpoints.
* **overflow** — a further 10,001-slot append is rejected; active stays 90,000;
  `spawn_rejections 1`.
* **deterministic two-run digests** — two fresh runners produce identical alive-set, trail-set
  and particle-state sha256 at all 7 checkpoints (and identical receipts/metrics).
* allocation note: seed pool = 19 buffers / 65,453,072 B / 3 bind groups; after the checkpoint
  readbacks + first burst = 27 / 112,333,184 B / 4 (the extra bind group is the burst bind
  group `pt_burst_bg`; the extra buffers include verification staging buffers, which are
  harness-only). The 59 post-burst steady steps allocate nothing.
* harness wall clock for the 90-step script incl. 7 readbacks + sha256: ~11.2 s (debug build).
  **No GPU timing is claimed in this slice** (see Limits).

## Evidence — unified renderer (`receipt.json.unified`, 160×160, 25,600 px)

| frame | alive | trail | billboard args | HDR sha256 — spawned run | HDR sha256 — aligned control |
|---|---|---|---|---|---|
| seed (1) | 256 | 32 | `[1536,1,0,0]` | `fd0aead56a0c…` | `fd0aead56a0c…` (equal) |
| pre_spawn (2) | 256 | 32 | `[1536,1,0,0]` | `40bda3857604…` | `40bda3857604…` (equal) |
| **spawn frame (3)** | **448** | **140** | `[2688,1,0,0]` | `1e34aca9b6e6…` | `5cf96323cc33…` |
| after_spawn_1 (4) | 448 | 140 | `[2688,1,0,0]` | `e659fc409ab6…` | `9138ebf93c93…` |
| after_spawn_2 (5) | 448 | 140 | `[2688,1,0,0]` | `f945dfcd8b72…` | `2bc1bd11cbf3…` |

* alive **256 → 448** (+192 = 96 append + 96 burst) at the spawn frame; all frames
  `args_consistent`; billboard `vertex_count = alive * 6` (2688).
* unified residency after 5 frames: `particle_state_uploads 1` (32,768 B = 512 slots × 64 B at
  the seed), `trail_ring_uploads 1`, `counter_resets 1`, `resident_seeds 1`, `uniform_uploads 5`,
  `resident_steps 5`. Spawn metrics: `append_state_uploads 1` / 6,144 B,
  `burst_descriptor_uploads 1` / 80 B, `burst_dispatches 1`, `spawn_slots_appended 192`.
* spawn frame allocation delta: **buffers 1 (80 B), bind groups 1, textures 0** (the burst
  uniform + its bind group). after_spawn_1 and after_spawn_2 allocate **0 buffers / 0 bind
  groups / 0 B**.
* **aligned control** — off, seed and pre-spawn HDR hashes are byte-identical between the
  spawn run and the twin no-spawn control (`diff_pre_spawn_vs_control` = 0 px changed).
  At the spawn frame: **6,815 / 25,600 pixels changed (26.62 %)**, mean |ΔHDR| 0.1564,
  max 15.481, peak 7.41 → 16.55. Spawn frame vs its own previous frame: 7,039 px changed.
  Next frame vs control: **6,825 px** changed (mean 0.1590, max 17.263) — still visible.
* **replay** — a third renderer replays the spawn sequence from scratch: all 5 HDR/RGBA8
  digests + alive counts and the off hash equal the first spawn run.

## Captures

| file | what |
|---|---|
| [capture-off.png](capture-off.png) | no particles |
| [capture-pre-spawn.png](capture-pre-spawn.png) | 2 resident steps, 256 alive |
| [capture-spawn.png](capture-spawn.png) | spawn frame: 96 append + 96 GPU burst, 448 alive, args `[2688,1,0,0]` |
| [capture-control-spawn.png](capture-control-spawn.png) | aligned twin control, same frame without spawns (256 alive) |
| [capture-spawn-minus-control.png](capture-spawn-minus-control.png) | `sqrt`-tonemapped, max-normalized `|HDR(spawn) − HDR(control)|` |
| [capture-after-spawn.png](capture-after-spawn.png) | next resident frame (after_spawn_1), spawns still visible |

## Commands (this session, isolated target dir)

```bash
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
export CARGO_TARGET_DIR=/tmp/foreplay-continuum-spawn-target

cargo test -p foreplay-render --lib gpu_particles_advanced::tests
# -> 6 passed; 0 failed (5 pre-existing + new gpu_runner_spawn_burst_channel_updates_alive_list_without_full_upload)

cargo test -p foreplay-render --lib unified_particles_indirect_alive_compaction_and_dead_control_metal
# -> 1 passed; 0 failed
cargo test -p foreplay-render --lib unified_hdr_multimesh_indirect_gdshader_lightmap_and_particles_metal
# -> 1 passed; 0 failed

cargo run -p foreplay-player --bin continuum_spawn_channel_proof -- \
    --out docs/design/continuum-spawn-channel-v1
# -> PASS 25/25 checks (receipt.json + manifest.json + 6 PNGs written)
```

* `gpu_particles_advanced::tests` → **6 passed, 0 failed** (includes the new
  `gpu_runner_spawn_burst_channel_updates_alive_list_without_full_upload`, which covers the
  direct append, GPU burst, same-frame alive-list/args increase, no re-seed, overflow
  rejection, the input-carried one-shot path and two-run digest equality).
* `unified_particles_indirect_alive_compaction_and_dead_control_metal` → **1 passed** and
  `unified_hdr_multimesh_indirect_gdshader_lightmap_and_particles_metal` → **1 passed**
  (existing indirect/compaction regressions after the accessor addition).
* proof → **PASS, 25/25 checks**.

## Limits / NOT claimed

* **Sub-emitters on the resident path are still NOT implemented.** `step_resident` still
  rejects `sub_emitter.is_some()` (the stateless oracle keeps them). The spawn channel is an
  explicit input (append records / burst descriptor); it does not consume per-step
  collision/death events.
* **No GPU timing in this slice.** Only harness wall clock (~11.2 s for the 90-step script with
  7 readbacks, debug build) is recorded; no particle-step ms, 60 Hz or p95 claim. The Wave E
  timing numbers remain in [continuum-indirect-scale-v1](../continuum-indirect-scale-v1/README.md).
* **No unified encoder GPU profile** (same pre-existing Metal timestamp limitation as Wave E).
* **Spawn does not recycle or sort slots**: appends are strictly at the active tail; once the
  reserved capacity is exhausted further spawns are rejected (no wrap/overwrite). Dead slots
  remain in the slot range and are simply skipped by the alive list (compaction unchanged).
* The seed uploads dead-filled slots up to the reserved capacity (one-time, e.g. 6.4 MB for
  100k capacity); that is counted in the seed's `particle_state_bytes_uploaded`, not per step.
* The input batches are **one-shot per call**: resubmitting the same input appends again
  (subject to capacity). Spawns cannot be attached to the seeding call (rejected).
* **Cross-backend**: Apple M5 / Metal integrated GPU only. No multi-backend validation.
* **No Tessera, editor, IR recipe, `ContinuumWorld` or scene-node trigger changes**; no
  production-runtime attachment changes in `foreplay-player/src/runtime.rs` (the existing
  `ContinuumParticleProducer` path is untouched).
* `telemetry.triangles` still excludes GPU-driven particle triangles (as in Wave E); use the
  compaction readback's indirect args.

## Files changed by this slice

* `crates/foreplay-render/src/gpu_particles_advanced.rs` — `ParticleBurst`,
  `ParticleBurstUniforms`, `GPU_PARTICLES_BURST_WGSL`, input fields/builders,
  `ParticleSpawnMetrics` / `ParticleSpawnReceipt`, resident capacity/active bookkeeping,
  `append_resident_particles`, `burst_resident`, accessors, seed padding; new unit test.
* `crates/foreplay-render/src/unified_pipeline.rs` — one additive accessor
  `particle_spawn_metrics()` (+ import); no particle logic change.
* `crates/foreplay-player/src/bin/continuum_spawn_channel_proof.rs` (new).
* `docs/design/continuum-spawn-channel-v1/` — this README, `receipt.json`, `manifest.json`,
  6 PNG captures.
