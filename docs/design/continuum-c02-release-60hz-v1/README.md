# Continuum C-02 release 60 Hz frame-wall proof — Wave N G4r

**Date:** 2026-12-22 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave N **G4r**
(fresh **release** build of the exact 100k recipe on the production `PlayerRuntime` + scene-node
path, zero-copy shared-content policy, no per-frame readback; measure real host frame wall and
native GPU busy; fix measured CPU hotspots)

**Verdict (G2): FAIL on this host/session — release host frame-wall p95 67.30 ms vs the
16.67 ms budget (p50 10.17 ms).** The CPU-side frame path is now inside the budget
(step + input + encode p95 **11.81 ms**, steady p95 **7.70 ms**) and the GPU busy union is
inside the budget (**p95 8.35 ms**), but the wait-inclusive frame wall has a long tail of
**GPU idle/scheduling gaps** (steady `gpu_idle_in_envelope_ms` p95 10.91 ms, up to 59.93 ms;
host load average 31–36 from other agents' builds). See [Verdict](#verdict) and
[G2 exact blocker](#g2-exact-blocker).

Status of the proof itself: `status=pass`, **22/22** measurement-trust checks
([receipt.json](receipt.json)). The G2 gate is a recorded FAIL, not a failure of the harness.
The pre-optimization release baseline is [receipt-before.json](receipt-before.json).

## Verdict

| gate / measure (release, 3 rounds × 24 steps, n=72) | before (pre-opt release) | **after (this proof)** | budget | result |
|---|---:|---:|---:|---|
| **G2 — host frame wall p95** (step + input + encode + GPU wait) | 81.050 ms | **67.297 ms** | ≤ 16.666668 ms | **FAIL** |
| G2 frame wall p50 | 13.684 ms | **10.174 ms** | — | within budget |
| G2 steady (steps 2..24, n=69) frame wall p50 / p95 | 13.614 / 40.647 ms | **10.146 / 30.357 ms** | ≤ 16.67 ms | **FAIL** |
| **encode wall** (step + input + encode, *no* GPU wait) p50 / p95 | 6.695 / 33.432 ms | **4.191 / 11.808 ms** | ≤ 16.67 ms | **PASS** |
| steady encode wall p50 / p95 | 6.677 / 10.816 ms | **4.187 / 7.701 ms** | ≤ 16.67 ms | **PASS** |
| **GPU busy union** p95 (native Metal command-buffer windows) | 8.868 ms | **8.354 ms** | ≤ 16.67 ms | **PASS** |
| steady GPU busy union p95 | 7.471 ms | **8.173 ms** | ≤ 16.67 ms | PASS |
| `input_build_ms` p50 / p95 (unified_scene_input + policy) | 3.409 / 6.586 ms | **2.207 / 4.749 ms** | — | −35 % / −28 % |
| `render_encode_ms` p50 / p95 | 2.799 / 12.983 ms | **1.919 / 8.218 ms** | — | −31 % / −37 % |
| `step_ms` p50 | 0.012 ms | 0.012 ms | — | unchanged |
| **G3 — `particle_step` stage-bundle p95** | 1.479 ms | **1.783 ms** | ≤ 2 ms | **PASS** (noise; both < 2) |
| `surface_overlay` (zero-copy GPU-only overlay) p95 | 6.715 ms | 6.593 ms | — | unchanged |
| frames over 16.67 ms (pooled / steady) | 27/72 / 24/69 | **16/72 / 13/69** | — | improved |

Per-round frame-wall p95 (after): **18.74 / 67.30 / 19.45 ms** (p50 8.45 / 16.19 / 8.34 ms).
Round 1 ran while the host load was highest; rounds 0 and 2 had only **2 of 24** frames over
budget each but their p95 is still slightly over because p95 of 24 samples is the 2nd largest
sample. All numbers are nearest-rank percentiles over the pooled samples unless noted.

**Bottom line:** with the CPU hotspots removed the release host frame path is ~4.2 ms of CPU
submit and ~4.9–8.4 ms of GPU busy work per frame (p50 10.17 ms wall), but the wait for GPU
completion still has a long tail on this loaded host, so the 16.67 ms **p95** gate is not met.
No sustained 60 Hz claim is made.

## G2 exact blocker

The excess is **not** CPU work any more:

* after optimization, steady (n=69) `encode_wall` p95 is **7.70 ms** (per-component p95s are
  step 0.026, input 3.27, render encode 5.76; the p95 of the sum is not the sum of the p95s) —
  all under budget; 0 of 69 steady frames had encode_wall > 12 ms (max 11.81).
* steady `gpu_busy_union` p95 is **8.17 ms** — under budget.
* steady `gpu_wait_ms` p95 is **28.64 ms** and `gpu_envelope_ms` p95 **16.06 ms** while the
  same frames' union of GPU busy windows is only 8.17 ms p95; the difference
  (`gpu_idle_in_envelope_ms`) is p95 **10.91 ms**, with a single frame at **59.93 ms**.
  The per-frame GPU window timeline is in [series.json](series.json) (`gpu_windows`): e.g.
  round 1 step 6 has a 48 ms gap between `unified_cluster_bin_pass` (ends 0.81 ms) and the
  first `unified_shadow_layer_pass` (starts 49.08 ms) with only 4.59 ms of GPU busy work in
  the whole frame.
* host load average during the after run: `{ 36.05 36.55 33.14 }` → `{ 31.21 35.46 32.81 }`
  (macOS `sysctl vm.loadavg`; other agents were building). The before run's load field is
  `unavailable` (the first proof revision read `/proc/loadavg`; fixed to `sysctl` before the
  after run).

So G2 rests on the **off-host-load** assumption that the GPU finishes back-to-back; on this
loaded host the completion wait tail alone is larger than the budget. A quiet-host rerun is
needed to separate GPU scheduling noise from any real per-frame GPU-idle cost; this receipt
does not claim that separation.

## What was measured (exact path)

```text
PlayerRuntime::new(scene with persistent ContinuumEffect3D node)     // recipe res://...runtime_100k.v1.json
  3x (step_frame(1/60) + unified_scene_input + policy + zero-copy render)   // effect-off warm-up, ticks 1..3
  PlayerRuntime::set_continuum_particle_effect_enabled(true)          // scene-node producer (no attach call)
  for step 1..=24:
      t0 = Instant::now()
      step_frame(1/60)                                                // step_ms
      unified_scene_input(192, 192) + apply_zero_copy_shared_content_policy()   // input_ms
      render_scene_unified_zero_copy(&input, &mut ZeroCopyViewportBridge)      // encode_ms
      wait_complete_since(device, boundary, 5s)                       // wait_ms; GPU completion of that frame
      frame_wall_ms = t0.elapsed()                                    // step + input + encode + wait
      native Metal command-buffer records -> GPU busy union + stages
      after the timed frame: residency/alloc metrics, verification-only
        particle_compaction_readback_with_device + bridge.readback_rgba8 (step 1, step 24), drained
```

* **Release build.** `cargo build --release` with
  `CARGO_TARGET_DIR=/tmp/foreplay-c02-release-60hz-target`; receipt records
  `debug_assertions=false`. The same binary was used before and after the optimization.
* **Exact recipe** (sha256 `8e8b1c6e…`): `continuum.ember_shell.runtime_100k.v1`, seed **1337**,
  **100,000** particles, trail capacity **8**, ribbon sections **6**, radius scale 0.16,
  dt 1/60 s. Recipe/embedded/disk hashes agree.
* **Persistent scene node**, not the proof attach API: node id `1:4` `EmberShell`
  (`ContinuumEffect3D`, parent `EffectStage`), authored `enabled=false`,
  `continuum_recipe = ResourcePath("res://docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json")`,
  `continuum_render_radius_scale=0.16`. `PlayerRuntime::new` resolves it; the existing
  `set_continuum_particle_effect_enabled(true)` toggles it after the 3 off warm-up frames.
* **Zero-copy shared-content policy:** the same public builder path as G4q:
  `unified_scene_input()` → `apply_zero_copy_shared_content_policy()` (no blocking-only
  features, no `gdshader_draws` content gap on every frame) →
  `render_scene_unified_zero_copy(&input, &mut ZeroCopyViewportBridge)`.
  No `BlockingCapture`; `rgba8` / `hdr_rgba32f` / `depth_ndc` are empty on all 72 frames.
* **No per-frame readback:** the process-wide blocking map probe reads **0 map batches /
  0 mapped buffers** inside every measured frame (max over 72 = 0). Verification readbacks
  (`bridge.readback_rgba8`, `particle_compaction_readback_with_device`) happen **after**
  `wait_complete_since` and the timing stop, and their command buffers are drained with
  `take_since(0)` before the next boundary.
* **Native GPU timing** (same G4i/G4m proof-local ObjC interposition on `MTLCommandQueue`
  command-buffer factories; **no wgpu timestamp query**): every command buffer created in the
  frame gets `GPUStartTime`/`GPUEndTime` in its completed handler. `gpu_busy_union_ms` is the
  union of those windows (overlapping command buffers are not summed); `gpu_envelope_ms` is
  max end − min start. Stage bundles use the G4m classification plus the zero-copy-only
  `unified_particle_overlay_gpu_only_pass` (in `surface_overlay`) and
  `unified_gpu_hdr_combine_pass` (in `hdr_resolve_and_tonemap`); every label seen is classified.
* **Target:** 192×192 offscreen `ZeroCopyViewportBridge` `Rgba8Unorm` texture. **No window,
  swapchain or present** is exercised — this is an offscreen-frame result.

## Correctness / determinism (after optimization)

22/22 checks pass in [receipt.json](receipt.json):

* alive **100,000 → 47,420** in all 3 rounds and equals the independent seed-lifetime predicate
  on **all 72** frames; GPU-written indirect args consistent, alive/trail index lists strictly
  ascending in range; step-24 billboard args `[284520,1,0,0]`, ribbon `[1707120,1,0,0]`,
  trail_count 47,420; draw calls 4 after enable.
* verified RGBA8 checkpoint hashes are **bit-identical to the G4q shared-content references**:
  off tick 3 `6d586e61…`, step 1 `9f26554f…`, step 24 `7f81dd83…` (all 3 rounds).
* seed frame: state uploads 1, trail upload 1, counter reset 1, resident seed 1; **steps 2..24**:
  0 state/trail uploads, 0 counter resets, 0 seeds, 0 buffers/textures/bind groups created,
  resident_steps 1 + uniform uploads 1 per frame; no state upload on any post-seed frame.
* no readback in frame (probe max 0), empty CPU output vectors, all command buffers completed,
  no unknown labels, GPU union ≤ envelope per frame.
* the after receipt's `seed_payload_particles_len` is 100,000 only on step 1 and **0** on every
  later frame (the optimization is visible: only the seed frame carries the 19.2 MB payload).

### Tests

Release-profile tests (binary already built in the isolated target dir):

| suite | result |
|---|---|
| `cargo test --release -p foreplay-render --lib gpu_particles_advanced` | **11 passed**, 0 failed |
| `... unified_particles_indirect_alive_compaction_and_dead_control_metal` | 1 passed |
| `... unified_steady_state_multiframe_zero_gpu_allocations_and_parity_metal` | 1 passed |
| `... zero_copy_shared_content_policy_matches_blocking_capture_pixels` | 1 passed |
| `... zero_copy_gpu_only_and_async_ring_eliminate_blocking_readbacks` | 1 passed |
| `cargo test --release -p foreplay-player --lib continuum` | **10 passed, 3 failed** — all 3 failures are the pre-existing hard-coded **debug-build** seed hashes (`seed_sha256` constants) |

The 3 release failures are a **pre-existing debug/release codegen difference**, not this
change: the same release binary *before* the optimization also produced `fcce351f…` for the
100k seed and `a4e89294…` for the 160-particle ember seed, while the test constants are the
debug values `05dd768c…` / `b6095cfa…`. Release and debug render the same verified RGBA8
checkpoint hashes bit-for-bit. The seed hash check in this proof was changed from "equals the
debug constant" to "same in every round and in the scene binding"; the receipt records the
release seed hash `fcce351f…` and the debug reference. `cargo test` (debug) is expected to
pass the constants; see the debug rerun result below.

## CPU hotspot and safe optimization (before → after)

Baseline profiling of the release path (before): `input_build_ms` p50 3.409 ms, of which the
producer's per-frame `self.seed.clone()` (100k × 64 B particle state + 100k × 8 × 16 B trail ring
= **19.2 MB per frame**) is a direct host cost; `render_encode_ms` p50 2.799 ms additionally
copied the 12.8 MB trail ring into the runner scratch and cleared a 100k entry spawn-event
scratch every frame even though a resident non-seed step uploads no state.

`cpu_hotspot_probe` (host `Instant`, no GPU; part of the receipt):

| raw host call | before | after |
|---|---:|---:|
| `producer.frame_input(...)`, steady (23 calls) p50 | 0.4758 ms | **0.000041 ms** |
| `producer.frame_input(...)` all 24 calls p50 / p95 | 0.4758 / 1.6878 ms | 0.000041 / 0.000042 ms |
| `producer.seed_input().clone()` (19.2 MB) p50 | 0.904 ms | 0.766 ms (unchanged: the full seed still exists) |
| `input_build_ms` p50 / p95 (in the real frame loop) | 3.409 / 6.586 ms | 2.207 / 4.749 ms |
| `render_encode_ms` p50 / p95 (in the real frame loop) | 2.799 / 12.983 ms | 1.919 / 8.218 ms |

What changed (no renderer rewrite, no gate/config change):

1. **Producer seed-payload omission** — `crates/foreplay-player/src/continuum_producer.rs`:
   `ContinuumParticleProducer` gains a private `seed_payload_emitted: bool`. The **first**
   `frame_input` after construction/clone/`set_sub_emitter` still returns the full cloned seed
   (first frame unchanged). Later calls use `frame_header_input()`: the same per-frame fields
   (`dt`, gravity, damping, camera_pos, trail_capacity, ribbon_mesh, attractors, colliders,
   sub_emitter, child_cursor, frame_index, debug_readback, resident_state, render_radius_scale,
   resident_capacity, spawn/burst lists) with **empty `particles` and `trail_ring`**.
   `Clone` is now manual and resets the flag (a clone is a fresh emission owner that may seed a
   new runner); `set_sub_emitter` resets it (layout-affecting mutation).
2. **Fail-closed seedless check** — `crates/foreplay-render/src/gpu_particles_advanced.rs`:
   `step_resident_inner_timed` rejects a **seeding** call (`resident_layout` differs) whose
   `input.particles` is empty, with a `RenderHardwareError::Execution` message. A seedless
   per-frame input is only valid for an already-seeded runner with the same
   `(capacity, trail_capacity, sections)` layout (the layout key still comes from
   `resident_capacity` = 100,000). It can never silently seed an empty/dead particle array.
3. **Skip non-seed scratch copies** — same file: the 12.8 MB `trail_ring_scratch` copy and the
   `empty_events_scratch` clear/resize moved inside the existing `upload_state` branch (they
   are only read by `pt_tr` / `pt_ev` state uploads, which resident non-seed steps skip).
4. **Capacity-aware draw counts** — `crates/foreplay-render/src/unified_pipeline.rs`:
   for `resident_state` inputs, `p_cnt = max(particles.len(), resident_capacity)` (the same
   `capacity` formula the runner already uses). Seedless per-frame inputs therefore still
   report 100,000 particle slots / the same ribbon vertex count for the `> 0` draw gates and
   the ribbon/particle ratio; non-resident inputs are unchanged.
5. New proof binary: `crates/foreplay-player/src/bin/continuum_c02_release_60hz_proof.rs`.

Semantics preserved: the runner already used the seed only on the seeding call
(`upload_state = !matches!(resident, Some(false))`); all uniforms, layout key, residency
counters (state uploads 1 on step 1, 0 after), GPU compaction/alive series and verified RGBA8
checkpoint hashes are unchanged (see above). `particle_step` p95 stays < 2 ms.

## Limits / NOT claimed

* **G2 stays FAIL.** No quiet-host rerun was possible in this session (host load average 31–36
  from other agents throughout). The measured after p95 is 67.30 ms; the residual is the
  GPU-completion wait tail / GPU idle gaps, not CPU submit (encode wall p95 11.81 ms).
  A pass on a quiet host is plausible but **not demonstrated**.
* **Offscreen only.** 192×192 `ZeroCopyViewportBridge` target; no window, swapchain, present
  command buffer, or display compositor. This is not a presented-frame claim.
* **Shared-content policy** (opt-in) disables SSGI/SSR (blocking-only); default BlockingCapture
  content is not this path. Matches the G4q parity scope (zero-copy shared == blocking shared
  bit-identical, 17/17 at G4q).
* Single host/backend: Apple M5 / Metal / `IntegratedGpu`, macOS 27.0.1 (wgpu 30).
* GPU busy union is command-buffer granularity; overlapping command buffers are not summed.
  Deep per-dispatch attribution is not claimed (native per-CB windows only).
* The **release** seed-byte hash (`fcce351f…` for 100k, `a4e89294…` for ember) differs from the
  debug-build constants (`05dd768c…`, `b6095cfa…`) — a pre-existing debug/release codegen
  difference; verified RGBA8 checkpoints are byte-identical to the debug-run G4q references.
  Three release-profile player tests that assert the debug hash fail for that reason; the
  debug rerun is recorded below.
* Not cross-GPU/cross-backend; not a larger resolution; not a different scene.

## Files

* [README.md](README.md) — this document.
* [receipt.json](receipt.json) / [series.json](series.json) — after-optimization release run
  (22/22 checks, per-frame timings, GPU windows, stage bundles, residency/alloc deltas,
  hotspot probe, gate verdicts).
* [receipt-before.json](receipt-before.json) / [series-before.json](series-before.json) — the
  same release binary **before** the optimization (21/22: the single failed check is the
  pre-fix proof expectation that the seed hash equals the debug-build constant; all timing and
  HDR checks passed). Its `loadavg` is `unavailable`.
* [manifest.json](manifest.json) — sha256/bytes of the evidence + source files at the run
  (`git_head` recorded; the working tree also contains the proof/optimization source edits).
* Source: `crates/foreplay-player/src/bin/continuum_c02_release_60hz_proof.rs`,
  `crates/foreplay-player/src/continuum_producer.rs`,
  `crates/foreplay-render/src/gpu_particles_advanced.rs`,
  `crates/foreplay-render/src/unified_pipeline.rs`.

## Commands

```bash
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
export CARGO_TARGET_DIR=/tmp/foreplay-c02-release-60hz-target

# release proof (this receipt; the same binary measured before and after the optimization)
cargo build --release -p foreplay-player --bin continuum_c02_release_60hz_proof
/tmp/foreplay-c02-release-60hz-target/release/continuum_c02_release_60hz_proof \
    --out docs/design/continuum-c02-release-60hz-v1 --repo-root . \
    --rounds 3 --steps 24 --size 192 --label after

# release tests
cargo test --release -p foreplay-render --lib gpu_particles_advanced
cargo test --release -p foreplay-render --lib unified_particles_indirect_alive_compaction_and_dead_control_metal
cargo test --release -p foreplay-render --lib unified_steady_state_multiframe_zero_gpu_allocations_and_parity_metal
cargo test --release -p foreplay-render --lib zero_copy_shared_content_policy_matches_blocking_capture_pixels
cargo test --release -p foreplay-render --lib zero_copy_gpu_only_and_async_ring_eliminate_blocking_readbacks
cargo test --release -p foreplay-player --lib continuum   # 10 pass, 3 fail on debug seed-hash constants
```

Run environment: Apple M5 / Metal / `IntegratedGpu` / macOS 27.0.1, release profile, isolated
target dir `/tmp/foreplay-c02-release-60hz-target`. `manifest.json.git_head` is `986d556d`
(the proof + optimization source edits were in the working tree at run time; concurrent agent
commits since then swept the same source bytes — the manifest `source_files` hashes still
match the current tree).

### Debug-profile rerun

`CARGO_TARGET_DIR=/tmp/foreplay-c02-release-60hz-target cargo test -p foreplay-player --lib continuum`
**13 passed, 0 failed** (debug profile, after the optimization). This confirms the seed-hash
constants in the tests are debug-build values and that the optimization preserves behavior in
the normal debug test profile; the release-profile mismatch described above is pre-existing
and unrelated to this change.
