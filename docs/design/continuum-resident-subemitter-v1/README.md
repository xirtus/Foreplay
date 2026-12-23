# Continuum resident sub-emitters v1 — Wave G G4e

**Date:** 2026-12-21 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave G **G4e**
(Resident sub-emitters: make the resident step accept sub-emitters; deterministic GPU spawn
events; no full-state rewrite; alive list updates; no full-state upload)

**Status:** **PASS — 17/17 checks** in [receipt.json](receipt.json) · source hashes in
[manifest.json](manifest.json).

Authority: [closure board](../continuum-tessera-closure-board.md) ·
[spawn channel (G4d)](../continuum-spawn-channel-v1/README.md) ·
[indirect / scale (G4c)](../continuum-indirect-scale-v1/README.md).

The gap after Wave F G4d: `step_resident` still returned an error for
`sub_emitter.is_some()` — only the explicit spawn/burst channel and the stateless oracle
consumed sub-emitter events. This slice makes the **resident** step consume parent death /
collision events itself: the GPU expands them into a **reserved child-pool slice** inside the
resident capacity, in a deterministic order, without a per-step full-state upload, and the
same-frame GPU alive compaction updates `pt_alive` / `pt_trail_alive` plus both
`draw_indirect` argument blocks. No `unified_pipeline.rs` edit was needed.

## What landed — `gpu_particles_advanced.rs`

### 1. `step_resident` accepts `sub_emitter = Some(config)` (child_pool_len > 0)

* **Reserved child pool, no extra seed.** `child_pool_offset..child_pool_offset+child_pool_len`
  must lie inside the resident capacity (`max(particles.len(), resident_capacity)`). At the
  seed the active slot range is extended **once** to cover the pool end
  (dead pool slots, exactly like authoring a dead child pool in the stateless oracle). The
  layout key stays `(capacity, trail_capacity, sections)`, so this does not re-seed.
  `u.counts.x = active`, `u.counts.y = parent_limit = child_pool_offset` (only slots below the
  pool emit events), `u.trail_and_sub = [trigger, spawn_count]`, pool offset/length as in
  `to_uniforms()`.
* **Validation before mutation.** `child_pool_offset + child_pool_len > capacity`, or a
  non-finite sub-emitter parameter, returns `Err(RenderHardwareError::Execution)` before any
  spawn append / counter write / uniform upload. Active count and upload counters stay put.
* **No full-state upload.** Seed is still the only `pt_p` / `pt_tr` write and the only counter
  reset (`particle_state_uploads == 1`, `resident_seeds == 1`, `counter_resets == 1`). Every
  later step uploads only the existing 112-byte `pt_u` block; the sub-emitter counters are
  reset on the GPU by a new 1-thread pass, so there is no CPU→GPU sub-emitter descriptor.

### 2. Deterministic resident sub-emitter expansion — new `GPU_PARTICLES_SUB_EMITTER_WGSL`

The stateless oracle keeps its atomic event queue consumer (`cs_consume_sub_emitters`) and is
untouched. The resident path replaces that consumer with three atomic-free passes, so events
are processed in **ascending parent-slot order** (the same order as
`step_advanced_particles_cpu`):

1. `cs_sub_block_counts` — firing parents per 64-slot block (from the this-step
   `FLAG_COLLIDED` / `FLAG_DIED` flags, gate: `pi < parent_limit`, `spawn_count > 0`,
   `child_pool_len > 0`).
2. `cs_sub_scan_blocks` — single-workgroup exclusive scan of the per-block counts; lane 0
   writes the per-step `queued_events` total and advances the persistent child cursor
   (`spawned_children += total_events * spawn_count`). `parent_limit`/trigger match the
   stateless oracle's condition exactly.
3. `cs_sub_consume` — event rank = block prefix + rank within block →
   `child_idx = cursor_base + rank * spawn_count + k` →
   `slot = child_pool_offset + (child_idx % child_pool_len)`. Child record (position, inherited
   velocity + `hash_u32_unit` spread, lifetime, colour, radius, `[ALIVE, seed, 0, 0]`) is
   identical to the oracle's child construction; seed = parent seed ^ `frame_index`, child
   seed = `base + k * 977`.

The child ring is reusing the existing `pt_block_counts` buffer (sub passes use one `u32` per
block, the later alive compaction overwrites it with its own two-`u32` per-block layout in the
same encoder), a new small bind group `pt_sub_bg` (`pt_u`, `pt_p`, `pt_block_counts`, `pt_cnt`)
created at the seed, and three pipelines compiled in `AdvancedParticlesGpuRunner::new`.

**Counter semantics (resident):** `queued_spawn_events`, `parent_collisions` and `parent_deaths`
are per step — the new `cs_reset_sub_step_counters` pass zeroes them (via the existing
`pt_bg`, `[1,1,1]`) before `cs_particles_step`. `spawned_children` is **persistent**: it is the
child-ring cursor, seeded to `input.child_cursor` at the seed (`SimCounters.spawned_children`)
and grows by every child. `next_child_cursor` is read from that counter after readback and the
per-step `spawned_children` figure is `queued_events * spawn_count` (the stateless oracle keeps
its per-call reset semantics and the old `cursor + spawned_children` mapping). New accessors:
`resident_child_cursor_base()`, `resident_children_spawned_total()`.

**Timing wiring:** the deterministic sub-emitter stage occupies the existing `sub_emitter_ms`
window (query indices 2 → 3): encoder timestamps write 2 before the first pass and 3 after the
last; in the pass-timestamp (Metal) mode the first pass writes the begin index and the last pass
the end index (`encode_particle_pass` now takes optional begin/end indices). The old consumer's
timestamp 2 was written after its pass, so this also makes the sub-emitter timing window start
before the stage rather than after it. No timing number is claimed here.

**Determinism bound:** the rank/cursor mapping is collision-free while one step spawns no more
children than the child pool holds; then every child slot is written by exactly one invocation
and identical state gives identical output. The 100k proof's deterministic death schedule peaks
at **1,490 children per step ≤ 40,000 pool slots**. If a single step spawns more children than
the pool (ring wrap inside one step), two invocations can target the same overwritten slot and
the last writer is not defined — documented limit, not exercised.

### 3. Alive list and indirect args

No new compaction code: the existing deterministic 3-pass compaction already runs after the
sub-emitter stage and uses `counts.x = active` (which includes the pool), so children enter
`pt_alive` / `pt_trail_alive` and both `draw_indirect` argument blocks in the same step
(`billboard_args[0] == alive_count * 6`, `ribbon_args[0] == trail_count * sections * 6`,
`indirect_arg_cpu_uploads == 0`).

## Evidence — 100,000-slot resident script (`receipt.json.scale_runner`)

Seed: `capacity = 100,000`, **60,000 parents** with lifetimes 0.4–1.9 s (dt = 1/60 s, 120
steps, `OnDeath`), **40,000 child-pool slots** at offset 60,000 (`child_pool_len = 40,000`,
`spawn_count = 2`, child lifetime 3.0 s, seed 20261221). Seed extends active to 100,000 once.

| step | alive | gen0 parents alive | gen1 children alive | events | children this step | cursor | billboard args | trail |
|---|---|---|---|---|---|---|---|---|
| 1 | 60,000 | 60,000 | 0 | 0 | 0 | 0 | `[360000,1,0,0]` | 7,500 |
| 20 | 60,000 | 60,000 | 0 | 0 | 0 | 0 | `[360000,1,0,0]` | 7,500 |
| 30 | **63,967** | 56,033 | **7,934** | 664 | 1,328 | 7,934 | `[383802,1,0,0]` | 7,018 |
| 45 | **73,952** | 46,048 | **27,904** | 682 | 1,364 | 27,904 | `[443712,1,0,0]` | 5,785 |
| 60 | **75,993** | 35,993 | **40,000** (ring full) | 696 | 1,392 | 48,014 | `[455958,1,0,0]` | 4,534 |
| 90 | **56,197** | 16,197 | 40,000 | 699 | 1,398 | 87,606 | `[337182,1,0,0]` | 1,979 |
| 120 | **40,000** | 0 | 40,000 | 0 | 0 | **120,000** | `[240000,1,0,0]` | 0 |

* **generations** — at every checkpoint `gen0_alive + gen1_alive == alive_count`,
  `next_child_cursor == 2 × (60,000 − gen0_alive)` and
  `children_this_step == events × 2`. Step 120: all 60,000 parents dead → **120,000 children
  spawned** over the run into the 40,000-slot ring (**3 ring wraps**), 40,000 children alive.
* **heads/trails at step 120** — alive list head slot **60,000**, tail **99,999**; trail list
  empty (the 7,500 trail emitters were parents and are all dead). Ring: next-write slot
  **60,000**, newest child slot **99,999**; newest child probe: alive, age 0.1, lifetime 3.0,
  radius 0.03, colour `[0.2,0.85,0.45]`, seed 3638955060; next-slot (oldest ring child) probe:
  age 0.58333343, seed 2437438000. (Checkpoints at 30/45/60/90 carry the head/trail/ring
  probes for those steps in the receipt: e.g. step 60 alive head 2 / tail 99,999, trail head 24,
  ring next 68,014, newest 68,013.)
* **no overflow** — all alive indices stay `< 100,000`; every one of the 60,000 parent slots
  keeps its authored `state_meta[1]` seed at all 7 checkpoints (children only write
  `[60,000..100,000)`); deterministic death-schedule peak 1,490 children/step ≤ 40,000; a
  `child_pool_len = 40,001` request (pool end 100,001) is rejected, active stays 100,000 and
  `particle_state_uploads` stays 1.
* **no full-state upload after seed** — end residency: `particle_state_uploads 1` /
  `particle_state_bytes_uploaded 6,400,000`, `trail_ring_uploads 1`, `counter_resets 1`,
  `resident_seeds 1`, `uniform_uploads 120`, `resident_steps 120`. Post-seed delta (steps
  2..120): state uploads 0, state bytes 0, trail uploads 0, counter resets 0, seeds 0,
  uniform uploads 119.
* **zero post-seed allocation** — after the first checkpoint's readback staging buffers exist,
  steps 2..120: `buffers_created 0`, `bind_groups_created 0`, `textures_created 0`,
  `buffer_bytes_allocated 0` (476 bind-group reuses / 1,357 buffer reuses). Cumulative seed
  pool: 23 buffers / 81,613,104 B / 4 bind groups (includes 4 harness readback staging buffers,
  800,032 B, created at the first checkpoint).
* **compaction + indirect args on GPU** — `alive_compaction_steps 120`,
  `compaction_dispatches 360`, `indirect_arg_cpu_uploads 0`, all 7 checkpoints
  `args_consistent`, `billboard_args[0] == alive × 6`.
* **two-run digests** — two fresh `AdvancedParticlesGpuRunner`s run the same 120 steps; the
  particle-state, alive-index-set, trail-index-set SHA-256 digests, both arg blocks, counters,
  cursor and ring probes are identical at all 7 checkpoints (and the residency/compaction
  counters match). Example step-120 particle-state sha256 `8c6adc55985b1802…`, alive-set
  sha256 `d4fb6637c585b762…`.
* harness wall clock **6.14 s** for the 120-step script (debug build, incl. 7 readbacks);
  **no GPU timing claim**.

## Unit tests (all 8 pass)

```text
gpu_particles_advanced::tests ... 8 passed; 0 failed
```

New (in `gpu_particles_advanced.rs::tests`):

* `gpu_runner_resident_sub_emitter_matches_oracle_and_updates_alive_list` — 4 parents + 8-slot
  child pool, 4 resident steps with the same attractor/collider `OnCollision` setup as the
  stateless oracle parity test: counters (`queued_spawn_events`, `spawned_children`,
  `parent_collisions`, `parent_deaths`, `next_child_cursor`) and `state_meta`/seeds match
  `step_advanced_particles_cpu` at every step (position error < 1e-3, velocity < 1e-2);
  children enter the alive list and billboard args (10 alive at step 1, child slots 4..10);
  `particle_state_uploads == 1`, `resident_seeds == 1`, `counter_resets == 1`; a second fresh
  runner gives identical particle state + alive list at every step; an out-of-capacity child
  pool returns `Err` without touching active count or uploads.
* `gpu_runner_resident_sub_emitter_ring_wraps_in_reserved_capacity` — 6 `OnDeath` parents
  expiring one per step, `resident_capacity = 10`, child ring `[6..10)` (pool was **not** in
  the seed particle list): seed extends active to 10 without uploading state twice; per-step
  counts `[2,2,2,2,2,2]`, cursor 0→12 (3 ring wraps), alive series `[7,8,7,6,5,4]`, parent
  slots keep seeds, all alive indices < 10; two fresh runners identical; tail append rejected
  because the pool holds all remaining capacity.

Existing tests that still pass unchanged in outcome: stateless oracle sub-emitter parity
(`wgsl_gpu_particles_advanced_validates_and_matches_cpu_with_sub_emitters_on_wgpu`), spawn/burst
channel, alive compaction, resident persistence/determinism, default-run no-readback,
attractor/collider conservation. The old "resident rejects sub-emitters" assertion was replaced
with "sub-emitter without a child pool is a no-op; out-of-capacity pool is rejected without a
re-seed".

## Commands (isolated target dir)

```bash
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
export CARGO_TARGET_DIR=/tmp/foreplay-continuum-subemitter-target

cargo test -p foreplay-render --lib gpu_particles_advanced::tests
# -> 8 passed; 0 failed

cargo run -p foreplay-player --bin continuum_resident_subemitter_proof -- \
    --out docs/design/continuum-resident-subemitter-v1
# -> PASS 17/17 checks (receipt.json + manifest.json written)
```

## Limits / NOT claimed

* **No claim of full C-02.** This is the resident sub-emitter event slice only.
* **Determinism needs per-step children ≤ child_pool_len** (collision-free ring write). The
  proof schedule max is 1,490 ≤ 40,000; a single step that wraps the ring would have undefined
  overwrite order (atomic-free writes to the same slot).
* **Sub-emitters do not cascade**: children live at/after `child_pool_offset == parent_limit`,
  so they never emit events (same as the oracle's parent-limit rule). "Per generation" here is
  gen-0 parents → gen-1 children.
* **The stateless oracle is unchanged**: `run`/`run_with_readback` still use the atomic event
  queue consumer (`cs_consume_sub_emitters`); the deterministic three-pass expansion is
  resident-only. The 100k proof script is `OnDeath`; `OnCollision` parity is the unit test.
* **Only the runner-level proof**: no unified-renderer pixel capture and no unified full-frame
  GPU timing/profile in this slice; the harness wall clock (6.14 s) is not a GPU measurement.
* **Apple M5 / Metal only**; no cross-backend validation.
* **No Tessera / editor / IR recipe / scene-node / ContinuumWorld changes**; no
  `unified_pipeline.rs` edits (the unified frame path picks up the new resident behavior
  through `step_resident`, and no longer errors when the input carries a sub-emitter).
* `telemetry.triangles` still excludes GPU-driven particle triangles (unchanged from Wave E);
  use the compacted indirect args.

## Files changed by this slice

* `crates/foreplay-render/src/gpu_particles_advanced.rs` — `GPU_PARTICLES_SUB_EMITTER_WGSL`
  (3 deterministic passes), `cs_reset_sub_step_counters`, resident sub-emitter validation /
  active-range extension / per-step reset / pipeline + bind group + timing wiring, cursor
  semantics for `next_child_cursor` / per-step `spawned_children`, accessors
  `resident_child_cursor_base` / `resident_children_spawned_total`, two new unit tests, updated
  docs/comments.
* `crates/foreplay-player/src/bin/continuum_resident_subemitter_proof.rs` (new proof binary).
* `docs/design/continuum-resident-subemitter-v1/README.md`, `receipt.json`, `manifest.json`
  (new).
