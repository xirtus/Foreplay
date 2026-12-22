# Continuum sub-emitter cascade v1 — Wave H G4h

**Date:** 2026-12-22 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave H **G4h**
(Sub-emitter cascade: resident children may emit; deterministic order/cursor; capacity bounded;
no full-state upload)

**Status:** **PASS — 17/17 checks** in [receipt.json](receipt.json), source hashes in
[manifest.json](manifest.json). Unit tests: **11/11 passed** in
`gpu_particles_advanced::tests` (3 new cascade tests + 8 existing).

Authority: [closure board](../continuum-tessera-closure-board.md) ·
[resident sub-emitters (G4e)](../continuum-resident-subemitter-v1/README.md).

No `unified_pipeline.rs` edit was needed.

## What changed — `gpu_particles_advanced.rs`

### 1. Generation tag + opt-in cascade (`SubEmitterConfig::max_generation`, default 1)

* Authored particles are generation `0`. A particle of generation `g` emits only while
  `g < max_generation`; its children are generation `g + 1`. `max_generation = 1` is the legacy
  single-generation pool, `2` permits `gen0 -> gen1 -> gen2`, and the value is capped at the
  24-bit tag field (`MAX_SUB_EMITTER_GENERATION = 0x00ff_ffff`; larger values are rejected).
* Generation is stored in the **high 24 bits of `state_meta[0]`** (low byte keeps the existing
  flags); `AdvancedGpuParticle::generation()` / `with_generation()` expose it. `is_alive` and all
  flag checks are unchanged.
* With `max_generation > 1` the resident event window widens from `[0, child_pool_offset)` to
  the full active slot range, so generation-1 children living in the child ring emit. Children
  are created **after** `cs_particles_step`, so a child can only fire on the **next** step
  (`gen1` dies at step d+15 -> `gen2` appears at the end of step d+15; no same-step recursion).
* The stateless CPU oracle (`step_advanced_particles_cpu`) and stateless GPU consumer apply the
  same generation gate and tag children, so the stateless parity test covers a cascade too.
  Counter note: in cascade mode `parent_deaths` / `parent_collisions` count all emitting-range
  generations (as the widened `parent_limit` always did for gen0).

### 2. Frozen event snapshot — new 4th resident pass

Once children in the pool also emit, a parent slot can be overwritten by another invocation in
the same consume step. The resident deterministic path is now **four** passes:

1. `cs_sub_block_counts` — firing emitters per 64-slot block (slot `< parent_limit`,
   `generation < max_generation`, this-step flag matches trigger).
2. `cs_sub_scan_blocks` — exclusive block prefixes; lane 0 writes `queued_events`, the capped
   child budget and `overflow_children`, and advances the persistent `spawned_children` cursor
   by the **budget**, not the attempt count.
3. **`cs_sub_collect_events`** — freezes event records (`pos/seed/vel/spawn_count/generation`)
   into the existing `pt_ev` buffer at `event_rank`.
4. `cs_sub_consume` — reads only the snapshot (`events[event_idx]`) and writes children
   `cursor_base + event_idx * spawn_count + k` into the ring.

`GPU_PARTICLES_SUB_EMITTER_WGSL` now binds `pt_ev` as a fifth binding; the runner creates one
new pipeline (`sub_det_collect_pipe`) at init. Naga reserved-keyword note: the WGSL event field
is named `event_meta` (Rust field `meta` is unchanged); the full advanced shader validates and
runs.

### 3. Capacity bound and graceful rejection

* **Per-step child budget** = `min(queued_events * spawn_count, child_pool_len)`. Only
  `child_idx < budget` spawn; trailing children are dropped and counted in the new per-step
  `overflow_children` counter (`AdvancedParticleSimOutput::overflow_children`, `SimCounters`,
  `ParticleSubEmitterCounters`). Because at most `child_pool_len` distinct child cursor indices
  are handed out per step, two invocations can never write the same ring slot in one step —
  this removes the G4e "single step larger than pool is undefined" limit by construction.
* Validation before any mutation (`step_resident`): `max_generation >
  MAX_SUB_EMITTER_GENERATION` is rejected; a config whose `capacity * spawn_count` would
  overflow the 32-bit GPU budget is rejected; the existing child-pool bounds and finite
  parameter checks still apply. Rejections leave active count, upload counters and cursor
  unchanged.
* The stateless consumer spends `attempted_children` per call so it also grants at most
  `child_pool_len` child slots (cursor = budget, overflow counted). The stateless atomic queue
  ordering remains nondeterministic when several events fire in one step (pre-existing);
  counts/cursor match the CPU oracle, exact slot order is compared for one-event-per-step.
* **Recursion is bounded by `max_generation` and fixed GPU work per step**: no host recursion,
  no dynamic buffer growth; the generation gate stops gen-2 (or gen-N) deaths from emitting.

### 4. Counters / readback

New lightweight `read_subemitter_counters()` (24-byte `pt_cnt` copy, no particle/trail/ribbon
readback) returns `ParticleSubEmitterCounters { queued_events, spawned_children,
parent_collisions, parent_deaths, overflow_children, attempted_children }`; used by the proof
to check every step without full-state readbacks. `SimCounters` gained `overflow_children` and
`attempted_children` (per-step reset; `spawned_children` stays persistent for resident).
`ParticleSimUniforms` grew 112 -> 128 B (`cascade: [max_generation, 0, 0, 0]`);
`GpuSpawnEvent` grew 32 -> 48 B (`event_meta`).

## Evidence — 100,000-slot cascade script (`receipt.json.scale_runner`)

Seed: capacity `100,000`, **5,000 generation-0 parents** + **95,000-slot shared child ring**
(`child_pool_offset = 5,000`, `child_pool_len = 95,000`), `OnDeath`, `spawn_count = 4`,
`max_generation = 2`, `dt = 1/60 s`, child lifetime `14.5 dt` (dies 15 steps after birth),
70 steps. Parents die evenly over steps 2..21 (250/step). 11 full checkpoints; **every one of
the 70 steps** also reads only the 24-byte counter block. Two fresh runners replay the script.

| step | alive | gen0 | gen1 | gen2 | events | children/step | overflow | cursor |
|---|---|---|---|---|---|---|---|---|
| 1 | 5,000 | 5,000 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | 5,750 | 4,750 | 1,000 | 0 | 250 | 1,000 | 0 | 1,000 |
| 16 | 16,250 | 1,250 | 15,000 | 0 | 250 | 1,000 | 0 | 15,000 |
| 17 | 20,000 | 1,000 | 15,000 | 4,000 | 1,250 | 5,000 | 0 | 20,000 |
| 21 | 35,000 | 0 | 15,000 | 20,000 | 1,250 | 5,000 | 0 | 40,000 |
| 31 | 65,000 | 0 | 5,000 | 60,000 | 1,000 | 4,000 | 0 | 80,000 |
| 35 | 61,000 | 0 | 1,000 | 60,000 | 1,000 | 4,000 | 0 | 96,000 |
| 36 | 60,000 | 0 | 0 | 60,000 | 1,000 | 4,000 | 0 | 100,000 |
| 45 | 24,000 | 0 | 0 | 24,000 | 0 | 0 | 0 | 100,000 |
| 51 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100,000 |
| 70 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100,000 |

* **Cascade:** gen0 5,000 -> gen1 20,000 total -> gen2 80,000 total = **100,000 children**
  (`cursor = 100,000`), 95,000-slot ring wraps once (`100,000 % 95,000 = 5,000`). Step 17 is
  the measured three-generation coexistence (gen0 1,000 + gen1 15,000 + gen2 4,000). At step 36
  the full ring is written and the cursor is 100,000; gen2 deaths after that emit nothing
  (generation cap). Step 45/51/70 show the expected decay to zero.
* **Capacity/no overflow:** every one of the 70 step records has `overflow_children == 0` and
  `spawned_children == queued_events * 4`; peak `5,000` children/step <= `child_pool_len
  95,000`. All alive indices `< 100,000`; parent slots `[0..5,000)` keep authored seeds at all
  11 checkpoints. Ring next/newest slots: step 35 -> `6,000` / `5,999`, step 36+ ->
  `10,000` / `9,999`.
* **Separate cap probe:** 2 parents x spawn_count 4 into a 4-slot ring -> events 2, children 4,
  **overflow 4**, cursor 4, alive 4 (all gen1), deterministic across two runners. Validation:
  child_pool_len 95,001, `max_generation = MAX+1`, and `spawn_count = u32::MAX` all rejected
  with active count still 100,000 and `particle_state_uploads` still 1.
* **No full-state upload after seed:** `particle_state_uploads 1` (6,400,000 B = 100,000 x
  64 B), `trail_ring_uploads 1`, `counter_resets 1`, `resident_seeds 1`; `uniform_uploads
  70` / `resident_steps 70`. Post-seed delta: state uploads 0, state bytes 0, trail uploads 0,
  counter resets 0, seeds 0, uniform uploads 69.
* **Zero post-seed allocation:** after the step-1 checkpoint staging buffers exist, steps
  2..70: `buffers_created 0`, `bind_groups_created 0`, `textures_created 0`,
  `buffer_bytes_allocated 0` (908 buffer reuses / 276 bind-group reuses). Cumulative: 23
  buffers / 83,213,152 B / 4 bind groups.
* **GPU compaction + indirect args:** `alive_compaction_steps 70`,
  `compaction_dispatches 210`, `indirect_arg_cpu_uploads 0`; all checkpoints
  `args_consistent`, `billboard_args[0] == alive * 6`. Alive-list/particle-state SHA-256 digests
  at all 11 checkpoints are identical between two fresh runners (also identical per-step
  counter series).
* **Wall clock:** harness wall clock **7.64 s** (warm build, incl. 11 full readbacks + 70
  counter readbacks); not a GPU timing claim. Adapter: Apple M5, Metal, integrated GPU.

## Unit tests (all 11 pass)

```text
gpu_particles_advanced::tests ... 11 passed; 0 failed; 700 filtered out
```

New tests:

1. `gpu_runner_resident_sub_emitter_cascades_two_generations_with_oracle_parity` — 2 parents
   (`OnDeath`, spawn_count 2, pool 8, `max_generation = 2`), dt 0.1, child lifetime 0.2:
   generation alive series `[0,4,0] -> [0,4,0] -> [0,0,8] -> [0,0,8] -> [0,0,0]`, events
   `[2,0,4,0,0]`, children `[4,0,8,0,0]`, cursor `[4,4,12,12,12]`, parent_deaths
   `[2,0,4,0,8]`; every step matches `step_advanced_particles_cpu` (state_meta exact,
   position/velocity tolerance); two fresh runners bit-identical; control `max_generation=1`
   spawns no gen2 (`[4,0,0]` children). `particle_state_uploads == 1`, `resident_seeds == 1`,
   `counter_resets == 1`, `trail_ring_uploads == 1`.
2. `gpu_runner_resident_sub_emitter_cascade_caps_per_step_children` — 2 parents, spawn_count 4,
   4-slot ring: events `[2,0,4,0,0]`, children `[4,0,4,0,0]`, overflow `[4,0,12,0,0]`,
   cursor `[4,4,8,8,8]`; CPU oracle parity on counters + state_meta; two fresh runners identical;
   `max_generation = MAX+1` and `spawn_count = u32::MAX` rejected without mutation.
3. `wgsl_stateless_oracle_matches_cpu_for_cascaded_sub_emitters` — stateless GPU
   `run_with_readback` vs CPU for one-event-per-step cascade (`spawn_count=1`): alive generations
   `1,1,2,2,0`, events/children `[1,0,1,0,0]`, cursor `[1,1,2,2,2]`, state_meta/pos/vel parity.

Existing 8 pass unchanged in outcome: stateless sub-emitter parity, spawn/burst channel,
alive compaction, resident determinism, default-run no-readback, attractor/collider, and the
two G4e resident sub-emitter tests.

## Commands (isolated target dir)

```bash
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
export CARGO_TARGET_DIR=/tmp/foreplay-continuum-cascade-target

cargo test -p foreplay-render --lib gpu_particles_advanced::tests
# -> 11 passed; 0 failed; 700 filtered out

cargo run -p foreplay-player --bin continuum_subemitter_cascade_proof -- \
    --out docs/design/continuum-subemitter-cascade-v1
# -> PASS 17/17 checks (receipt.json + manifest.json)
```

## Limits / NOT claimed

* No full C-02 / unified-renderer pixel capture; runner-level resident cascade proof only.
* No GPU timing claim (harness wall clock only); Apple M5 / Metal only, no cross-backend
  validation.
* Stateless GPU atomic queue order is still nondeterministic when several events fire in one
  step (pre-existing); its counts/cursor match the CPU oracle, exact cascade parity test uses
  one event per step.
* Per-step overflow drops trailing children deterministically and counts them; pre-G4h
  multi-write single-step overflow semantics are intentionally replaced.
* Generation is hidden in `state_meta[0]` high 24 bits; authored code using those bits for
  anything else would conflict (none in this tree; only low-byte flags are used).
* No Tessera / editor / IR recipe / scene-node changes; no `unified_pipeline.rs` edit.

## Files changed by this slice

* `crates/foreplay-render/src/gpu_particles_advanced.rs` — generation constants/helpers,
  `SubEmitterConfig::max_generation`, 128-byte uniforms, `GpuSpawnEvent::meta` (WGSL
  `event_meta`), `SimCounters` overflow/attempted fields, 4-pass resident sub-emitter WGSL with
  frozen event snapshot and capped budget, stateless consumer generation/budget support,
  CPU oracle generation/cascade/budget parity, validation, `AdvancedParticleSimOutput::
  overflow_children`, `ParticleSubEmitterCounters` + `read_subemitter_counters`, 3 unit tests,
  updated doc comments.
* `crates/foreplay-player/src/bin/continuum_subemitter_cascade_proof.rs` (new proof binary).
* `crates/foreplay-player/src/bin/continuum_resident_subemitter_proof.rs` — one field added to
  its `SubEmitterConfig` literal (`max_generation: 1`) so it compiles after the new field.
* `docs/design/continuum-subemitter-cascade-v1/README.md`, `receipt.json`, `manifest.json` (new).
