# M2 Report — `wgpu-core 30.0.2` Metal `(wgpu internal) Pre Pass` Split Assassin

- **Patch artifact:** [`patches/wgpu-core-elide-empty-prepass.patch`](file:///tmp/wt-amok-6moon/patches/wgpu-core-elide-empty-prepass.patch) (10,883 bytes, 305 lines, 7 files inside `wgpu-core-30.0.2`)
- **Dry-run verification:** `patch --dry-run -p1 -d ~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/wgpu-core-30.0.2 < patches/wgpu-core-elide-empty-prepass.patch` → **PASS (exit 0, 7/7 files cleanly patched, zero fuzz, zero offset)**.
- **Cargo registry / workspace mutations:** **None.** `~/.cargo/registry/`, `Cargo.toml`, `Cargo.lock`, and all repo Rust files are untouched. `cargo` was not run.

---

## 1. Truth Check & Exact Root Cause (`file:line`)

The claim in [`docs/moonshots/frame-call-xray/SCOUT_GPU_WGPU.md`](file:///tmp/wt-amok-6moon/docs/moonshots/frame-call-xray/SCOUT_GPU_WGPU.md#L16) and [`docs/amok/frame-call-xray/xray_baseline.json`](file:///tmp/wt-amok-6moon/docs/amok/frame-call-xray/xray_baseline.json#L41-L78) is **substantially TRUE, with 3 important nuances**:

### Confirmed Root Cause (`wgpu-core-30.0.2`)
1. **Compute pass (`src/command/compute.rs:928-957`):** After `end_compute_pass()`, `encode_compute_pass` unconditionally calls:
   - `parent_state.raw_encoder.close()` (`compute.rs:928`)
   - `parent_state.raw_encoder.open_pass(hal_label(Some("(wgpu internal) Pre Pass"), device.instance_flags))` (`compute.rs:933-939`)
   - `fixup_discarded_surfaces(...)` (`compute.rs:940-946`)
   - `CommandEncoder::insert_barriers_from_tracker(...)` (`compute.rs:947-952`)
   - `parent_state.raw_encoder.close_and_swap()` (`compute.rs:954-957`)
   - **Zero emptiness checks.** Even with zero discarded-surface fixups and zero barriers, it opens and commits a brand-new `MTLCommandBuffer` inserted before the compute pass CB.
2. **Render pass (`src/command/render.rs:2716-2765`):** After `state.info.finish(...)`, `encode_render_pass` unconditionally calls:
   - `parent_state.raw_encoder.close()` (`render.rs:2716`)
   - `encoder.open_pass(hal_label(Some("(wgpu internal) Pre Pass"), device.instance_flags))` (`render.rs:2724-2729`)
   - `fixup_discarded_surfaces(...)` (`render.rs:2731-2737`)
   - `pending_query_resets.reset_queries(...)` (`render.rs:2739-2741`)
   - `CommandEncoder::insert_barriers_from_scope(...)` (`render.rs:2743-2748`)
   - `device.indirect_validation.draw.inject_validation_pass(...)` (`render.rs:2750-2761`)
   - `encoder.close_and_swap()` (`render.rs:2765`)
   - **Zero emptiness checks.** Even when `fixups`, `query_resets`, `barriers`, and `indirect_draw_validation_batcher` are all empty, it emits an empty `(wgpu internal) Pre Pass` CB.
3. **Why each Pre Pass costs a real Metal CB (`wgpu-core-30.0.2` + `wgpu-hal-30.0.2`):**
   - `src/command/mod.rs:816-828`: `open_pass` always calls `self.raw.begin_encoding(hal_label)`.
   - `src/command/mod.rs:685-687, 725-734`: `close_and_swap` calls `self.raw.end_encoding()` and `self.list.insert(index, cmd_buf)`.
   - `wgpu-hal-30.0.2/src/metal/command.rs:479-520`: `begin_encoding` allocates a new `MTLCommandBuffer` (`commandBuffer()` or `commandBufferWithUnretainedReferences()`) and increments `command_buffer_created_not_submitted` against `adapter::MAX_COMMAND_BUFFERS`.
   - `wgpu-hal-30.0.2/src/metal/command.rs:582-592`: `transition_buffers` and `transition_textures` are **literally empty no-op functions `{}`**.
   - `wgpu-hal-30.0.2/src/noop/command.rs:61-71`: same empty no-ops.
   - `wgpu-hal-30.0.2/src/metal/mod.rs:784-797`: `Queue::submit` calls `cmd_buffer.raw.commit()` on every single CB in the list.

### Three Important Nuances Discovered in Source
1. **Compute passes *can* populate `pending_discard_init_fixups`:** `src/command/pass.rs:160` (`flush_bindings_helper`, shared by compute and render) pushes discarded-texture init fixups when a bind group reads a texture left discarded (`StoreOp::Discard`) by an earlier render pass. So the patch **must** check `!pending_discard_init_fixups.is_empty()` in `compute.rs` as well as `render.rs`.
2. **Metal `reset_queries` is also a no-op (`wgpu-hal-30.0.2/src/metal/command.rs:853`):** Timestamp queries use `MTLCounterSampleBuffer` descriptors in `begin_render_pass`/`begin_compute_pass`. However, `QueryResetMap::reset_queries` (`src/command/query.rs:92-125`) calls `query_set.try_raw(snatch_guard)?`, so keeping the `!pending_query_resets.is_empty()` guard preserves both Vulkan/DX12/GLES resets and destroyed-query-set error checks on Metal.
3. **Separate unconditional `(wgpu internal) Transit` CB in `Queue::submit`:** `src/device/queue.rs:1449-1482` also unconditionally calls `baked.encoder.open_pass(Some("(wgpu internal) Transit"))` and `close_and_push_front()` once per `queue.submit()` (not per pass). That CB is **outside** this patch's scope because `initialize_buffer_memory` (`memory_init.rs:161`) and `initialize_texture_memory` (`memory_init.rs:261`) encode directly onto `self.encoder.raw` expecting it to be open; it is a smaller 1-per-submit follow-up (or eliminated by collapsing 5–7 submits → 1 submit).

> **Note:** `wgpu-hal-30.0.2` has zero occurrences of `"Pre Pass"`. Both `"Pre Pass"` sites live in `wgpu-core-30.0.2` (`compute.rs:936` and `render.rs:2726`).

---

## 2. Patch Summary & Safety Proof

### Changed Files in `wgpu-core-30.0.2`
| File | Change |
|---|---|
| `src/track/buffer.rs` | Add `pub(crate) fn clear_transitions(&mut self)` (`self.temp.clear()`). |
| `src/track/texture.rs` | Add `pub(crate) fn clear_transitions(&mut self)` (`self.temp.clear()`). |
| `src/command/query.rs` | Add `pub(crate) fn is_empty(&self) -> bool` on `QueryResetMap`. |
| `src/indirect_validation/draw.rs` | Add `pub(crate) fn is_empty(&self) -> bool` on `DrawBatcher`. |
| `src/command/mod.rs` | Add `CommandEncoder::barriers_are_noop(backend)` (`matches!(backend, wgt::Backend::Metal | wgt::Backend::Noop)`) and `CommandEncoder::drain_barriers_into_pre_pass(...)`. Leave existing `insert_barriers_from_tracker` and `insert_barriers_from_scope` (also used by `transition_resources.rs:89`) untouched. |
| `src/command/compute.rs` | Guard `open_pass("(wgpu internal) Pre Pass")` on `!pending_discard_init_fixups.is_empty()` or non-empty non-no-op barriers; skip barrier `Vec` allocations on Metal/Noop. |
| `src/command/render.rs` | Guard `open_pass("(wgpu internal) Pre Pass")` on `!pending_discard_init_fixups.is_empty() || !pending_query_resets.is_empty() || (device.indirect_validation.is_some() && !indirect_draw_validation_batcher.is_empty())` or non-empty non-no-op barriers; skip barrier `Vec` allocations on Metal/Noop. |

### Resource-State / Hazard / Barrier Invariant Proof
1. **Tracker state updates always execute:** On both compute (`set_from_tracker`) and render (`set_from_usage_scope`), `parent_state.tracker` is **always** updated with every resource used in the pass and its end state — before `clear_transitions()` or `drain_transitions()`. Subsequent passes, `queue.rs` (`insert_barriers_from_device_tracker`, `present`), and `validate_command_buffer` observe identical tracker state.
2. **Pending transitions never leak across passes:** `clear_transitions()` drains `self.temp` on Metal/Noop (no stale transitions survive into the next pass). On Vulkan/DX12/GLES, `drain_transitions()` runs unconditionally and opens the Pre Pass whenever either barrier `Vec` is non-empty.
3. **Ordering preserved when real pre-pass work exists:** Whenever `pending_discard_init_fixups`, `pending_query_resets`, or `indirect_draw_validation_batcher` is non-empty, `open_pass("(wgpu internal) Pre Pass")` executes first, runs `fixup_discarded_surfaces` → `reset_queries` → tracker update (and real barriers on non-no-op backends) → `inject_validation_pass`, and calls `close_and_swap()` identically to upstream.
4. **No backend over-assumption:** Only `wgt::Backend::Metal` and `wgt::Backend::Noop` are marked `barriers_are_noop` (verified empty `{}` bodies in `wgpu-hal-30.0.2`). `Vulkan`, `Dx12`, and `Gl` (which can emit `glMemoryBarrier` when `MEMORY_BARRIERS` is present) still emit every required barrier.
5. **Deferred query resolves preserved:** `parent_state.raw_encoder.close()` still closes every pass CB cleanly; skipping an empty `Pre Pass` avoids unnecessary `self.list.insert(len - 1, ...)` shifts that could invalidate `DeferredQuerySetResolve::insertion_point` (`src/command/query.rs:600`, `src/command/mod.rs:678-684`).
6. **Indirect draw validation equivalence:** `DrawBatcher::batches.is_empty()` is the exact early-return guard already at `src/indirect_validation/draw.rs:256-259`.
7. **Borrow-checker audit:** `parent_state.raw_encoder` (`&mut InnerCommandEncoder`, per `src/command/encoder.rs:39`), `parent_state.tracker`, `parent_state.snatch_guard`, `parent_state.indirect_draw_validation_resources`, and `parent_state.temp_resources` are disjoint struct fields. In `render.rs`, `let encoder = &mut *parent_state.raw_encoder;` and `let tracker = &mut *parent_state.tracker;` eliminate double-mut-ref mismatch. `transit` is dropped before `close_and_swap()`. (Compile check not yet run because `cargo` is disabled in this worktree.)

---

## 3. Expected Impact on Foreplay's 504 Pass Sites

From [`docs/amok/frame-call-xray/xray_baseline.json`](file:///tmp/wt-amok-6moon/docs/amok/frame-call-xray/xray_baseline.json#L41-L78):
- **Static pass sites:** **504** (`262` `begin_compute_pass` + `242` `begin_render_pass`; baseline estimate **`1,008` `MTLCommandBuffer`s** at 2×/pass, led by `foreplay-render`: 502 and `foreplay-player`: 176).
- **Per-pass reduction on Metal (steady state with zero discarded-init fixups, zero query resets, and zero indirect draw validation batches):**
  - `MTLCommandBuffer`s emitted per pass: **2 → 1 (−50%)**
  - `raw.commit()` calls in `Queue::submit`: **−50% of pass CBs**
  - `command_buffer_created_not_submitted` atomic churn: **−50% of pass CBs**
  - `Vec::insert(len - 1, ...)` swaps on `InnerCommandEncoder::list`: **eliminated**
  - Per-pass `buffer_barriers` / `texture_barriers` `Vec` allocations + `tex.inner.get(snatch_guard)` lookups in `TextureTracker::drain_transitions`: **eliminated on Metal**
  - Note: For full 15×–30× reduction on top of this patch, coalesce adjacent compute passes into fewer `ComputePass` objects and collapse multiple `queue.submit()` calls per frame into 1.
- **Note on passes with real pre-pass work:** Any pass that binds a previously discarded (`StoreOp::Discard`) uninitialized texture, runs a non-timestamp query reset, or records an indirect draw when `InstanceFlags::VALIDATION_INDIRECT_CALL` is enabled still emits its Pre Pass CB safely.

---

## 4. Opt-In `[patch.crates-io]` Instructions

We intentionally did **not** mutate `Cargo.toml` or `Cargo.lock` because:
1. Vendor-patching `wgpu-core` inside `Cargo.lock` pins a local filesystem path that breaks clean checkouts/CI for other developers and concurrent worktrees.
2. M2 was scoped to produce a verified, opt-in patch artifact without running `cargo` or modifying workspace manifests.

To test locally (opt-in):
```bash
# 1. Copy the exact cached crate to a local vendor dir (NEVER edit ~/.cargo/registry/)
mkdir -p vendor
cp -a ~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/wgpu-core-30.0.2 vendor/wgpu-core-30.0.2

# 2. Apply the patch
patch -p1 -d vendor/wgpu-core-30.0.2 < patches/wgpu-core-elide-empty-prepass.patch

# 3. Add to Cargo.toml (or a local .cargo/config.toml patch overlay):
# [patch.crates-io]
# wgpu-core = { path = "vendor/wgpu-core-30.0.2" }

# 4. Verify compilation & Metal frame timing
cargo check -p foreplay-render -p foreplay-player
```

When benchmarking on Metal, compare `MTLCommandBuffer` count in Xcode Metal Debugger / Instruments (or `wgpu` Metal logs) before and after: expect every clean compute/render pass to drop its preceding `(wgpu internal) Pre Pass` command buffer.
