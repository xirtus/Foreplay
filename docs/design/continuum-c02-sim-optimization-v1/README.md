# Continuum C-02 particle-step optimization — Wave M G4o

**Date:** 2026-12-22 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave M **G4o**
(optimize the exact 100k / trail 8 / sections 6 native `particle_step` p95 below 2 ms, preserving
outputs and determinism)

**Status: delivered. Exact-production G3 now PASSES: `particle_step` stage-bundle p95
1.596292 ms vs 3.591958 ms before (2.25×), 20/20 checks in [receipt.json](receipt.json).**
G2 (60 Hz delivered wall) is still FAIL and the alternative “sim + particle draw” reading of G3
is still FAIL — see below. This proof does not edit the C-02 closure gates or the closure board.

## Verdict

| gate | before (G4m) | after (this proof) | result |
|---|---:|---:|---|
| **G3 — exact-production `particle_step` p95 < 2 ms** | **3.591958 ms** (p50 3.158501) | **1.596292 ms** (p50 1.406710) | **PASS** (1.25× under the 2 ms threshold) |
| `particle_step` steady (steps 2..24, n=69) p95 | 3.411376 ms | 1.485874 ms | PASS |
| `surface_overlay` p95 | 7.629291 ms | 7.503749 ms | unchanged (not part of the sim gate) |
| G3 alt: `particle_step + surface_overlay` p95 | 11.221250 ms | 8.995916 ms | **FAIL** — this definition is not the gate metric |
| total GPU busy union p95 | 12.493292 ms | 10.199417 ms | still < 16.67 ms |
| **G2 — 100k particles at 60 Hz** | FAIL, `cpu_wall` p50 247.13 / p95 586.11 ms | FAIL, `cpu_wall` p50 80.73 / p95 122.84 ms | **FAIL (still)** |

The gate metric is the same definition G4m and the C-02 dossier used: the `particle_step` **stage
bundle**, the union of `MTLCommandBuffer.GPUStartTime..GPUEndTime` windows of its submit —
`cs_particles_step_pass`, `cs_consume_sub_emitters_pass`, `cs_compact_block_counts_pass`,
`cs_compact_scan_blocks_pass`, `cs_compact_scatter_pass`, `cs_build_trail_geometry_pass`
(its command buffer is relabelled `(wgpu internal) Signal` by wgpu, see below) — plus the
wgpu-internal bookkeeping command buffers of that submit. Pooled over **72** measured enabled
frames (3 fresh `PlayerRuntime` rounds × 24 steps), nearest-rank percentiles.

The recipe is byte-identical to G4m (sha256 `8e8b1c6e...`), 100,000 alive at step 1 → 47,420 at
step 24, dt 1/60 s, trail capacity 8, ribbon sections 6, seed 1337, `render_radius_scale = 0.16`,
same `PlayerRuntime` `render_offscreen_unified_hdr(192, 192)` BlockingCapture path. Nothing was
retuned.

### Determinism / output parity

* Alive series is identical in all 3 rounds (and equals the independent seed predicate on all 72
  frames): 100000 … 47420, same sequence as G4m.
* **Final HDR hash is byte-identical to G4m:**
  `15359df131510a7ec732bdbbace9d09f82d06e436b6a51c267a462e2b9d5e174` (all 3 rounds).
* GPU-written indirect args consistent on all 72 frames; alive/trail index lists strictly
  ascending and in range.
* All 72 measured frames: zero steady-state allocations, zero state uploads/counter resets,
  `compaction_readbacks=0`, indirect-arg CPU uploads 0.
* 20/20 checks pass (`checks.all_pass = true`).

## What the profile said (sub-pass timing)

Native per-command-buffer attribution is done by the same `continuum_metal_timing` interposition
as G4m, labelling every CB by its wgpu label. wgpu 30 puts **each compute pass in its own Metal
command buffer**, so the labels are per-pass windows; the last pass of a submit is relabelled
`(wgpu internal) Signal` by wgpu-hal (`raw.setLabel("(wgpu internal) Signal")` on
`command_buffers.last()`), which is the `cs_build_trail_geometry_pass` command buffer.

> **The wgpu timestamp fallback is not trustworthy on this host.** `step_resident_timed`'s
> 12-slot `ComputePassTimestampWrites` per-pass values do not sum to its own stage span
> (e.g. count 2.07 + scan 0.64 + scatter 0.29 + trail 2.61 + step 0.19 + sub 0.11 = 5.9 ms vs
> `total_ms` 2.92 ms; the spanning `alive_compaction_ms = ticks[4]..ticks[9]` reads 0.0).
> The timestamp sample is kept as [wgpu_timestamp_subpass.json](wgpu_timestamp_subpass.json)
> only as evidence of that inconsistency; **no number below comes from it**. The G4c indirect
> proof had already warned that compaction timestamps frequently read 0.0 / outliers.

### Before vs after (native per-CB GPU windows, ms, p50 / p95)

“Before” is the unmodified runner (1 round × 24 steps, n=24, [subpass_before.json](subpass_before.json));
“after” is 3 rounds × 24 steps, n=72 ([subpass_after.json](subpass_after.json)). All of it is the
same exact recipe and the same direct `step_resident` submit as the `PlayerRuntime` frame path
(producer `frame_input`, camera (0, 0.55, 3.6), frame index from tick).

| command-buffer label | before p50 | before p95 | after p50 | after p95 |
|---|---:|---:|---:|---:|
| `cs_particles_step_pass` | 0.1790 | 0.1923 | 0.1765 | 0.1918 |
| `cs_consume_sub_emitters_pass` | 0.1104 | 0.1120 | 0.1105 | 0.1118 |
| `cs_compact_block_counts_pass` | **1.9479** | 2.3091 | 0.2274 | 0.3878 |
| `cs_compact_scan_blocks_pass` | 0.6695 | 0.9281 | 0.3221 | 0.7779 |
| `cs_compact_scatter_pass` | 0.2923 | 0.3521 | 0.3888 | 0.5655 |
| `cs_build_trail_geometry_pass` (wgpu relabels it `(wgpu internal) Signal`) | **2.5774** | 2.6736 | **1.0882** | 1.1194 |
| wgpu-internal bookkeeping | 0.0063 | 0.0065 | 0.0063 | 0.0067 |
| **PARTICLE_STEP_BUNDLE (union of all CB windows)** | **3.2273** | **3.3728** | **1.3993** | **1.6926** |

The stage-bundle union is the gate number; the per-CB windows **overlap in GPU time** and must
not be summed. wgpu splits the single submit into independent Metal command buffers, so the
trail-geometry pass runs concurrently with the compaction chain. In the baseline windows the
trail CB spans 0.303 → 2.977 ms and the compaction chain 0.303 → 3.23 ms, so the union is the
longer stream, not their sum. That also explains the baseline oddity: the compaction-count pass
reads as “1.69 ms” not because the count itself is expensive but because it shares the GPU with
the 173 MB/step trail-geometry writes. (The baseline has no `cs_build_trail_geometry_pass`
label in the exact-timing series for the same reason — its CB is the `(wgpu internal) Signal` CB
that the exact-timing stage classifier inherits into the `particle_step` stage.)

**Dominant cost before:** trail geometry is the bandwidth bottleneck — 100,000 particles × 6
sections × 6 vertices × 48 B = **172.8 MB written per step**; the compaction count/scan/scatter
chain is stretched by the same contention. A pure-store experiment (replace the geometry math
with writing a constant 48 B `TrailVertex`) gave the same ~2.3 ms trail CB, i.e. the pass was
write-bandwidth bound, not compute bound.

## What changed

All changes are in `crates/foreplay-render/src/gpu_particles_advanced.rs` plus one vertex
shader/binding change in `crates/foreplay-render/src/unified_pipeline.rs`. No gate, dimension,
recipe, or readback path was disabled; the readback output type and fields are unchanged.

1. **Trail geometry dispatch restructure — section-major, coalesced.**
   `cs_build_trail_geometry` is now one invocation per **(particle, section)** (100k×6 = 600k
   threads, ceil(600k/64) workgroups; 2D workgroup split guards the 65535-per-dimension limit)
   instead of one invocation per particle looping 6 sections. Consecutive lanes own consecutive
   sections of the same particle and write six adjacent records, so the workgroup writes
   contiguous memory. The section geometry (ring points, tangents, side, a/b/c/d) is computed
   once for its six vertices. The same vertex values and the same order are written as before.
2. **Compact draw-only ribbon payload — 16 B/vertex instead of 48 B.**
   `cs_build_trail_geometry` now also writes `pt_ribbon_draw`, one `vec4<f32>` per vertex:
   `position.xyz` + the section colour alpha. The ribbon vertex shader
   (`vs_particle_ribbon_hdr`) reads that payload and takes the interpolated colour rgb from the
   particle storage (`pt_particles[pi].color_size.xyz`) which it already had bound; the
   per-vertex `normal_v` and u coordinate are not consumed by the draw. That cuts the per-step
   write payload to 57.6 MB.
   The explicit readback path is unchanged: `step_resident_with_readback` / `run_with_readback`
   still write the complete 48-byte `TrailVertex` (position + `normal_v` + colour) to
   `pt_ribbon` and copy it to `pt_rb_ribbon` exactly as before, so `AdvancedParticleSimOutput`
   parity (CPU oracle) holds. A `cascade.y` uniform flag (otherwise unused; set from the
   `readback` argument) selects the full TrailVertex write.
3. **Per-pass timestamp fields on `ParticleGpuStepTimings`** (diagnostic only):
   `compaction_block_counts_ms`, `compaction_scan_ms`, `compaction_scatter_ms` split the
   existing 12-slot query layout. The exact gate proof never uses them.
4. **Proof binaries** (`crates/foreplay-player/src/bin/`):
   * `continuum_c02_sim_subpass_proof.rs` — the per-compute-pass wgpu timestamp probe (kept as
     the evidence that the timestamp fallback is inconsistent on this host).
   * `continuum_c02_sim_native_subpass_proof.rs` — the native Metal per-command-buffer profile
     with per-label windows, the union gate bundle, and the exact producer `frame_input` seed
     driven through `AdvancedParticlesGpuRunner::step_resident`.

### Experiments that were rejected (measured)

| experiment | result |
|---|---|
| Field-wise “slim” write (`position_u` + `color` fields only, keeping 48 B stride) | **4.07 ms trail CB** (worse: partial-sector writes / strided 16 B stores). Reverted. |
| Vertex-major one-invocation-per-vertex (48 B payload) | 2.336 ms trail, bundle p50 2.713 / p95 3.033 — the 6× recomputed section math and the extra per-vertex loads ate most of the coalescing gain. Superseded by section-major. |
| Pure-store probe (write a constant 48 B vertex) | same ~2.3 ms as the full math at the 48 B payload → proven bandwidth bound. Pure-store at 16 B: bundle p50 1.426 / p95 1.802 → the remaining gap was per-vertex math; section-major closed it. |
| Skip `cs_consume_sub_emitters_pass` when no sub-emitter is configured | Not needed after the above; left unchanged (the exact recipe has `sub_emitter = None`; the pass is a ~0.11 ms no-op). |

## Measure

```
# exact production gate metric, native Metal MTLCommandBuffer GPUStart/End, 3 rounds × 24 steps
CARGO_TARGET_DIR=/tmp/foreplay-c02-sim-optimize-target \
  continuum_c02_exact_timing_proof --out docs/design/continuum-c02-sim-optimization-v1 \
  --rounds 3 --steps 24 --size 192 --repo-root .

# native per-command-buffer sub-pass profile (after; n=72). Gate proof is the command above.
CARGO_TARGET_DIR=/tmp/foreplay-c02-sim-optimize-target \
  continuum_c02_sim_native_subpass_proof --out <dir> --rounds 3 --steps 24 --repo-root .

# wgpu timestamp fallback probe (inconsistent on this host)
continuum_c02_sim_subpass_proof --out <dir> --rounds 1 --steps 24 --repo-root .
```

Build/run environment: Apple M5 / Metal / `IntegratedGpu` / macOS 27.0.1 (the same host class as
G4m), isolated target directory `/tmp/foreplay-c02-sim-optimize-target`. The primary
`receipt.json`/`series.json`/`native_timing_manifest.json` are the exact proof's own output from
a **synced main-tree** run at base commit `6e4aef31` (Round 68, which keeps other agents'
unrelated `unified_pipeline.rs` edits): `status=pass checks=20/20`, **G3 PASS** at **1.596292
ms**, G2 FAIL. The earlier pre-sync run in a clean detached worktree at `1894eb50` (Round 66,
needed because a concurrent `super-persona` WIP temporarily broke the shared build) passed the
same 20/20 checks with p95 **1.615458 ms**; its receipt is kept as
[premerge_worktree_receipt.json](premerge_worktree_receipt.json). The sub-pass before/after
profiles were taken in that isolated worktree, with the same recipe and the same runner submit.
The two source files were synced onto main (main's Round-67/68 edits to `unified_pipeline.rs`
were preserved: the shader change was applied by context). `manifest.json` lists the evidence
files and the measurement-time source hashes.

## Tests (all passed)

| suite | result |
|---|---|
| `cargo test -p foreplay-render --lib gpu_particles_advanced` | **11 passed** (incl. resident determinism, sub-emitter oracle parity, alive compaction/index lists, spawn/burst) |
| `... unified_pipeline::tests::unified_particles_indirect_alive_compaction_and_dead_control_metal` | **1 passed** (indirect alive compaction + dead control pixels) |
| `... unified_pipeline::tests::unified_hdr_multimesh_indirect_gdshader_lightmap_and_particles_metal` | **1 passed** (particle draw through unified pipeline) |
| `... unified_pipeline::tests::unified_steady_state_multiframe_zero_gpu_allocations_and_parity_metal` | **1 passed** |
| `cargo test -p foreplay-player --lib continuum_producer` | **7 passed** |

The oracle-parity tests exercise `*_with_readback`, which still writes the full 48 B
`TrailVertex`; the exact timing proof additionally re-checks the final HDR hash matches G4m:
`15359df131510a7ec732bdbbace9d09f82d06e436b6a51c267a462e2b9d5e174`. The 11 + 3 + 7 tests above
were run both in the isolated worktree and again on the synced main tree (same results).

## What this is not

* **Not G2.** The delivered 192×192 BlockingCapture render call is still 80.73 / 122.84 ms p50/p95
  (no presented/swapchain frame measured). Only the simulate-stage gate moved.
* **Not a claim about the “sim + draw” definition of G3.** `particle_step + surface_overlay`
  p95 is 8.995916 ms and still FAIL; surface_overlay is untouched. The gate definition G4m used
  is the `particle_step` stage bundle, and that is now 1.596292 ms.
* **Not cross-GPU/cross-backend.** One host: Apple M5 Metal.
* **Not a frame/presentation claim and not per-dispatch time from wgpu queries.** The sub-pass
  profile is native per-command-buffer Metal time; command-buffer windows may overlap.
* **No closure dossier/gate edit.** The C-02 closure board and `continuum-c02-closure-v1`
  gates were not edited by this proof.

## Files

* [README.md](README.md) — this document.
* [receipt.json](receipt.json) — exact production native timing, 20/20 checks, G3 PASS, G2 FAIL.
* [series.json](series.json) — per-frame per-stage GPU windows for the after run.
* [native_timing_manifest.json](native_timing_manifest.json) — the exact proof's manifest.
* [premerge_worktree_receipt.json](premerge_worktree_receipt.json) — the pre-sync isolated-worktree exact run (p95 1.615458 ms, 20/20).
* [subpass_before.json](subpass_before.json) / [subpass_after.json](subpass_after.json) — native
  per-CB sub-pass profiles (24 before / 72 after samples), with per-label stats and windows.
* [before_timing_1round_receipt.json](before_timing_1round_receipt.json) — same-host before
  timing (1 round; its 19/20 is only the 3-round stability check). The official 3-round “before”
  is G4m's [receipt](../continuum-c02-exact-timing-v1/receipt.json).
* [wgpu_timestamp_subpass.json](wgpu_timestamp_subpass.json) — the inconsistent wgpu
  per-pass timestamp sample kept as evidence for why native CB timing was used.
* Source: `crates/foreplay-render/src/gpu_particles_advanced.rs`,
  `crates/foreplay-render/src/unified_pipeline.rs`,
  `crates/foreplay-player/src/bin/continuum_c02_sim_subpass_proof.rs`,
  `crates/foreplay-player/src/bin/continuum_c02_sim_native_subpass_proof.rs`.
