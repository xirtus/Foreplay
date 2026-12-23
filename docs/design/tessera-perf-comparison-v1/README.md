# Tessera G3m — VisBuf vs legacy frame/submit cost for the 1,006,560-triangle LOD0 slice (v1)

**Date:** 2026-12-22
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave H **G3m — Perf comparison** (`tessera-perf-comparison-v1`)
**Status:** **repeatable benchmark + receipt delivered.** Both paths run at 1024×576 on the same
Apple M5 / Metal host, same camera and the same 1,006,560 triangles. The benchmark is a new
example only — `unified_pipeline.rs` timing code and `nanite_compressed_visbuf.rs` were **not**
edited by this slice. GPU timestamps passed the validation gate (16/16 samples per path across
two runs) but carry the Metal caveats below; the host was heavily loaded by other concurrent
work (load average **100.59 → 122.23**) so p95 tails are contention-contaminated. Not a main-view,
presentation or editor-frame claim.

Authoritative numbers: [`receipt.json`](receipt.json). Raw console output: [`run.log`](run.log).

## 1. What landed

* **New example** `crates/foreplay-render/examples/tessera_perf_comparison.rs` (this slice's
  only source change):
  * rebuilds the exact G3i scene: 700×720 displaced UV-sphere (1,006,560 triangles, 505,421
    vertices) → validated `ClusterDagBuilder` hierarchy (20,971 clusters, 7,923 LOD0 leaves) →
    `TesseraDagVisBufSelection::from_dag_selection_with_options` with the G3h hole-fix options
    (`HighPrecision16B` + `GlobalGridSnap::power_of_two(-12)`) → 7,923 work items / 3,019,680
    indices / 1,006,560 triangles → one persistent `HardwareCompressedVisBufRenderer`
    (raster dispatch `[7923, 1, 1]`);
  * legacy control: `UnifiedSceneRenderer` over the **same full-LOD0 mesh, camera and
    resolution**, one draw item, the G3i §2.5 reduced config (see §4);
  * measures warm-up + multiple alternating rounds of (a) CPU encode+submit wall, (b) sync frame
    wall submit→GPU-completion, (c) pipelined throughput, (d) best-effort validated GPU timestamp
    spans, and (e) a post-timing coverage parity readback (excluded from all timings);
  * writes the receipt with every raw sample, stats, validation facts, caveats and the exact
    command.
* **Docs:** this README, `receipt.json`, `receipt.sha256`, `run.log`.
* **Not changed:** `crates/foreplay-render/src/unified_pipeline.rs`,
  `crates/foreplay-render/src/nanite_compressed_visbuf.rs` (concurrent `tessera-hwqueue` edits were
  present in the worktree at run time — see §6), editor viewport code, Cargo manifests.

No new timing helper was added to the engine: the example keeps its own local stats/percentile
helpers, mirroring the existing `tessera_million_draw_slice.rs` convention
(`percentile` = nearest-rank: sorted index `round((n-1)*p)`).

## 2. Protocol (receipt `timing_protocol`)

| step | value |
|---|---|
| resolution / camera | 1024×576, fov 40°, same `PerspectiveCamera3D` eye/near/far as G3i |
| warm-up | 4 frames per path, alternating order, never recorded; one GPU-wide `poll(wait)` after |
| CPU submit rounds | **5 rounds × 8 frames = 40 samples per path**; round order alternates visbuf→legacy / legacy→visbuf |
| before each timed frame | `device.poll(wait_indefinitely)` **outside** the timer → queue empty, so `queue.submit` does not block on GPU back-pressure |
| CPU submit wall | `Instant` around the public submit entry point only (`renderer.render(...)` / `unified.render_frame_zero_copy(Some(&device), &input, None)`); includes uniform writes, CPU mesh packing (legacy), encoding and `queue.submit` |
| sync frame wall | same timer started before submit, stopped after the next `device.poll(wait_indefinitely)` — CPU submit + GPU execution + driver sync; **not** a GPU timestamp |
| pipelined throughput | 5 rounds × 8 frames per path: submit the whole round with no intermediate wait, then one `poll(wait)`; wall / 8 = steady-state frame throughput (CPU- or GPU-bound, whichever is slower) |
| GPU timestamps | 2 independent runs × 8 samples per path; shared persistent `QuerySet` with a disjoint 2-slot range per sample; around the frame's own submit: begin marker → frame submit → end marker; query set resolved **twice only after completion**, both resolves must be bit-identical; pairs must be nonzero, `end >= begin`, nonzero duration, span ≤ the same sample's synchronized wall, and not all identical. Any failure ⇒ `not_measured` (raw ticks retained, no timing number) |
| parity check | after all timing: `read_back_frame` (visbuf) + `capture_frame_with_blocking_readback` (legacy), IoU; excluded from every timing |

Readback overhead is excluded: the visbuf `render()` path has no staging buffer / `map_async`;
the legacy control is called via `render_frame_zero_copy(..., None)` (`ZeroCopyGpuOnly`) and its
zero-copy output buffers are asserted empty on every timed frame. Only the verification readback
after all timing maps buffers. The timestamp resolve/map reads happen after the per-sample span
is closed (and inside no wall-clock metric).

## 3. Measured result (Apple M5, Metal, IntegratedGpu, macOS 27.0.1; receipt authoritative)

Profiles: `TIMESTAMP_QUERY = true`, `TIMESTAMP_QUERY_INSIDE_ENCODERS = false`,
`TIMESTAMP_QUERY_INSIDE_PASSES = false`, `timestamp_period_ns = 1.0`; timestamp method
`pass_boundary_marker_dispatch` (non-empty marker compute pass; begin uses
`beginning_of_pass_write_index`, end uses `end_of_pass_write_index`).

### 3.1 CPU / wall metrics (ms)

| metric | VisBuf 7,923 items | legacy full LOD0 | legacy ÷ visbuf |
|---|---:|---:|---:|
| CPU encode+submit wall, **median** | **0.688** | **50.715** | **73.7×** |
| CPU encode+submit wall, p95 | 21.708 | 209.147 | — |
| sync frame wall (submit→poll wait), **median** | **7.518** | **82.283** | **10.9×** |
| sync frame wall, p95 | 59.260 | 218.470 | — |
| pipelined wall/frame, **median of 5 rounds** | **15.647** | **89.529** | **5.72×** |
| pipelined rounds min–max | 1.716–17.942 | 48.837–107.868 | — |

* CPU submit (40 samples each): visbuf min 0.213 / max 38.762 / mean 4.197; legacy min 11.418 /
  max 369.829 / mean 82.261.
* Sync frame wall (40 samples each): visbuf min 3.338 / max 79.097 / mean 17.308; legacy min
  20.386 / max 395.023 / mean 95.924.
* Pipelined per-round visbuf values: `[16.364, 6.542, 15.647, 17.942, 1.716]`; legacy:
  `[86.627, 90.690, 107.868, 89.529, 48.837]`.
* All 40 CPU-submit and 40 sync samples per path are in `receipt.json` under
  `results.<path>.cpu_submit_samples_ms` / `sync_frame_samples_ms`.

### 3.2 GPU timestamp spans (validated; ms; **secondary**, see caveats)

| path | run 0 median / p95 | run 1 median / p95 | combined n | combined median / p95 |
|---|---:|---:|---:|---:|
| VisBuf | 0.619 / 1.304 | 0.890 / 6.696 | 16 | 0.669 / 6.035 |
| legacy | 65.402 / 123.301 | 61.903 / 122.321 | 16 | 61.903 / 122.321 |

Validation facts recorded in the receipt for all four runs: `status = measured`,
`samples_valid = 8/8`, `resolves_identical = true`, `invalid = []`, no zero/ordered/duration
failures, and no span exceeded the same sample's synchronized wall. **No invalid timestamp was
used.** Still: these are pass-boundary Metal timestamps from a host where the
`continuum-gpu-timing-v1` slice observed positive-but-stale/inverted values; double late resolve,
ordering and span≤sync-wall checks cannot prove the absence of positive staleness. Each span
includes two no-op marker dispatches and any queue gap between the three submissions of a
sample (`begin marker submit`, frame submit inside the public API, `end marker submit`). Treat
the GPU table as a plausible cross-check; the CPU/wall table is the primary measurement.

### 3.3 Correctness parity (post-timing, readback, excluded from all timings)

| quantity | value |
|---|---:|
| visbuf covered px / legacy covered px | 399,234 / 399,228 |
| interior holes (visbuf / legacy) | **0 / 0** |
| both covered / mask IoU | 399,227 / **0.999980** |
| work items / indices / triangles | 7,923 / 3,019,680 / 1,006,560 |
| raster dispatch | `[7923, 1, 1]` |
| compressed geometry | 16,143,232 B (3.0927× vs 49,926,864 B) |
| adapter max work items | 33,554,432 |

These match G3i §2.3–2.5 exactly, i.e. the timed visbuf frame is the same full-LOD0 cut and the
control covers the same silhouette as the earlier proof.

### 3.4 Build costs at this run (not a performance claim; shows host contention)

DAG build **24,958 ms** (G3i: 6,457 ms), bridge 1,027 ms, visbuf renderer build 943 ms, legacy
input 140 ms; whole benchmark wall **42,509 ms**. The 3.9× slower builder is direct evidence of
concurrent host load (see §4).

## 4. Caveats and limits (read before quoting numbers)

* **Host was heavily loaded.** `/usr/bin/uptime` load average was 100.59 → 122.23 around the
  run (receipt `host.loadavg_at_start/end`); concurrent agents/builds shared this machine. This
  is the cause of the large p95 tails (e.g. visbuf CPU submit median 0.688 ms but p95 21.7 ms)
  and of per-round pipelined spread. Medians are more stable but not clean; no significance
  claim. Re-run on an idle host for quotable tails.
* **Legacy submit cost includes a per-frame CPU mesh repack + GPU write.** `UnifiedSceneRenderer`
  packs the 505,421 vertices / 1,006,560 indices into its scratch buffers and `queue.write_slice`s
  the full mesh on every `render_frame_zero_copy`, because that is what its public API does with
  this input. VisBuf geometry is encoded and uploaded **once** in the renderer build (not in the
  per-frame number). The 73.7× CPU ratio reflects this submit-path difference as well as the
  pipeline difference; it is not an apples-to-apples "GPU shader is X× faster" claim.
* **Legacy is the reduced G3i control**, not a production-quality frame: one directional light,
  no cast shadows, GI minimal ambient + box-room PMREM, SSGI/SSR/SSS/volumetric fog/decals/TAA
  disabled, clear black, albedo [0.52, 0.46, 0.36, 1.0], roughness 0.82, metallic 0.0. Both paths
  render at 1024×576 with the same camera.
* **VisBuf path is the all-LOD0 leaf cut only** — no frustum/backface/LOD selection, no GPU
  hierarchical traversal, no streaming/skinning/material binding. Legacy draws the same
  1,006,560 triangles through its standard unified pipeline.
* **No app-frame, presentation, zero-copy-bridge or editor-view timing** was done in this slice
  (the board's optional "and editor view" measurement is left for a follow-up); no second
  backend; no repetition across a different day/host.
* **GPU timestamps:** see §3.2. They passed this probe's validation gate but the Metal
  pass-boundary timestamp limitation from `continuum-gpu-timing-v1` (stale/inverted samples on
  macOS 27 / Apple M5; wgpu 30.0.2 has no MTL4CounterHeap path) remains. No claim is made if a
  re-run reports `not_measured` — the example never turns an invalid pair into a number.
* **Worktree at run time:** HEAD `20e80e2d` plus `tessera-hwqueue`'s **final**
  `nanite_compressed_visbuf.rs` edits (file unchanged since 00:45, before the 00:52 build; hwqueue
  later confirmed final ABI/WGSL stable and its 6 unit tests pass; earlier `active`/`inverse` WGSL
  breaks were fixed before the run). The measured cut is the same 7,923 work items /
  `[7923,1,1]` dispatch / 16,143,232 B / 399,234 covered px / 0 holes as G3i. The benchmark file itself is the only file
  written by this slice; `unified_pipeline.rs` timing code was untouched.
* Single benchmark run; `percentile` is nearest-rank, p95 of 40 CPU samples is the 37th sorted
  value; p95 of 5 pipelined rounds is the last value. No confidence intervals.

## 5. Commands

```sh
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
export CARGO_TARGET_DIR=/tmp/foreplay-tessera-perf-target

cargo check --release -p foreplay-render --example tessera_perf_comparison
cargo build --release -p foreplay-render --example tessera_perf_comparison

# the checked-in receipt (all defaults: 1024×576, warmup 4, 5 rounds × 8 frames,
# pipelined 8 frames/round, 2 × 8 GPU timestamp samples per path)
target/release/examples/tessera_perf_comparison --out docs/design/tessera-perf-comparison-v1
```

(The example binary written by the isolated target dir was invoked directly as
`/tmp/foreplay-tessera-perf-target/release/examples/tessera_perf_comparison --out docs/design/tessera-perf-comparison-v1`.)

Flags: `--out <dir> --width --height --warmup-frames --rounds --frames-per-round
--pipelined-frames --gpu-samples --gpu-runs --no-gpu-timestamps --skip-parity`.
`--no-gpu-timestamps` records a `not_measured` timestamp section; `--skip-parity` skips the
post-timing readback. Re-run on an idle host before quoting p95s.

## 6. Gate status

**G3m closure condition** ("reproducible timing table; no claim if unreliable") is met at the
**benchmark level**: reproducible command + example, warm-up, 5 alternating rounds, CPU
encode/submit wall, sync wall, pipelined throughput, validated GPU timestamp section with explicit
method/limits, readback excluded, coverage parity re-confirmed, all raw samples in the receipt.
The timestamps passed validation in this run but remain subject to the documented Metal caveat;
the high host load makes the p95 values unreliable for external quoting and is called out in the
receipt. No core timing code or visbuf core was modified by this slice.

## 7. Files

| File | Change |
|---|---|
| `crates/foreplay-render/examples/tessera_perf_comparison.rs` | **new** G3m benchmark: G3i scene → visbuf 7,923 items vs legacy full-LOD0 control; warmup, 5 rounds CPU submit/sync/pipelined, validated timestamp probe, receipt |
| `docs/design/tessera-perf-comparison-v1/README.md` | this document |
| `docs/design/tessera-perf-comparison-v1/receipt.json` | measured receipt (all raw samples, stats, timestamp validation, caveats) |
| `docs/design/tessera-perf-comparison-v1/receipt.sha256` | SHA-256 of receipt.json + run.log |
| `docs/design/tessera-perf-comparison-v1/run.log` | raw console output of the run |
