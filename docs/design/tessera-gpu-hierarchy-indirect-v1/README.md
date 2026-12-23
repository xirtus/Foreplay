# Tessera G3r — GPU frontier-driven indirect dispatch for the hierarchy culler (v1)

**Date:** 2026-12-22
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave J **G3r** `Hierarchy indirect dispatch + Hi-Z`
**Status:** **Indirect per-level dispatch delivered, 50/50 view set equality preserved.** Four
`dispatch_workgroups_indirect` cull passes per cull now take their grid from the GPU-written
`frontier_len`; workgroups per cull fall from the static 329 to 68–242 (mean 102.36). Hi-Z was
**not** added.

Authoritative numbers are in [`receipt.json`](receipt.json). Source: `nanite_cluster_gpu.rs`,
new example `tessera_gpu_hierarchy_indirect.rs`; docs + receipt are new. The G3l
[`tessera-gpu-hierarchy-v1`](../tessera-gpu-hierarchy-v1/README.md) remains the historical
static-grid receipt.

## 1. What landed

### 1.1 Per-level indirect args written from the GPU frontier

* `HierarchyIndirectDispatchArgs` (12 B): `x, y, z`.
* `NANITE_HIERARCHY_DISPATCH_ARGS_WGSL` / `cs_hierarchy_prepare_dispatch`: a one-invocation
  (1×1×1) compute pass bound to one target level's pass uniform. It does
  `frontier_len = atomicLoad(state_counters[2 + level])` and writes
  `dispatch_args[level] = [max(ceil(frontier_len / 64), 1), 1, 1]` (clamped to
  `ceil(frontier_capacity / 64)`). The 1-workgroup floor keeps empty-frontier levels a
  well-formed dispatch; the cull kernel immediately early-outs on them.
* `NaniteClusterHierarchyCullerGpu::encode_cull` now encodes, for each LOD level top-down:
  1. a compute pass that issues `dispatch_workgroups_indirect(&dispatch_args_buffer, lod * 12)`
     for `cs_hierarchy_cull_clusters`;
  2. after every non-bottom level, one prepare pass that converts that level's final GPU
     frontier length into the next level's args.
* The top-level args are seeded on the host from the root count only (static topology);
  every lower level's count is produced on the GPU. No CPU selection readback feeds the grid.
* The cull kernel / predicates are **unchanged** (`cs_hierarchy_cull_clusters` is untouched),
  so the selected set is the same by construction and is measured 50/50 against both oracles.

### 1.2 Dispatch-count accounting

| per cull | before (G3l) | after (G3r) |
|---|---:|---:|
| cull compute dispatches | 4 (static grid, early-out) | 4 (**indirect**) |
| prepare dispatches | 0 | 3 (1 workgroup each) |
| total compute dispatches | 4 | **7** |
| workgroups (1M DAG, view-dependent) | 329 every view | **68–242** |
| grid on L0 view 18 | 124 | 88 |

So the cull-dispatch count is unchanged at 4 and every one of them is now indirect; total
compute dispatch call count regresses 4 → 7 because of the three 1-workgroup prepare passes.
Workgroup count is the metric that drops (see §2).

### 1.3 Readback and reporting API

* `GpuHierarchyCullReadback::dispatched_workgroups: Vec<u32>` — x actually dispatched per
  LOD level (read from the GPU-written args buffer), plus
  `total_dispatched_workgroups()`.
* `NaniteClusterHierarchyCullerGpu::dispatch_args_buffer()`.
* `prepare_dispatch_count()` and `total_compute_dispatches_per_cull()`.
* `hierarchy_indirect_workgroups(frontier_len, frontier_capacity)` — the pure expected-count
  helper (mirrors the prepare shader), used by the tests and the proof.
* `HierarchyCullBufferUsage::dispatch_args_bytes` (+48 B for the 4-level DAG).
* `dispatch_schedule()`, `dispatch_count()`, `total_workgroups_per_cull()` remain as the
  **static ceiling** reporting (the old fixed grid), now documented as such.

`GpuHierarchyCullReadback::dispatched_workgroups` is the actual per-view grid. The proof
asserts it equals `ceil(frontier_len / 64)` (floor 1) for every level of every view and never
exceeds the static ceiling.

### 1.4 Buffers

14 resident buffers / **3,003,860 B** (G3l: 13 / 3,003,812 B): one extra
`nanite_hierarchy_dispatch_args` buffer of 4 × 12 = 48 B (STORAGE | COPY_DST | COPY_SRC |
INDIRECT). Everything else (clusters, instances, DAG nodes, child indices, frontier, visible,
indirect draws, state, uniforms) is byte-identical to G3l.

## 2. Measured receipt

Run (release, M5 / Metal / IntegratedGpu):

```sh
CARGO_TARGET_DIR=/tmp/foreplay-tessera-hierarchy-indirect-target \
  cargo run --release -p foreplay-render --example tessera_gpu_hierarchy_indirect -- \
  --out docs/design/tessera-gpu-hierarchy-indirect-v1
```

Mesh/DAG are identical to G3l: 1,006,560 tris / 505,421 verts, 20,971 clusters,
LOD clusters `[7923, 4647, 4276, 4125]`, `validate_cluster_dag()` Ok, 4,125 seeded roots.

### 2.1 50-view sweep — selected set equality (unchanged)

| check | result |
|---|---:|
| GPU indirect selection == CPU `hierarchical_cull_clusters_top_down` | **50 / 50** |
| GPU indirect selection == flat GPU cull | **50 / 50** |
| selected draw records match CPU oracle | **50 / 50** |
| draw args match | **50 / 50** |
| per-level stats match | **50 / 50** |
| deterministic repeat (selection hash and dispatch counts) | **50 / 50** |
| zero ancestor-overlap violations | **50 / 50** |
| sweep selection hash (FNV-1a-64 over 50 per-view hashes, run 1 / run 2) | `0x0d3d3ad661c1ec44` / `0x0d3d3ad661c1ec44` |

The sweep hash is **byte-identical to G3l's** `0x0d3d3ad661c1ec44`: the selected sets did not
change. `all_checks_pass: true` in the receipt, `all_views_indirect_counts_match_frontier: 50`.

### 2.2 Dispatch / workgroup reduction across the 50 views

| metric | value |
|---|---:|
| static workgroups per cull | 329 every view |
| actual indirect workgroups per cull | min **68**, max **242**, mean **102.36**, median **77** |
| views with fewer workgroups than static | **50 / 50** |
| static workgroups, 50 views × 1 run | 16,450 |
| indirect cull workgroups, 50 views × 1 run | **5,118** |
| reduction (one run) | **11,332 / 16,450 = 68.89 %** |
| indirect cull workgroups, 50 views × 2 runs | 10,236 |
| prepare workgroups, 50 views × 2 runs (1 each) | 300 |
| total workgroups dispatched (both runs incl. prepare) | 10,536 |

Per LOD level (index = LOD; static is identical for every view because it comes from fixed
capacity):

| LOD | static wg | mean indirect wg | sum over 50 views |
|---|---:|---:|---:|
| 0 | 124 | 17.56 | 878 |
| 1 | 73 | 10.22 | 511 |
| 2 | 67 | 9.58 | 479 |
| 3 | 65 | 65.00 | 3,250 |

LOD3 is always full (the 4,125 seeded roots, 65 workgroups) as expected. 11 views had at
least one empty frontier level and 27 of the 200 (view, level) slots had `frontier_len == 0`:
those still dispatch one early-out workgroup by design.

Views × 2 runs: cull dispatches 400 → 400 (indirect), prepare dispatches 0 → 300, total
compute dispatches 400 → **700**. `total_workgroups_dispatched` in the receipt is 10,536
(5,118 + 5,118 cull + 300 prepare), down from the G3l fixed-grid 32,900.

### 2.3 Primary views

View 18 (the G3l primary, dist 58.041 m, fov 15, err 1 px): unchanged **4,096 clusters /
519,658 tris**, visited 15,210; static `[124, 73, 67, 65]` → indirect
`[88, 45, 42, 65]` = **240** (27.05 % fewer); hash `0x1bb9ae0965cb3d0e` (same as G3l).

View 0 (the G3e primary, dist 11.608 m, fov 40, err 1 px): unchanged **1,460 clusters /
186,706 tris**, visited 12,983; static `[124, 73, 67, 65]` → indirect
`[71, 36, 33, 65]` = **205** (37.69 % fewer); hash `0xbfa7672fd3a95290`.

### 2.4 Wall-clock (not GPU time)

CPU wall times are noisy and include queue submission, staging maps and validation; they are
**not** GPU frame time. Against the G3l run (different day/load): sweep wall 686.284 ms vs
464.015 ms; per-view encode+submit+readback sum 122.769 ms vs 129.430 ms; CPU oracle sum
73.856 ms vs 47.682 ms. No GPU timing claim is made either way; the 3 extra prepare dispatch
calls are a CPU encode/submit cost and a GPU scheduling cost that was not isolated.

## 3. Tests run

All in an isolated target dir (`/tmp/foreplay-tessera-hierarchy-indirect-target`), debug test
profile, 2026-12-22:

```sh
cargo test -p foreplay-render --lib nanite_cluster_gpu::tests::hierarchy_gpu_ -- --test-threads=1
# 3 passed: topology; 20-view CPU/flat sweep; 3-instance/flags/Hi-Z-rejection test.
cargo test -p foreplay-render --lib nanite_cluster_gpu::tests::hierarchical_top_down_cut_matches_flat_gpu_cull
# 1 passed
cargo test -p foreplay-render --lib tessera::tests
# 10 passed
```

The existing `hierarchy_gpu_` tests were extended (not renamed) to assert per level:
`dispatched_workgroups[level] == hierarchy_indirect_workgroups(frontier_len[level], capacity)`,
`<= ceil(capacity/64)`, that some sweep views dispatch fewer workgroups than static, and that
the multi-instance sweep also follows the frontier counts.

### Build-isolation note

During this wave other agents were editing the out-of-scope
`nanite_compressed_visbuf.rs` / `nanite_cluster_pages.rs` in the shared checkout (transiently
non-compiling). Verification was therefore done in a detached git worktree at
`1aedb582` with only those two files restored to the Wave I baseline `4f881f9a`; the
`nanite_cluster_gpu.rs` code and the new example are identical to what is delivered here.
Re-run the commands in the shared checkout once other agents' files compile.

## 4. Hi-Z / occlusion — not done

No conservative Hi-Z rejection was added. `CULL_FLAG_HIZ_OCCLUSION` is still rejected by the
hierarchy `encode_cull` (existing test). The standalone hierarchy culler has no depth-pyramid
resource/view input (the flat culler's `NaniteHiZPyramid` path is separate), and introducing
a conservative screen-space occlusion predicate would change the selected set and require a
new Hi-Z CPU/flat oracle. That plumbing + oracle was not taken on in this iteration; no Hi-Z
gain/regression is claimed. The G3l limit stands: the flat `cs_cull_clusters` Hi-Z path is
unchanged.

## 5. Limits / regressions (explicit)

1. **Total compute dispatch calls regress 4 → 7 per cull** (4 indirect cull passes + 3
   one-workgroup prepare passes). Only the grid/workgroup count drops (68.89 % over the
   sweep). This is the cost of publishing each next grid without a host sync.
2. **One extra 48 B buffer** and a 48 B extra staging copy per readback (dispatch args).
3. **1-workgroup floor**: empty frontiers dispatch one workgroup that early-outs (27 of 200
   slots in this sweep); counts are `max(1, ceil(frontier_len/64))` clamped to static.
4. **No GPU timing**, no zero-readback steady-state loop, no main-view / visbuf integration
   (unchanged standalone proof-gated culler).
5. **No Hi-Z** (see §4).
6. Single mesh per culler; one hardware adapter (M5/Metal); procedural sphere mesh.
7. The G3l example/receipt keeps its historical static-grid numbers; rerunning it is no
   longer meaningful for dispatch totals (the culler now dispatches indirect). Use this
   proof for dispatch accounting.

## 6. Files

| File | Change |
|---|---|
| `crates/foreplay-render/src/nanite_cluster_gpu.rs` | `HierarchyIndirectDispatchArgs`, `NANITE_HIERARCHY_DISPATCH_ARGS_WGSL` / `cs_hierarchy_prepare_dispatch`, indirect `encode_cull` (4 indirect culls + 3 prepare passes), dispatch-args buffer, readback `dispatched_workgroups`, reporting helpers, tests extended |
| `crates/foreplay-render/examples/tessera_gpu_hierarchy_indirect.rs` | **new** 1M DAG, 50 cameras, CPU/flat oracle equality, before/after per-level workgroup comparison |
| `docs/design/tessera-gpu-hierarchy-indirect-v1/README.md` | this document |
| `docs/design/tessera-gpu-hierarchy-indirect-v1/receipt.json` | measured receipt (`all_checks_pass: true`) |

Not touched: `nanite_compressed_visbuf.rs`, `nanite_cluster_pages.rs`, editor, Continuum.
