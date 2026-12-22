# Continuum C-02 closure dossier v2 — Wave P G4t

**Date:** 2026-12-22 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave P **G4t**
(C-02 closure dossier v2: re-issue the seven-gate verdict against the Wave L–O evidence —
exact-production timing, simulation optimization, readback-free path, zero-copy parity,
scene node, release 60 Hz and pipelined throughput)

## Verdict

**C-02 is NOT CLOSED.** Seven-gate tally: **5 PASS, 1 PARTIAL, 1 FAIL, 0 NOT_MEASURED**.

| # | C-02 gate | Verdict | Bottom line |
|---|---|---|---|
| G1 | production scene path | **PARTIAL** | Persistent `ContinuumEffect3D` scene node delivered (851 B `.fscn`, 11/11 checks, 100,000 → 47,420 alive, 19,847 / 36,864 px changed) and used by the release path. Still **192×192 offscreen only**: no windowed / swapchain / present or editor-viewport capture at 100k, no dedicated inspector/cook envelope. |
| G2 | 100k particles 60 Hz | **FAIL** | Release wait-inclusive frame wall **p95 67.296791 ms** (p50 10.173916) vs the 16.666668 ms budget; steady p95 30.357416. CPU encode p95 11.807542 and GPU busy union p95 8.353666 are inside budget; the wait/idle tail is not. Depth-2 pipelined: **1 of 4 release repeats passes** G2-P (repeat A), 3 fail. Serial 24-step p95 31.282208 / 31.712334 / 23.064625 / 45.185417 ms — all fail. |
| G3 | p95 GPU sim < 2 ms | **PASS** | G4o exact-production `particle_step` stage bundle **p95 1.596292 ms** (p50 1.406710, 72 frames, 20/20) after optimization; was 3.591958. Same recipe, alive 100,000 → 47,420, final HDR hash identical to G4m. Alternate "sim + draw" reading (8.995916 ms) fails and is not the gate metric. |
| G4 | zero map/readback per frame | **PASS** (scoped) | Zero-copy **shared-content** path: 29 timed frames, **0 blocking map batches / 0 mapped buffers**; 6 verification map batches after the timed window; 23 post-seed frames 0 allocations; parity 17/17 — shared zero-copy vs shared BlockingCapture **0 changed pixels, HDR16 identical on all 29 frames**. Scope: `apply_zero_copy_shared_content_policy()` is opt-in; default-vs-default gap 9,275 / 36,864 px (25.16%, blocking-only SSGI/SSR) is not implemented in zero-copy. No window/present. |
| G5 | zero per-frame pipeline/buffer creation | **PASS** | 23 post-seed frames: 0 buffers / textures / bind groups / bytes created; pipeline counts constant 6 render / 7 compute / 12 shader. Readback-free path seed allocates once (16 buffers / 197,613,200 B / 4 bind groups); release and pipelined steady state 0 new allocations. |
| G6 | visible pixels | **PASS** | 19,842 / 36,864 px (53.82%) v1 attach path; 19,612 / 36,864 (53.20%) readback-free zero-copy path; 19,847 / 36,864 (53.84%) scene-node path — all against aligned same-tick off controls, deterministic replay. 192×192 offscreen, additively saturated. |
| G7 | no fallback counted as pass | **PASS** | Apple M5 / Metal / IntegratedGpu, `hardware_accelerated = true` in every new receipt; all 24 on frames `particles_output_present = true`, draw calls 4 (2 scene + 2 GPU-indirect particle draws); software fallback would return `particles_output = None`. Single host/backend only. |

No closure claim is made. Do not change the scorecard row `continuum.c02_closure` or the
closure board from this dossier alone.

## Superseded-v1 note

The Wave K **G4k** dossier ([v1 gate table](../continuum-c02-closure-v1/gates.json),
[v1 README](../continuum-c02-closure-v1/README.md)) was a snapshot with
**3 PASS / 4 PARTIAL** (G1–G4 PARTIAL). It is **superseded by this v2 table** after the
Wave L–O evidence. Do not quote v1's G2/G3/G4 `PARTIAL` verdicts as current.

| gate | v1 (G4k) | v2 (G4t) | why it moved |
|---|---|---|---|
| G1 | PARTIAL | **PARTIAL** | Scene-defined node delivered (G4p), but windowed/editor/presented capture still absent. |
| G2 | PARTIAL | **FAIL** | Now measured: release sync wall p95 67.296791 ms; pipelined 1/4 repeats pass. |
| G3 | PARTIAL | **PASS** | G4o exact-production `particle_step` p95 1.596292 ms < 2 ms, 20/20. |
| G4 | PARTIAL | **PASS** (scoped) | Readback-free zero-copy shared-content path 0 maps; parity 17/17 at that scope. |
| G5 | PASS | **PASS** | unchanged; new readback-free/release evidence agrees. |
| G6 | PASS | **PASS** | unchanged; new zero-copy and scene-node pixel deltas agree. |
| G7 | PASS | **PASS** | unchanged; all new receipts hardware-accelerated. |

The v1 files were **not mutated** (no pointer edit, so the v1 manifest stays valid). This
dossier records the supersession instead. The v1 gate table is still present and
[the verifier](../../../scripts/verify_continuum_c02_closure_v2.py) re-reads its frozen
counts and verdicts to check the transition.

## Gate text under evaluation

From [the completion report](../continuum-tessera-rea-completion-report.md) row **C-02 P0** (line
111), verbatim:

> One production scene path; 100k particles 60 Hz; p95 GPU sim cost < 2 ms; zero map/readback
> per frame; zero per-frame pipeline/buffer creation; visible pixels; no fallback counted as pass

The companion brief ([next-wave brief §2](../continuum-tessera-next-wave-brief.md)) adds "correct
alive compaction + indirect draw" and "one game event or WorldField input visibly changes the
result". Alive compaction + indirect draw is present in all paths (GPU-written indirect args,
0 CPU arg uploads). The WorldField/game-event criterion is **not exercised** by these receipts
and is recorded under cross-cutting findings; it is not one of the seven gates in the tally.

## Method

This is a **read-only re-evaluation of recorded evidence**, not a new GPU run. No feature
code, receipt, scorecard or closure board was changed by this dossier.

Primary inputs (all hashes in [gates.json](gates.json) / [manifest.json](manifest.json)):

* [G4p scene node](../continuum-scene-node-v1/receipt.json) — persistent `ContinuumEffect3D`
  node, 11/11 checks.
* [G4m exact-production timing](../continuum-c02-exact-timing-v1/receipt.json) — 20/20,
  before optimization.
* [G4o sim optimization](../continuum-c02-sim-optimization-v1/receipt.json) — 20/20, G3 PASS.
* [G4n readback-free path](../continuum-c02-readback-free-v1/receipt.json) — 20/20.
* [G4q zero-copy parity](../continuum-c02-zero-copy-parity-v1/receipt.json) — 17/17.
* [G4r release 60 Hz](../continuum-c02-release-60hz-v1/receipt.json) — 22/22.
* [G4s pipelined throughput](../continuum-c02-pipelined-throughput-v1/receipt.json) plus
  the three repeat receipts and four series files — 24/24 each.
* v1 [100k runtime](../continuum-100k-runtime-v1/receipt.json) and
  [native timing](../continuum-gpu-timing-native-v1/receipt.json) for G5/G6/G7 context.

[scripts/verify_continuum_c02_closure_v2.py](../../../scripts/verify_continuum_c02_closure_v2.py)
checks mechanically:

* the 7 gates and the overall verdict are internally consistent and match the recorded
  snapshot (G1 PARTIAL / G2 FAIL / G3–G7 PASS; closed only if all 7 PASS);
* all **41 evidence files** cited in the table still match their recorded SHA-256 and byte
  size, and the manifest hashes of README/gates/scripts are current;
* numbers recompute from the receipts: G3 p95 1.596292, G2 release p95 67.296791, repeat
  p95s, serial 24-step p95s (all > 16.666668), 4× G2-P flags = 1 PASS / 3 FAIL, G4 maps 0
  and parity 0 px / default gap 9,275 px, G5 zero-creation sums, G6 pixel deltas, G7 adapters;
* repeat A's earlier-revision synchronous gate field is the stale 120-step window
  (11.677333 ms), while the G4r-comparable 24-step serial control is 31.282208 ms;
* source anchors (`ContinuumEffect3D`, `render_offscreen_unified_zero_copy`,
  `apply_zero_copy_shared_content_policy`, the producer hook) are still present.

## Gate detail

### G1 — production scene path — PARTIAL

The G4p proof authors an `IrScene`, writes it to
[continuum.ember_shell.scene_100k.fscn](../continuum-scene-node-v1/continuum.ember_shell.scene_100k.fscn)
(851 B, sha `f629d2ae…368a2`), reloads it and constructs `PlayerRuntime::new`: the persisted
`ContinuumEffect3D` node (`continuum_recipe = ResourcePath(res://…runtime_100k.v1.json)`,
`continuum_enabled = true`, `continuum_render_radius_scale = 0.16`) is resolved in scene sync
**without any `attach_continuum_particle_effect` call**. 11/11 checks:

* alive step 1 **100,000** → step 24 **47,420**, draw calls 4;
* aligned step-24 scene-enabled vs scene-disabled: **19,847 / 36,864** px changed (53.84%),
  mean |Δ| 0.869887, max 13.32875, on peak 13.34375 vs off 1.0;
* all 24 HDR hashes equal the earlier attach-API 100k receipt and the explicit-attach twin;
  deterministic replay passes.

The release G4r path also uses the persistent `ContinuumEffect3D` node (not the attach API).

**Why still PARTIAL.** Every capture is 192×192 **offscreen** — there is no window, swapchain
or present command buffer (G4r/G4s limits), and G4p's `not_claimed` still lists "windowed or
editor-viewport capture". There is no dedicated editor inspector/preset (the editor helper
inserts via an undoable `EditorCommand`, and the node is edited through normal
`SetProperty`/`.fscn`); `res://` resolves against the asset root (process cwd at
`PlayerRuntime::new`); no cooked-artifact envelope is decoded by the player. G1 stays
**PARTIAL** conservatively: the scene-defined node gap is closed, the presented/editor
capture gap is not.

**What remains.** A 100k windowed/presented or editor-viewport capture through the same
scene-defined producer (pixels + frame counters), or an explicit scope waiver for the
offscreen `PlayerRuntime` entrypoint.

### G2 — 100k particles 60 Hz — FAIL

The exact validated recipe remains `particle_count = 100000`, `trail_capacity = 8`,
`ribbon_sections = 6`, seed 1337, `dt = 1/60 s`, `render_radius_scale = 0.16`
(sha256 `8e8b1c6e…696e`). G4r measured it on a **release** build through the persistent
scene node, zero-copy shared-content policy, 192×192, 3 rounds × 24 steps = **72** frames,
22/22 measurement-trust checks:

| G2 measure (release, n=72 unless noted) | ms | vs 16.666668 budget |
|---|---:|---|
| **frame wall p50** (step + input + encode + GPU wait) | **10.173916** | inside |
| **frame wall p95** | **67.296791** | **FAIL** |
| steady frame wall p95 (steps 2..24, n=69) | 30.357416 | FAIL |
| per-round frame-wall p95 | 18.743542 / 67.296791 / 19.454125 | FAIL |
| encode wall p95 (no GPU wait) | 11.807542 | inside |
| steady encode wall p95 | 7.700959 | inside |
| GPU busy union p95 | 8.353666 | inside |
| steady GPU busy union p95 | 8.173083 | inside |
| G3 `particle_step` p95 (release run) | 1.782999 | PASS |

The excess is the GPU completion-wait / idle tail, not CPU submit: steady `gpu_wait_ms` p95
28.639333, `gpu_idle_in_envelope_ms` p95 10.906666 (one frame 59.93 ms), host load average
31–36 during the run (other agents' builds). 16 of 72 frames were over 16.67 ms. A quiet-host
rerun is needed to separate scheduling noise from GPU-idle cost.

**Pipelined attempt (G4s).** Four release repeats, 3 rounds × 120 frames, depth 2, same
recipe/path, 24/24 checks each. The schedule is genuinely async (`in_flight {1:1, 2:119}`,
up to 98 incomplete CBs after submit, 0 map probes, 0 post-seed uploads/allocs, checkpoint
hashes/alive match). The defined G2-P steady-throughput measure (after the one-time seed
frame and the 2-frame fill) gives **1 PASS / 3 FAIL**:

| repeat | G2-P | post-seed inter-submit p95 (3–120) | 100k-heavy steps 4–24 p95 | min steady fps | encode p95 | GPU busy union p95 | serial 24-step frame-wall p95 | serial G3 p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** | **PASS** | **11.848** | **12.304916** | 143.29 | 9.048333 | 6.395622 | 31.282208 | 1.455584 |
| B | FAIL | 59.819542 | 41.228500 | 56.84 | 54.866916 | 7.565540 | 31.712334 | 1.388166 |
| C | FAIL | 38.910750 | 17.636917 | 78.40 | 35.556125 | 7.388540 | 23.064625 | 1.519875 |
| D (final) | FAIL | 16.860875 | 43.887333 | 100.82 | 11.549667 | 5.262791 | 45.185417 | 1.457791 |

* **Do not cherry-pick repeat A.** Three of four repeats fail; the G4r-comparable
  **synchronous 24-step** serial-control frame-wall p95 fails in **all four**
  (31.282208 / 31.712334 / 23.064625 / 45.185417 ms).
* G2-P is a narrower measure: it excludes the seed and 2-frame fill. The disclosed
  seed+fill window (steps 1..24) inter-submission p95 is 50.936 / 81.445 / 59.102 / 140.008 ms,
  and the 100k-heavy steps 4–24 window fails for B/C/D.
* The 360-frame / 120-frame p95 is diluted by finite-lifetime decay (alive 0 from ~step 40)
  and is not the gate window.
* **Repeat A caveat:** its earlier-revision receipt has
  `G2_synchronous_per_frame_wait_definition.pass = true` with
  `serial_control_frame_wall_p95_ms = 11.677333` over `n = 120` frames. That is the diluted
  120-step window; the 24-step serial control recomputed from
  [series-repeat-a.json](../continuum-c02-pipelined-throughput-v1/series-repeat-a.json) is
  31.282208 ms. The synchronous gate still fails. B/C/D receipts fixed this to the 24-step
  comparison and fail.
* Pipelined per-frame `particle_step` windows are not an equivalent G3 measurement
  (adjacent in-flight frames overlap/contend): 2.53 / 1.40 / 1.63 / 1.86 ms over 120 frames and
  3.13 / 1.62 / 2.14 / 2.62 ms over the 100k-heavy steps 4–24. Cite only the serial controls
  (which pass at 1.455584 / 1.388166 / 1.519875 / 1.457791 ms) for G3.

**Why FAIL.** No reproducible 60 Hz p95: the synchronous wait-inclusive gate fails, and the
defined pipelined measure passes only 1 of 4 repeats. No windowed/swapchain/present frame was
measured anywhere.

### G3 — p95 GPU sim < 2 ms — PASS

The gate metric is the **`particle_step` stage bundle** — the union of the
`MTLCommandBuffer.GPUStartTime..GPUEndTime` windows of its submit
(`cs_particles_step`, sub-emitter consume, compaction block-counts/scan/scatter, trail
geometry, counter reset, plus wgpu bookkeeping). Windows overlap and are a **union, not a
sum**.

[G4o](../continuum-c02-sim-optimization-v1/receipt.json) (20/20 checks, 3 rounds × 24 steps =
**72** measured enabled frames, Apple M5 Metal) on the exact production recipe:

| measure (ms) | p50 | p95 |
|---|---:|---:|
| **particle_step stage bundle** (n=72) | **1.406710** | **1.596292** (max 4.844416) |
| particle_step steady (steps 2..24, n=69) | 1.406125 | 1.485874 |
| surface_overlay | 6.473918 | 7.503749 |
| particle_step + surface_overlay (alt reading) | 7.905832 | **8.995916** |
| total GPU busy union | 9.184579 | 10.199417 |

* Before G4o the exact recipe's `particle_step` p95 was **3.591958 ms** (G4m, 20/20, 72
  frames); after is **1.596292** — 2.25× faster. The change is in
  `gpu_particles_advanced.rs` + the draw-only ribbon payload shader in
  `unified_pipeline.rs` (section-major coalesced trail geometry; 16 B/vertex draw payload).
* Outputs preserved: alive 100000 → 47420 on all 72 frames, final HDR hash
  `15359df1…d5e174` identical to G4m, 0 steady-state allocations/uploads.
* Release G4r re-measures 1.782999 ms; pipelined serial controls 1.455584 / 1.388166 /
  1.519875 / 1.457791 ms.

**Caveats.** The alternate reading ("GPU sim includes the particle draw") is **8.995916 ms**
→ fails, and total GPU busy union is 10.199417 ms; those are not the gate metric (same
definition used by G4m and v1). Pipelined per-frame windows are not preserved for G3 — use
the serial awaited control only. Single host/backend (Apple M5 / Metal), single 192×192
recipe, finite-lifetime 24-step window.

### G4 — zero map/readback per frame — PASS (scoped: zero-copy shared-content)

[G4n](../continuum-c02-readback-free-v1/receipt.json) (`PlayerRuntime::render_offscreen_unified_zero_copy`):
29 timed zero-copy frames (3 off warm-up + 24 enabled + 2 off-again) at 100k, 192×192,
shared-content policy, 20/20 checks:

* **0 blocking map batches / 0 mapped buffers** on every timed frame (process-wide
  `map_and_wait_read_buffers` probe); `rgba8` / `hdr_rgba32f` / `depth_ndc` vectors empty on
  all enabled frames;
* **6 verification map batches** total (4 bridge `readback_rgba8` + 2 compaction readbacks,
  12 mapped buffers) — all **after** the timed window; per-step compaction counters 0
  readbacks / 0 CPU arg uploads; alive 100000 → 47420; draw calls off 2 → on 4; 23 post-seed
  frames 0 allocations;
* deterministic verified hashes: off `6d586e61…`, step 1 `9f26554f…`, step 24 `7f81dd83…`,
  off-again `6d586e61…`.

[G4q parity](../continuum-c02-zero-copy-parity-v1/receipt.json) (17/17): with
`apply_zero_copy_shared_content_policy()`, zero-copy shared vs BlockingCapture shared is
**bit-identical on all 29 frames** — RGBA8 and pre-tonemap `Rgba16Float` HDR, **0 changed
pixels**. Off→on is 19,612 / 36,864 px (53.20%). Release G4r (72 frames) and pipelined G4s
(360 frames) also record zero blocking maps in the timed frames.

**Scope/caveats (important).**

* The gate passes only at the **opt-in zero-copy shared-content** scope:
  `UnifiedPipelineConfig::default()` still enables blocking-only **SSGI/SSR**. Default
  zero-copy vs default BlockingCapture differ on **9,275 / 36,864 px (25.16 %)** at step 24
  (mean |Δ| 3.2613, max 57) and HDR16; that whole gap is the SSGI/SSR stack absent from
  zero-copy. SSGI/SSR parity is **not** implemented or claimed.
* Every capture is a 192×192 offscreen `ZeroCopyViewportBridge` texture — no window,
  swapchain or present command buffer. The shared-content policy is opt-in, not the
  production default.

### G5 — zero per-frame pipeline/buffer creation — PASS

* v1 100k runtime (24 steps): 23 post-seed steps sum **0** buffers_created, textures_created,
  bind_groups_created, buffer_bytes_allocated; pipeline counts constant **6 render / 7
  compute / 12 shader** for all 24 rows.
* G4n readback-free path: 23 post-seed frames sum 0 for the same fields; the seed allocates
  once (16 buffers / 197,613,200 B / 4 bind groups / 0 textures); pipeline counts 6/7/12.
* G4r release 22/22 records `steady_frames_zero_gpu_allocations` over 72 frames and 0
  post-seed state/trail uploads and counter resets; G4s pipelined 24/24 records 0 post-seed
  allocations.

**Limit.** 24-step soak evidence plus the 360-frame pipelined window only; no long soak.

### G6 — visible pixels — PASS

| path | changed pixels / total | notes |
|---|---:|---|
| v1 attach 100k, tick 27 | **19,842 / 36,864 (53.82%)** | aligned never-enabled twin; 24 distinct HDR hashes; 4 draw calls |
| G4n readback-free zero-copy, step 24 | **19,612 / 36,864 (53.20%)** | mean |Δ| 39.933865, max 147; deterministic replay |
| G4p scene-node, step 24 | **19,847 / 36,864 (53.84%)** | mean |Δ| 0.869887, max 13.32875; on peak 13.34375 vs off 1.0 |

Attribution is the aligned same-tick never-enabled / scene-disabled twin in every case; the
scene-node and readback-free paths replay their hashes. Captures are 192×192 offscreen and
the additive ember output is saturated (on peak 13.34375 vs off 1.0): this is an
existence/pixel-delta proof, not an art-directed look and not an on-screen presented frame.

### G7 — no fallback counted as pass — PASS

All new receipts report `hardware_accelerated = true` on **Apple M5 / Metal / IntegratedGpu**:
G4p scene node, G4m exact timing, G4o sim optimization, G4n readback-free, G4q parity, G4r
release, G4s pipelined. v1 100k runtime all 24 on frames have
`particles_output_present = true` and `draw_calls = 4` (2 scene + 2 GPU-indirect particle
draws), 1 resident seed and 24 resident steps; the software fallback would return
`particles_output = None` and fail the checks. Readback-free draw calls go off 2 → on 4.
The recipe's `cpu_reference` fallback is a declared capability, not the executed path.

**Limit.** Single host/backend (Apple M5 / Metal); no cross-backend validation.

## Cross-cutting findings

1. **G2 is the only FAIL and it is decisive.** G2's detail: release sync frame wall p95
   67.296791 ms; CPU encode p95 11.807542 and GPU busy p95 8.353666 are inside budget; the
   gap is the wait/idle tail on a loaded host (load 31–36). Pipelined is 1 PASS / 3 FAIL and
   its 24-step serial control fails in all repeats. No 60 Hz claim is reproducible.
2. **G1 remains PARTIAL despite the scene node.** The scene-defined `ContinuumEffect3D` node
   is delivered (G4p 11/11) and used by the release path, but no windowed / editor-viewport
   / presented capture exists, and there is no dedicated inspector/cook route.
3. **G3 depends on its fixed metric.** `particle_step` stage-bundle p95 1.596292 ms PASSES;
   the alternate "sim + draw" reading (8.995916 ms) fails. Pipelined per-frame windows are
   not a substitute for the serial control. Do not quote the pre-optimization 3.591958 or
   the old 90k 1.146875 as current.
4. **G4 is scoped to the opt-in shared-content zero-copy path.** 0 maps on 29 timed frames,
   verification-readback-free window, 0 changed pixels vs shared BlockingCapture across 29
   frames; but `UnifiedPipelineConfig::default()` still uses blocking-only SSGI/SSR and
   zero-copy has no SSGI/SSR parity (9,275 / 36,864 px default gap). It is not a default-content
   or windowed-present claim.
5. **Windowed/present is not measured anywhere.** Every capture in this dossier is 192×192
   offscreen (BlockingCapture or `ZeroCopyViewportBridge` texture); G4p/G4r/G4s limits state
   no window, no swapchain, no present command buffer.
6. **The brief's extra criterion is still NOT_MEASURED.** No game event or WorldField input
   visibly changes the result: the scene node binds an initial recipe, not an interactive
   event channel. This is not one of the seven gates in the tally.
7. **Source-manifest drift.** All evidence hashes verify, but some recorded source hashes no
   longer match HEAD (receipts are historical snapshots after concurrent Wave L–O edits):
   exact-timing 6/11, sim-optimization 3/4, readback-free 7/10, zero-copy-parity 1/4,
   scene-node 1/7, release-60hz 1/11, pipelined 0/11. The verifier reports current drift
   informationally and checks the evidence files, not source-hash equality. A fresh replay at
   the closing commit is still required for any future closure claim.

## What would close C-02

1. **G2**: reproduce 60 Hz at p95 — a quiet-host synchronous wait-inclusive frame wall
   ≤ 16.667 ms, or a fix of the GPU completion-wait/idle tail (and CPU preemption tail) so
   **all** release repeats pass the defined G2-P thresholds. Current: 1/4 pipelined, 0/4
   synchronous 24-step.
2. **G1**: a 100k windowed/presented or editor-viewport capture through the scene-defined
   producer (pixels + frame counters), or an explicit scope waiver for the offscreen
   `PlayerRuntime` entrypoint. Optional: dedicated editor picker/inspector and cooked route.
3. **Not required for the literal G4 gate at this scope, but if the gate means default
   content**: SSGI/SSR parity in zero-copy (currently 9,275 / 36,864 px default gap).
4. The companion brief's extra criterion (game event / WorldField input visibly changes the
   result) still needs its own proof.

## Commands and files

```bash
python3 scripts/verify_continuum_c02_closure_v2.py            # read-only gate-table verification
cd scripts && python3 -m unittest test_verify_continuum_c02_closure_v2 -v   # 5 tests
```

* [gates.json](gates.json) — machine-readable v2 gate table (7 gates, verdicts, numbers, gaps,
  cross-cutting findings, 41 evidence file hashes, source anchors).
* [manifest.json](manifest.json) — dossier README/gates/script hashes and the verification receipt.
* `scripts/verify_continuum_c02_closure_v2.py` — read-only verifier, exits 1 on drift.
* `scripts/test_verify_continuum_c02_closure_v2.py` — its unit tests.
* Superseded: [v1 gate table](../continuum-c02-closure-v1/gates.json) ·
  [v1 README](../continuum-c02-closure-v1/README.md) (left untouched).

No feature code, receipts, scorecard or closure board were modified by this dossier. No new
GPU run was performed.
