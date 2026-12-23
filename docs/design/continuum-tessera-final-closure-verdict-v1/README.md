# Continuum / Tessera — final closure verdict (v1)

**Date:** 2026-12-22 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave P **G3ab** + T-01 window addendum
**As-of:** HEAD `611076fa` (Round 83) with the unlocked eframe window evidence
(`docs/design/tessera-eframe-window-unlocked-v1/`, recorded 07:18–07:24 CST); the REA ledger
snapshot is pinned at `63705c68`. A read-only re-evaluation of the recorded Wave L–O receipts plus
the window receipts. **No GPU run was executed by this verdict and no feature code was changed.**

Authorities: [closure board](../continuum-tessera-closure-board.md) ·
[completion report](../continuum-tessera-rea-completion-report.md) ·
[T-01 gap fixes](../tessera-t01-gap-fixes-v1/README.md) ·
[window capture (unlocked retry)](../tessera-eframe-window-unlocked-v1/README.md) ·
[C-02 closure dossier v2](../continuum-c02-closure-v2/README.md) ·
[C-02 closure dossier v1 (superseded)](../continuum-c02-closure-v1/README.md) ·
[REA ledger](../../ports/convergence/rea/README.md) ·
[gates.json](gates.json)

## Verdict

**NOT CLOSED — the goal is not achieved.** No scorecard row is flipped.

| Track | Current state | Basis |
|---|---|---|
| **C-02 Continuum 100k** | **NOT CLOSED** — Wave P v2 gate table **5 PASS / 1 PARTIAL / 1 FAIL / 0 NOT_MEASURED** | **G2 (100k at 60 Hz) FAIL**, **G1 (production scene path) PARTIAL**: the scene node is delivered but every capture is 192×192 offscreen (no windowed/presented or editor-viewport capture at 100k) |
| **T-01 Tessera** | **NOT CLOSED** — **12 PASS / 0 PARTIAL / 0 FAIL / 1 NOT_MEASURED** | **T01-13** second backend has no qualifying measurement; **T01-12** is PASS via the unlocked eframe window (gate-sphere zero-copy present; GPU-driven 1M window screenshot via CPU copy) |
| **REA ledger** | **Validates; not closed** — **0 claims closed** | 121 claims, 34 verified (all proof-scoped), 16 unknowns (10 open / 3 blocked / 3 resolved), 69 gates (63 pass / 2 fail / 3 skipped-unavailable / 1 not-run); pin `63705c68` |
| **Original board G1–G8** | **Not all measured or explicitly blocked** | several rows are measured, but C-02 has a measured FAIL (G2) and PARTIAL (G1), one T-01 clause (second backend) is NOT_MEASURED, CI has never run, and the broad ledger is open |

The authoritative current gate table is the Wave P
[**C-02 closure dossier v2**](../continuum-c02-closure-v2/README.md):
**5 PASS / 1 PARTIAL / 1 FAIL / 0 NOT_MEASURED**. The earlier Wave K
[C-02 dossier v1](../continuum-c02-closure-v1/README.md) is a historical **3 PASS / 4 PARTIAL**
snapshot (G1–G4 PARTIAL) and is superseded; do not quote it as current.

## 1. What is actually closed

All of the following are measured, receipt-backed and **proof-scoped** (one host: Apple M5 /
Metal / macOS 27.0.1). "Closed" here means the named gate/clause, not the programme.

| Closed item | Measured evidence |
|---|---|
| **T-01 clauses 1–12** (12 of 13) | [gates.json](../tessera-t01-gap-fixes-v1/gates.json): 1M persistent `tessera_displaced_sphere` node through the real editor main view; GPU indirect cull→produce→VisBuf; **13** compute dispatches/frame (4 cull + 3 prepare + 6; corrected from the old 10); oracle mismatches 0/0/0; **31,027 px** covered, legacy IoU 0.999968; one 1,006,560-tri source (20,971-cluster DAG); same-view real-editor-UI before/after pair IoU **0.999967771**; steady HAL delta 0; wgpu validation clean; authored beech-2.glb (5,708 tris, 345 clusters, 87 selected, 9,035 px); release per-view presenting p95 **11.810 ms** vs legacy **92.757 ms** (host wall, no GPU timestamps); window addendum: unlocked real eframe window — gate-sphere same-device zero-copy `zero_copy_present_frames=3` + 2880×1732 screenshot, separate GPU-driven 1M window screenshot via CPU presentation copy (`zero_copy_present_frames=0`) |
| **C-02 gates G3, G4, G5, G6, G7** | G3: exact 100k recipe `particle_step` p95 **1.596 ms** (from 3.592; [optimization](../continuum-c02-sim-optimization-v1/README.md)), release repeat p95 1.783 / 1.458 / serial 1.4–1.5 ms. G4: zero-copy 29 timed frames with 0 map batches / 0 mapped-buffer deltas; 6 verification maps only after the timed window ([readback-free](../continuum-c02-readback-free-v1/README.md)). G5: 23 post-seed frames 0 buffer/texture/bind-group/byte creation. G6: off→on **19,842 / 36,864 px (53.82 %)**, deterministic 24 HDR hashes. G7: hardware adapter true on every on-frame, 4 draw calls, no fallback counted. (G1 is PARTIAL and G2 FAIL — see §2.1.) |
| **Zero-copy content parity (shared-content policy)** | blocking shared vs zero-copy shared: **0 changed pixels / HDR16 identical all 29 frames**; default blocking vs zero-copy gap is the SSGI/SSR stack only (9,275 / 36,864 px = 25.16 %), opt-in policy proof 17/17 ([zero-copy parity](../continuum-c02-zero-copy-parity-v1/README.md)) |
| **Continuum proof slices behind those gates** | 100k runtime 19/19 (100,000→47,420 alive, 23 post-seed frames zero uploads/allocs); GPU compaction + indirect args (72 dispatches, 0 CPU arg uploads); spawn/burst/sub-emitter/cascade; five canonical effects 70/70; native Metal timing succeeds (16/16, Apple M5) |
| **Tessera supporting slices** | 373 holes fixed by global grid snap (0 holes, IoU 0.999980); fixed 2,048-item cap removed; GPU hierarchy traversal/indirect dispatch (50/50 set equality); Hi-Z opt-in in view (−54.47 % selected, 0 false culls); RenderPass opt-in (IoU 1.0 vs compute fallback); GPU-originated page-fault loop; streaming slice; hero GLB path |
| **REA ledger validation** | `python3 scripts/verify_rea_evidence_ledger.py` exits 0: 121 claims, 353 sources, 16 unknowns, 6 owners, 69 gates, verified=34, open unknowns=13 (open+blocked), skipped gates=3, pin 63705c6. `test_ledger_validator.py`: **16 tests OK**. `verify_tessera_t01_gap_fixes.py` exits 0 (12/0/0/1). |
| **MatSynth rows already measured** | Relief: shared local-slope bound fix, 24-lobe SSIM 0.818789→0.975739 (parity residual ruled out, not claimed). Mip-tail consumer/proof, loader, PlayerRuntime route, gutter-safe repacked atlas (336 edge cases, 451,920 footprints, 0 violations). Dense truth T3 own-asset geometry/silhouette/AO measured; T2/T4/AAA not measured and not claimed. |

## 2. What remains open / blocked — and exactly what evidence would close it

### 2.1 C-02 G2 — 100k particles at 60 Hz (reliability) — **FAIL**

**Current facts.**

- Wave N release (exact recipe via persistent `ContinuumEffect3D`, zero-copy shared-content
  path, 192², 3×24 steps, 22/22 checks): frame wall **p50 10.174 / p95 67.297 ms** against the
  16.666668 ms budget (steady p95 30.357 ms). CPU encode p95 11.808 ms and GPU busy union p95
  8.354 ms are inside budget — the blocker is the GPU completion-wait tail / idle envelope
  (steady wait p95 28.64 ms). Per-round p95 18.74 / 67.30 / 19.45 ms.
  [release 60 Hz](../continuum-c02-release-60hz-v1/README.md)
- Wave O genuine depth-2 pipelined submission (release, exact recipe, 4 repeats × 3×120 frames,
  zero readbacks): **1 PASS / 3 FAIL**. Repeat A passed (post-seed inter-submission p95 **11.848 ms**,
  min steady completion 143.29 fps). Repeats B/C/D failed: post-seed p95 **59.82 / 38.91 /
  16.86 ms**; post-fill heavy-window (steps 4–24) p95 **41.23 / 17.64 / 43.89 ms**; encode p95
  rose to 54.87 / 35.56 / 11.55 ms (host load 25–31). GPU busy union p95 was 5.3–7.6 ms in all
  repeats. One repeat cannot be cherry-picked. Pipelined per-CB G3 was not preserved
  (particle_step up to 2.53–2.62 ms in the heavy window in two repeats).
  [pipelined throughput](../continuum-c02-pipelined-throughput-v1/README.md)

**Evidence that would close it.** A pre-declared, release-mode protocol on the exact authored recipe
(100,000 alive, trail 8, sections 6, seed 1337, persistent scene node, zero-copy shared-content,
no per-frame readback) that:

1. defines the 60 Hz clock (post-seed inter-submission throughput and/or full presented frame
   including GPU completion wait) and the window (steps 4–24 heavy window and the whole enabled
   run separately);
2. runs **≥4 independent repeats on a recorded, adequately idle host** (load average recorded) and
   **every** repeat's p95 is ≤ 16.666668 ms — not 1 of 4;
3. keeps the pipeline bounded (depth 2), shows alive counts/hashes/determinism and zero uploads,
   allocations and readbacks, and reports per-round spreads; and
4. if pipelining is the route, also shows the heavy-window per-CB `particle_step` p95 < 2 ms
   (G3) is preserved.

The tail cause must be removed or bounded (GPU completion-wait / host CPU contention), not just
re-rolled. A real windowed/swapchain frame would satisfy the strongest reading; the current gate
scopes to the offscreen ZeroCopyViewportBridge path.

**C-02 G1 — production scene path — PARTIAL.** The persistent `ContinuumEffect3D` node is
delivered and used by the release path (851 B `.fscn`, 11/11, 100,000→47,420 alive, HDR
identical to the attach proof each step), but every capture is 192×192 offscreen: no
windowed/swapchain/present or editor-viewport capture at 100k, and no dedicated
inspector/cook route. Evidence to close: a 100k windowed/presented or editor-viewport capture
through the scene-defined producer (pixels + frame counters), or an explicit owner scope
waiver for the offscreen `PlayerRuntime` entrypoint. The C-02 v2 dossier also notes that the
"game event or WorldField input" brief criterion (§2.4) remains NOT_MEASURED.

### 2.2 T-01 T01-12 — windowed / presented (on-screen) — **PASS** (window addendum)

**Now measured.** The unlocked retry
([tessera-eframe-window-unlocked-v1](../tessera-eframe-window-unlocked-v1/README.md),
[gate-sphere receipt](../tessera-eframe-window-unlocked-v1/receipt.json),
[GPU-driven 1M receipt](../tessera-eframe-window-unlocked-v1/gpu-driven-1m/receipt.json)) captured
the real `foreplay-editor --gui` eframe window (2880×1732, Apple M5 / Metal):
`ViewportCommand::Screenshot` → `egui::Event::Screenshot` delivered a 2880×1732 PNG after the
capture window was made frontmost (`with_always_on_top()` + one `ViewportCommand::Focus`; the first
unlocked retry still failed with 640/640 Occluded). The **gate-sphere** `TesseraVisBuf` path uses
the same-device `Existing` handoff (instance/adapter/device/queue same) and records
**`zero_copy_present_frames=3`** at the screenshot request, 1 CPU presentation readback, 1 native
texture registration, 0 stale releases, `native_present_error=null`,
`g3o_actual_eframe_window_zero_copy_verified=true`. A **separate GPU-driven 1M window** capture
(`ViewMode3D::TesseraVisBufGpuDriven`, persistent 1,006,560-triangle / 505,421-vertex node,
20,997-cluster DAG; 1 build, 3 frames, 3 CPU presentation readbacks; indirect raster
`[20997,1,1]`) delivered a 2880×1732 screenshot — but presents through the **CPU presentation
copy** (`ColorImage` → egui `TextureHandle`): `zero_copy_present_frames=0` and
`g3o_actual_eframe_window_zero_copy_verified=false` for that receipt.

**Scope.** The zero-copy claim belongs only to the gate-sphere window receipt. The GPU-driven 1M
window screenshot is real presented-window evidence but is not zero-copy. No interactive input was
exercised; counters are per UI pass, not a timing claim; `validation_render_scopes=0`; both
receipts record `t01_closed=false`. The historical Wave I blocked
[window attempt](../tessera-eframe-window-v1/README.md) and the 06:52
[screen-lock re-probe](screen_lock_reprobe.txt) are unchanged.

### 2.3 T-01 T01-13 — second backend — **NOT_MEASURED (probe negative)**

**Current facts.** The Wave O probe covers: default wgpu build on Apple = **Metal only**
(`Backends(METAL)`); with `wgpu/vulkan-portability` + MoltenVK 1.4.2 the Apple M5 adapter works and
minimal compute/render readbacks pass, but the full 1M GPU-driven view fails at MSL compile in the
hierarchy culler (`gl_WorkGroupSize`, `spvArrayCopyFromConstantToThreadGroup`), and the
CPU-selected VisBuf fallback also fails its shader compile; ANGLE GL is ES3.0 render-only (compute
limits all 0); MoltenVK is the same Apple M5 hardware, not independent non-Apple evidence.
[second-backend probe](../tessera-second-backend-probe-v1/README.md)

**Evidence that would close it.** Either (a) a qualifying **non-Metal/non-Apple backend** receipt
that runs the 1M GPU-driven view end-to-end (selected/produced counts, oracle depth/rgba8/identity
mismatches, coverage/IoU, validation clean, steady allocations), or (b) an explicit, owner-recorded
unsupported-fallback disposition for that backend (the probe's negative result is not treated as
such a receipt). Making MoltenVK shader translation work would be a feature change, not evidence.

### 2.4 The other C-02 brief criterion — **NOT_MEASURED**

The [next-wave brief](../continuum-tessera-next-wave-brief.md) adds "one game event or WorldField
input visibly changes the result"; none of the recorded receipts exercises it (spawn/burst,
sub-emitter and cascade channels exist, but no game-event/WorldField source). Evidence: one
external game event or WorldField input, with an aligned control, visibly changes pixels and the
alive/compaction state. This is separate from the seven C-02 gates.

### 2.5 REA ledger, CI and the broader plan

**Current facts (Wave N–O ledger snapshot, re-pinned `63705c68`; validator run at this verdict).**
121 claims: **34 verified** (all proof-scoped), 36 partial, **14 open**, 2 unknown, 35 superseded,
**0 closed**. 16 unknowns: **10 open, 3 blocked**, 3 resolved. 69 gates: 63 pass, **2 fail**
(`REA-G-0035` "Continuum unified GPU timing v2 100k run (NOT_MEASURED)" and `REA-G-0068`
"Tessera second-backend GPU-driven probe (Wave O; no cross-backend frame)"), 3
skipped-unavailable (`REA-G-0002/0003/0043`), 1 not-run (`REA-G-0004`, required-check CI
enforcement and GPU runner). The snapshot pins `63705c68` (current at snapshot; worktree dirty).
The ledger explicitly says T-01/C-02 remain open (`REA-U-0002`, `REA-U-0012`) and that the full
T/C/P ledger is only sampled (`REA-U-0009`), not dispositioned. The snapshot predates the unlocked
eframe window receipts and does not yet cite them.

**Evidence that would close it.** A further ledger refresh at the closing commit with any new
window/second-backend receipts; run the GitHub Actions workflow (never run) and configure branch protection;
produce the required GPU-runner gate receipts or an accepted unavailable disposition; close
unknowns one by one with evidence (including the blocked window, CI and source-boundary unknowns, once re-tested);
change a proof-scoped claim to `closed` only after its full gate (not just a proof) passes; and
disposition every declared T/C/P row instead of sampling.

## 3. Were the original closure-board gaps all measured or explicitly blocked?

**No.** These are the original G1–G8 closure conditions from the top of the
[closure board](../continuum-tessera-closure-board.md) and their current disposition:

| Gap | Original closure condition | Current disposition |
|---|---|---|
| G1 relief parity | bound/local-gradient fix measured; parity or measured cause | **Measured** — bug fixed (SSIM 0.975739 / 0.946128 crop); residual ruled out as cause, parity not claimed |
| G2 mip-tail consumer | manifest validated + used in a real capture | **Measured at proof level**; later loader/route/gutter slices landed, but no production/cook/catalog consumer |
| G3 Tessera real GPU draw (T-01) | one real mesh through GPU visbuf → view, adapters/commands/readback truth | **NOT CLOSED** — T-01 is 12 PASS / 1 NOT_MEASURED |
| G4 Continuum runtime (C-02) | stateful runner + authored producer + off/on capture, no per-call re-upload | **NOT CLOSED** — C-02 v2: 5 PASS / 1 PARTIAL / 1 FAIL (G1 PARTIAL, G2 60 Hz FAIL) |
| G5 REA ledger | data ledger with evidence IDs, unknowns, verifier gate | **Partially delivered** — validator OK, 121 claims (34 proof-scoped verified, 0 closed), 16 unknowns, 69 gates; pin `63705c68` (Wave N–O snapshot) |
| G6 CI/GPU/perf gate | required-check workflow + runnable fail-closed wrapper documenting unavailable GPUs | **NOT CLOSED** — local wrapper is deterministic (`gpu_checks_executed=false`), Actions **never run**, no branch protection, no GPU job |
| G7 dense truth | corrected comparison or recorded open limitation, no truth claim | **Measured at own-asset T3 scope** (silhouette/AO); T2/T4/AAA remain not measured/not claimed |
| G8 remaining plan ledger | not claimed; later waves | **Open** — DAG/streaming/IR/cook first slices exist, broad T/C/P ledger is sampled only (`REA-U-0009`) |

So the requirement set is a mix of **measured-and-passing (at scope)**, a **measured-but-FAIL**
(C-02 G2) and a **measured PARTIAL** (C-02 G1), **NOT_MEASURED** clauses (T-01 second
backend, WorldField input), and simply **not-run / unstarted** rows (CI Actions, ledger unknowns,
broad ledger, production wiring). It is not true that every outstanding requirement is either
measured or explicitly blocked.

## 4. Method and reproduction

Read-only; no new GPU work:

```sh
python3 scripts/verify_rea_evidence_ledger.py           # exit 0, current counts above
python3 docs/ports/convergence/rea/test_ledger_validator.py   # 16 tests OK (~98 s)
python3 scripts/verify_tessera_t01_gap_fixes.py        # exit 0, 12 PASS / 1 NOT_MEASURED; also verifies the window receipts
python3 scripts/verify_continuum_c02_closure_v2.py     # exit 0, current 5 PASS / 1 PARTIAL / 1 FAIL
python3 scripts/verify_continuum_c02_closure.py        # exit 0 — verifies the HISTORICAL v1 dossier only
python3 scripts/verify_continuum_tessera_final_closure_verdict.py   # checks gates.json + upstream verdicts
```

The screen-lock re-probe used `CGSessionCopyCurrentDictionary` via Swift and
`ioreg -n Root -d1 -l | grep IOConsoleLocked`; output is [screen_lock_reprobe.txt](screen_lock_reprobe.txt).
`verify_continuum_c02_closure.py` still exits 0 because the v1 dossier's own hashes are unchanged;
it is not a statement that its old verdicts are current.

Files: [gates.json](gates.json) · [manifest.json](manifest.json) ·
[screen_lock_reprobe.txt](screen_lock_reprobe.txt) ·
[verifier](../../../scripts/verify_continuum_tessera_final_closure_verdict.py).
