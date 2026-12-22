# MatSynth trim-sheet evidence index

**Date:** 2026-12-21  
**State:** partial proof chain; not an AAA-quality or full-game-renderer claim.

**Visual overview:** [matsynth-trim-proof-report.html](matsynth-trim-proof-report.html)

## Proof chain at a glance

| Step | Artifact | Evidence |
|---|---|---|
| Research + plan | [completion report](continuum-tessera-rea-completion-report.md) §6–§7 | MatSynth/foil audits, gap ledger M-01…M-13, AAA references, six-capture programme, fan-out lanes |
| Data contract | [trim_sheet.rs](../../crates/foreplay-ir/src/trim_sheet.rs) | `TrimSheetSpec`, coverage, per-triangle density + `TexelDensityContract`; 12 tests |
| UV authoring | [uv_atlas.rs](../../crates/foreplay-polyamour/src/uv_atlas.rs) | pinned foil-core 0.2.0 adapter; 15 tests; MIT NOTICE; density/UDIM limits recorded |
| Baseline atlas | [matsynth-trim-baseline-fixture](matsynth-trim-baseline-fixture/README.md) | 3072×1536, 768 px/m, 12 regions, zero uncovered, SHA-256 manifest; [density SVG](matsynth-trim-baseline-fixture/texel_density_map.svg) + [report](matsynth-trim-baseline-fixture/texel_density_report.json); 7 tests |
| CPU shaded proof | [matsynth-trim-proof-v1](matsynth-trim-proof-v1/README.md) | flat → raking normal/AO/roughness → 24-layer parallax for 2 regions; 3 tests |
| Real renderer proof | [matsynth-trim-engine-proof-v1](matsynth-trim-engine-proof-v1/README.md) | production unified HDR renderer via `ImportedPbrTextures`; albedo-only vs normal+roughness; hardware GPU; 85.8% / 88.5% pixels changed |
| Mip / gutter audit | [matsynth-trim-mips-v1](matsynth-trim-mips-v1/README.md) | height-aware per-region mips; 12/12 packed regions have 0 px gutter; 3 tests |
| Real mip proof | [matsynth-trim-engine-mip-proof-v1](matsynth-trim-engine-mip-proof-v1/README.md) | 7-level chains uploaded via `ImportedImage::with_mip_levels`, trilinear sampler; 192 px minified captures; mip tests 2 + existing imported tests 2 pass |
| All-region mip-tail contract (R4) | [matsynth-trim-mip-tail-contract-v1](matsynth-trim-mip-tail-contract-v1/README.md) | 12 regions × 7 levels = 84 levels / 336 PNGs / 32,290,254 B; contract tests 11 + generator 6; packed atlas still 0 gutter |
| Relief-parity sweep (R3) | [matsynth-causal-relief-parity-sweep-v1](matsynth-causal-relief-parity-sweep-v1/README.md) | 24 lobes best; no lobe/amplitude restores parity; slope-bound/AO cause candidate |
| Mesh-level + AO proof (R5) | [matsynth-trim-engine-mesh-proof-v1](matsynth-trim-engine-mesh-proof-v1/README.md) | 3-block mesh, 18 faces, 2 views, 1024×768, AO off/on and depth; all 16 hashes match |
| External reference review (R6) | [matsynth-trim-external-reference-review.md](matsynth-trim-external-reference-review.md) · [dense truth](matsynth-trim-dense-truth-v1/README.md) | 14 public references, named protocol, one owned T1 synthetic readout (not T2/T3/T4) |
| Relief shader-bound fix (G1) | [matsynth-causal-relief-parity-fix-v1](matsynth-causal-relief-parity-fix-v1/README.md) | 24-lobe SSIM 0.818789→0.975739 full, 0.740734→0.946128 crop; shared local-slope; not parity |
| All-region mip-tail engine proof (G2) | [matsynth-trim-mip-tail-engine-proof-v1](matsynth-trim-mip-tail-engine-proof-v1/README.md) | 12 regions, 36 hardware frames, 354,088/423,936 px changed; validated 336-artifact contract consumed |
| Tessera GPU slice (G3) | [tessera-gpu-first-slice-v1](tessera-gpu-first-slice-v1/README.md) | persists GPU visbuf renderer + texture/composite; 5,708-tri proof; T-A not closed |
| Continuum persistent slice (G4) | [continuum-persistent-runtime-v1](continuum-persistent-runtime-v1/README.md) | stateful runner and unified consumer: 16/16 checks; no production wire yet |
| Dense truth v2 (G7) | [matsynth-trim-dense-truth-v2](matsynth-trim-dense-truth-v2/README.md) | area-weighted truth flips normal p95 to PASS (4.66°); truth operator named |
| REA ledger + CI seed (G5/G6) | [REA ledger](../ports/convergence/rea/README.md) | 37 claims / 69 sources / 11 unknowns, validator+16 self-tests OK, CI workflow added |
| Tessera editor view proof (G3b) | [tessera-main-view-slice-v1](tessera-main-view-slice-v1/README.md) | real ViewMode3D + persistent GPU visbuf; 10 editor tests; IoU 0.9314; not desktop/zero-copy; T-A not closed |
| Continuum production producer (G4b) | [continuum-production-producer-v1](continuum-production-producer-v1/README.md) | PlayerRuntime unified frame input now particles: Some; 13/13 checks; 3+4 tests |
| Relief residual probes (G1b) | [matsynth-causal-relief-parity-residual-v1](matsynth-causal-relief-parity-residual-v1/README.md) | env_amp/shadow-step probes ruled out; code restored to Wave C; no change adopted |
| Continuum/Tessera IR recipes (P-01) | [continuum-tessera-ir-recipes-v1](continuum-tessera-ir-recipes-v1/README.md) | data-only recipes, 5 effects + Tessera budget, 61+4 ir tests pass |
| REA ledger refresh | [REA ledger](../ports/convergence/rea/README.md) | 49 claims / 118 sources / 15 unknowns / 9 gates, 3 proof-scoped verified |
| Trim mip-tail route (G2b) | [matsynth-trim-mip-tail-route-v1](matsynth-trim-mip-tail-route-v1/README.md) | reusable loader+cached materials; 12-quad frame 1024×512; 3+2 tests |
| Tessera T-A gate capture (G3c) | [tessera-gate-t-v1](tessera-gate-t-v1/README.md) | IoU 0.999004, p95 1.27e-5, clean wgpu scopes, same-device zero-copy gate host; T-01 open |
| Tessera DAG first slice (G3d) | [tessera-dag-first-slice-v1](tessera-dag-first-slice-v1/README.md) | 1,006,560-tri DAG → 11,111 clusters, 50-view cull, 186,706 selected, 3.84× compressed; not hierarchical traversal |
| Continuum indirect scale (G4c) | [continuum-indirect-scale-v1](continuum-indirect-scale-v1/README.md) | 100k particles, alive compaction+indirect, 22/22, p95 ~0.73 ms; strict p95<2 not robust |
| Continuum IR recipe consumer (G1c) | [continuum-ir-recipe-consumer-v1](continuum-ir-recipe-consumer-v1/README.md) | player producer now consumes foreplay-ir recipe; 13/13 proof; 5+7 tests |
| T3 dense truth (G7b) | [matsynth-trim-dense-truth-t3-v1](matsynth-trim-dense-truth-t3-v1/README.md) | displaced-block T3, silhouette p95 passes sampled grids, strict depth max fails all |
| Cargo CI gates (G6b) | [continuum-ci-cargo-gates-v1](continuum-ci-cargo-gates-v1/README.md) | workflow cargo job + local gate wrapper exit 0; Actions unrun |
| Tessera DAG hierarchy (G3e) | [tessera-dag-hierarchy-v1](tessera-dag-hierarchy-v1/README.md) | 20,971-cluster valid DAG; hierarchical==flat all 50 views; 373 holes open |
| Tessera work-item cap (G3f) | [tessera-work-item-cap-v1](tessera-work-item-cap-v1/README.md) | 3,072-item cut renders, 100% coverage, index buffer; 5 tests |
| Tessera eframe host (G3g) | [tessera-eframe-host-v1](tessera-eframe-host-v1/README.md) | same-device Existing handoff; zero-copy 5/6 gate host frames; window unverified |
| Continuum spawn channel (G4d) | [continuum-spawn-channel-v1](continuum-spawn-channel-v1/README.md) | 100k capacity spawn/burst, 25/25 proof, 6 tests |
| T3 AO dense truth (G7c) | [matsynth-trim-dense-truth-t3-ao-v1](matsynth-trim-dense-truth-t3-ao-v1/README.md) | AO MAE pass, p95/occlusion trade measured, own T3 only |
| Trim runtime proof (G2c) | [matsynth-trim-mip-tail-runtime-proof-v1](matsynth-trim-mip-tail-runtime-proof-v1/README.md) | PlayerRuntime attach/select quad, 12/12, 72.79% px; 6 tests |
| Tessera 1M draw slice (G3i) | [tessera-million-draw-slice-v1](tessera-million-draw-slice-v1/README.md) | 7,923 items / 1,006,560 tris, actual raster dispatch, 100% owned by ≥2048 items |
| Tessera hole fix (G3h) | [tessera-holes-fix-v1](tessera-holes-fix-v1/README.md) | 373→0 holes with high-precision global grid snap; IoU .999980 |
| Resident sub-emitters (G4e) | [continuum-resident-subemitter-v1](continuum-resident-subemitter-v1/README.md) | 120k child spawns / 40k ring, 17/17 proof |
| Full-frame GPU timing (G4f) | [continuum-gpu-timing-v1](continuum-gpu-timing-v1/README.md) | marker fix; 64px control valid, 100k Metal timestamp NOT_MEASURED |
| Gutter-safe atlas (G2d) | [matsynth-trim-gutter-repack-v1](matsynth-trim-gutter-repack-v1/README.md) | 128px halo, 451,920 footprints 0 violations |
| Tessera GPU hierarchy (G3l) | [tessera-gpu-hierarchy-v1](tessera-gpu-hierarchy-v1/README.md) | 50/50 sweep GPU==CPU==flat, 4 dispatches/cull |
| Tessera HW queue consumer (G3j) | [tessera-hwqueue-consumer-v1](tessera-hwqueue-consumer-v1/README.md) | mode-2 compute fallback, 26,190 px, IoU .999778 vs split control |
| Tessera page streaming (G3k) | [tessera-page-streaming-v1](tessera-page-streaming-v1/README.md) | 12-page/95,664 B payload; evict 17,473 px, reload bit-identical |
| Continuum timing v2 (G4g) | [continuum-gpu-timing-v2](continuum-gpu-timing-v2/README.md) | persistent pool attempted; 100k Metal inversion persists; NOT_MEASURED |
| Continuum sub-emitter cascade (G4h) | [continuum-subemitter-cascade-v1](continuum-subemitter-cascade-v1/README.md) | 2-gen cascade, 100k proof 17/17, 11 gpu tests |
| Tessera perf comparison (G3m) | [tessera-perf-comparison-v1](tessera-perf-comparison-v1/README.md) | CPU submit 73.7× median, sync frame 10.9×, load-contended |
| Tessera GPU-driven visbuf (G3n) | [tessera-gpu-driven-visbuf-v1](tessera-gpu-driven-visbuf-v1/README.md) | GPU-selected work list, 50/50 slot equality; 10 dispatches/frame; 0 mismatches |
| Tessera eframe window probe (G3o) | [tessera-eframe-window-v1](tessera-eframe-window-v1/README.md) | real window opened, same-device host; locked console blocks present (Occluded 479) |
| Continuum 100k runtime (G4i) | [continuum-100k-runtime-v1](continuum-100k-runtime-v1/README.md) | 100k on PlayerRuntime, 19/19, 0 post-seed uploads; p50 140.7ms wall incl readback |
| Five canonical effects (G4j) | [continuum-five-effects-v1](continuum-five-effects-v1/README.md) | all 5 distinct pixel receipts, 70/70 checks |
| Verifier scorecard (P-08) | [continuum-scorecard-v1](continuum-scorecard-v1/README.md) | 14 rows 8P/1F/5NM, receipt hash/metric checks |
| Cook artifact seed (P-03) | [continuum-cook-artifact-v1](continuum-cook-artifact-v1/README.md) | content-addressed manifest/cache, 19 tests, last-good refs |
| Tessera hardware RenderPass (G3p) | [tessera-hw-render-pass-v1](tessera-hw-render-pass-v1/README.md) | opt-in vertex-pulling RenderPass+draw_indirect, IoU 1.0 vs fallback |
| GPU page-fault loop (G3q) | [tessera-gpu-page-feedback-v1](tessera-gpu-page-feedback-v1/README.md) | GPU miss list → host load → converged frame5; evict/reload identical |
| Hierarchical indirect dispatch (G3r) | [tessera-gpu-hierarchy-indirect-v1](tessera-gpu-hierarchy-indirect-v1/README.md) | actual indirect grids 329→102 mean, 50/50 oracle; Hi-Z not done |
| GPU-driven editor view (G3s) | [tessera-gpu-driven-mainview-v1](tessera-gpu-driven-mainview-v1/README.md) | new ViewMode, 0 mismatches, IoU .999841, steady HAL0 |
| Native Metal GPU timing (G4i-native) | [continuum-gpu-timing-native-v1](continuum-gpu-timing-native-v1/README.md) | 100k valid 16/16; overlay p50 1.462/p95 2.690 ms; r .9666 |
| Hi-Z hierarchy culling (G3t) | [tessera-gpu-hierarchy-hiz-v1](tessera-gpu-hierarchy-hiz-v1/README.md) | 13 occluder cases, −53.6% selected, 0 false culls over 19,386 clusters |
| 1M GPU-driven editor view (G3u) | [tessera-gpu-driven-mainview-1m-v1](tessera-gpu-driven-mainview-1m-v1/README.md) | 1,006,560 tris rendered, 3,787 selected, 0 oracle mismatches, IoU .999968 |
| RenderPass editor view (G3v) | [tessera-main-view-renderpass-v1](tessera-main-view-renderpass-v1/README.md) | opt-in mode, RP vs fallback .999989, 17 tests |
| C-02 closure dossier (G4k) | [continuum-c02-closure-v1](continuum-c02-closure-v1/README.md) | NOT CLOSED 3 PASS/4 PARTIAL; missing exact 100k timing path |
| C-02 exact-production timing (G4m) | [continuum-c02-exact-timing-v1](continuum-c02-exact-timing-v1/README.md) | exact recipe 20/20; particle_step p95 3.592 ms FAIL, GPU busy p95 12.49 ms |
| C-02 readback-free path (G4n) | [continuum-c02-readback-free-v1](continuum-c02-readback-free-v1/README.md) | 29 timed frames 0 map batches; 20/20; zero-copy skips blocking-only stages |
| Persistent 1M scene node (G3w) | [tessera-gpu-driven-mainview-1m-scene-v1](tessera-gpu-driven-mainview-1m-scene-v1/README.md) | 309B fscn node regen 1M mesh through ticks; 1 persistent view build |
| Hi-Z in GPU-driven view (G3x) | [tessera-gpu-driven-view-hiz-v1](tessera-gpu-driven-view-hiz-v1/README.md) | prev-depth Hi-Z selected −54.47%, 0 false culls, 0 mismatches |
| C-02 sim optimization (G4o) | [continuum-c02-sim-optimization-v1](continuum-c02-sim-optimization-v1/README.md) | particle_step p95 3.592→1.596 ms PASS; G2 wall still fail |
| Continuum scene node (G4p) | [continuum-scene-node-v1](continuum-scene-node-v1/README.md) | ContinuumEffect3D node 851B, 11/11, same hashes |
| Zero-copy shared content (G4q) | [continuum-c02-zero-copy-parity-v1](continuum-c02-zero-copy-parity-v1/README.md) | shared policy 0 px diff, all29 frames; SSGI/SSR default gap25% |
| T-01 closure audit (G3y) | [tessera-t01-closure-audit-v1](tessera-t01-closure-audit-v1/README.md) | NOT CLOSED 7P/3Pa/0F/3NM; dispatch count corrected to13 |
| C-02 release 60Hz (G4r) | [continuum-c02-release-60hz-v1](continuum-c02-release-60hz-v1/README.md) | release wall p50 10.17/p95 67.30 FAIL; GPU busy p95 8.354; CPU encode p95 11.808 |
| T-01 gap fixes (G3z) | [tessera-t01-gap-fixes-v1](tessera-t01-gap-fixes-v1/README.md) | 11 PASS/0 PARTIAL/2 NM; dispatch corrected13; real GLB hero; present p95 11.81 vs92.76 legacy |
| C-02 pipelined throughput (G4s) | [continuum-c02-pipelined-throughput-v1](continuum-c02-pipelined-throughput-v1/README.md) | depth2 pipelining; 1/4 repeats pass p95 12.3; G2 not closed (host CPU noise) |
| Second backend probe (G3aa) | [tessera-second-backend-probe-v1](tessera-second-backend-probe-v1/README.md) | Metal only; MoltenVK fails on compute shader MSL; ANGLE ES3 no compute |
| C-02 closure dossier v2 (G4t) | [continuum-c02-closure-v2](continuum-c02-closure-v2/README.md) | NOT CLOSED 5P/1Pa/1F; G2 fail 67ms, G3 1.596 pass |
| Final closure verdict (G3ab) | [continuum-tessera-final-closure-verdict-v1](continuum-tessera-final-closure-verdict-v1/README.md) | goal_achieved=false; original board G1–G8 not all measured |
| Unlocked real window (T01-12) | [tessera-eframe-window-unlocked-v1](tessera-eframe-window-unlocked-v1/README.md) | real 2880×1732 eframe screenshot; gate sphere zero-copy3; 1M GPU-driven window CPU-copy |
| Cascade unified pixels (G4l) | [continuum-cascade-unified-pixels-v1](continuum-cascade-unified-pixels-v1/README.md) | gen2 visibly 481 px at step10, 1,426 px at step23; 19/19 |

## Verify all evidence manifests

```sh
python3 scripts/verify_matsynth_trim_evidence.py
# MatSynth trim evidence: OK (486 files checked; 12 regions; hashes/coverage/mips verified)
```

## Honest remaining gaps

- Packed atlas has **zero gutter**: per-region mip tails work, but cross-region atlas sampling is not safe.
- No AO in the imported-PBR engine proof; no POM self-shadow; no GI/shadows/streaming.
- One textured quad, two regions; no real-time scene, mesh bake, or performance benchmark.
- No external AAA image comparison or blind preference test; the six-capture 0.5–15 m matrix is still a programme, not completed evidence.
- No final trim-sheet authoring/cook integration (IR/editor/harness/UV assignment).
