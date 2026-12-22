# Continuum / Tessera / MatSynth — closure board

**Opened:** 2026-12-21 (new user goal: fan out agents to finish remaining gaps)  
**Authorities:** [completion report](continuum-tessera-rea-completion-report.md) · [review remediation plan](matsynth-trim-review-remediation-plan.md) · [next-wave brief](continuum-tessera-next-wave-brief.md) · [evidence index](matsynth-trim-evidence-index.md)

A gap is closed only when a concrete artifact exists with a rerunnable test/command and measured
result. Documentation-only slices are marked as such. No claim of "Tessera is drawing", "Continuum
is live" or "AAA supersession" is allowed without the gate evidence.

## Still-open gaps at the start of this goal

| # | Gap | Closure condition | Assigned wave |
|---|---|---|---|
| G1 | R3 relief parity unfixed; suspected loose Gaussian slope bound feeding AO/shadow | after bound/local-gradient fix, lobe-24 capture improves parity or a measured cause remains | Wave C `relief-bound` |
| G2 | R4 mip-tail contract has no consumer / validated engine capture | manifest is read, validated, uploaded, used in a real capture (all regions or declared subset) | Wave C `mip-tail-consumer` |
| G3 | Tessera real GPU draw (T-01) | one real mesh through GPU visbuf → texture/composited view, adapters/commands/readback truth recorded | Wave C `tessera-gpu-slice` |
| G4 | Continuum persistent runtime + renderer consumer (C-02) | stateful `AdvancedParticlesGpuRunner`, authored effect producer in unified renderer, off/on capture; no per-call re-upload | Wave C `continuum-persistent-slice` |
| G5 | No REA evidence ledger / recorded source manifest | data ledger with evidence IDs, oracle/UE references, unknowns, verifier gate; no fake `ev_` without content | Wave C `rea-ledger-ci` |
| G6 | No enforced CI/GPU/perf gate | at least a required-check workflow and runnable gate wrapper that fails closed, documents unavailable GPUs | Wave C `rea-ledger-ci` |
| G7 | Dense-truth warning: height-regenerated normals fail 6° p95 gate; T2/T3/T4 absent | run a corrected/final-filter comparison or record as open limitation in proof/plan; no truth claim | Wave C `dense-truth` |
| G8 | Remaining plan ledger: DAG, streaming, general materials, other Tier1 solvers, authoring IR/cook, wide material grammar etc. | not claimed; only first slices above | later waves |

## Wave C agent write scopes

- `relief-bound`: render shader files under `rays_house/causal_matsynth*`, new capture/report docs. No shared IR/verifier edits.
- `mip-tail-consumer`: proof binary and/or new player binary using the validated manifest; new proof dir/docs. Do not edit `trim_mip_tail.rs` unless a blocking bug is proven (report it first).
- `tessera-gpu-slice`: `nanite_compressed_visbuf.rs` / new proof binary/test, new docs; no Continuum edits.
- `continuum-persistent-slice`: `gpu_particles_advanced.rs` + new proof binary/test; avoid `unified_pipeline.rs` unless unavoidable (one writer). No Tessera edits.
- `rea-ledger-ci`: new `docs/ports/convergence/rea/**`, new script(s) and `.github/workflows/**`; no feature crate edits.
- `dense-truth`: new script/report under dense-truth dir and/or docs; no feature crate edits.

Every agent returns: files changed, exact commands, pass/fail artifact counts, honest remaining
limits. The lead reruns targeted tests and updates this board + evidence index.

---

## Wave C outcome — 2026-12-21

| Gap | Status | Measured result / evidence |
|---|---|---|
| G1 relief parity | **Improved, closed as a shader-bound bug; residual parity not claimed** | Replaced representation-specific `lip_s` in AO/crest heuristics with one shared local-slope from the height jet; certified intersection logic untouched. 24-lobe full SSIM **0.818789 → 0.975739**, PSNR 17.36→36.33 dB; crop SSIM **0.740734 → 0.946128**, PSNR 14.69→32.67 dB. Same 42,791 accepted px, same shared-depth error. 4 causal_matsynth tests pass. Not parity: fit height/slope and env_amp remain different. [README](matsynth-causal-relief-parity-fix-v1/README.md) |
| G2 mip-tail consumer | **Closed at proof level** | New consumer validates `TrimMipTailManifest` against spec, hashes all 336 PNGs, uploads 7 levels of albedo/normal/roughness/AO through real unified renderer, renders **all 12 regions** at 192 px (36 hardware frames). off→on changed **354,088 / 423,936 px (83.52%)**, mean per-region Δ 5.15/255; 288 extra levels uploaded. 3 consumer tests pass. Packed atlas still 0 gutter; no production sampler yet. [README](matsynth-trim-mip-tail-engine-proof-v1/README.md) |
| G3 Tessera GPU slice | **Partial — blocking piece landed, T-A not closed** | New `HardwareCompressedVisBufRenderer`: persistent pipelines/buffers/bind groups, `Rgba8Unorm` GPU output texture, compute raster→shade→texture copy, fullscreen composite; `render()` has no staging/readback (verification-only readback separate). 4 nanite_compressed_visbuf tests pass, including bit-identical texture path vs `execute()` and repeated-frame counters. Real `beech-2.glb` proof: 5,708 tris → 46 work items, 103,388 bytes (3.89× smaller), coverage IoU **0.99929**, depth p95 9.996e-5, `hw_clusters_count=0`, draw path staging=0/map_async=0. No app main-view receipt; no DAG/streaming; 2048-item cap. [README](tessera-gpu-first-slice-v1/README.md) |
| G4 Continuum persistent slice | **Partial — stateful GPU runner + unified consumer proof landed** | `step_resident`: seed uploads state once, later calls upload only uniforms/aux; 12 deterministic steps (two fresh runners match digests). Unified renderer off→on: 12,475/25,600 pixels changed; 11 post-seed frames show **0 buffer/texture/bind-group creations, 0 state/trail uploads, 0 counter resets**. 4 gpu_particles_advanced tests pass. Still no indirect/alive compaction, no 100k/60Hz measurement, proof-local JSON not IR recipe, production runtime still sets particles=None. [README](continuum-persistent-runtime-v1/README.md) |
| G5/G6 REA ledger + CI | **Seed ledger and local gate delivered; verified claims still 0** | 37 claim records, 69 source citations, 11 open unknowns, 6 owners, 4 gates (`verified=0`, 21 open, 12 partial, 2 unknown, 2 superseded). Stdlib validator checks pinned source blob hashes/excerpts/cross-links; 16 self-tests pass; wrapper is deterministic (`gpu_checks_executed=false`, 2 gates skipped-unavailable, 1 not-run). CI workflow added for ledger/self-tests/wrapper; branch protection not configured, no GitHub Actions run. [README](../ports/convergence/rea/README.md) |
| G7 dense truth | **Clarified; truth criterion now explicit, no AAA/T3 claim** | v2 shows area-weighted mean-normal truth: authored normal p95 3.25°, height-regenerated normal p95 **4.66° PASS** vs v1 UV-uniform 6.77 FAIL. Truth operator must be named. Continuous-limit POM check: 24-layer p95 0.807 mm pass, RMS 2.768% fail, max 16.7 mm fail; 1024/2048 layers still fail max at 1 pixel vs continuous. T3/AO/silhouette still NOT_MEASURED. [README](matsynth-trim-dense-truth-v2/README.md) |

**Lead verification:** relief tests 4 passed; mip-tail consumer tests 3 passed; `nanite_compressed_visbuf` tests 4 passed; `gpu_particles_advanced::tests` 4 passed; REA validator OK and 16 self-tests OK. Evidence verifier now hashes **486 files** (adds the 48 all-region mip-tail proof artifacts) and still reports OK for the 12-region contract.

**Still open after Wave C (do not claim otherwise):** app/main-view integration for Tessera and Continuum; DAG, streaming, 1M-triangle gate, general material binding; alive compaction/indirect particle draw and performance; production runtime producer for Continuum particles; IR authoring/cook for both; REA verified claims (0); CI has not actually run; T3/AO/silhouette; other T/C/P ledger rows.

---

## Wave D — integration and authoring closure

| Gap | Work package | Agent scope | Closure condition |
|---|---|---|---|
| G3b Tessera main-view | Wire GPU-resident `HardwareCompressedVisBufRenderer` composite into one real editor/player view and capture it against legacy control; record actual dispatch/readback facts. | editor `polyamour_model.rs` / viewport and/or new integration module; no Continuum files | chosen app-view capture with GPU adapter, composite pixels, zero draw-path readback; T-A gate notes |
| G4b Continuum production producer | Feed a stateful authored particle effect through a real runtime frame-input builder and prove off/on in the unified view; preserve resident state across frames. | player `runtime.rs` / new proof path + additive `gpu_particles_advanced` only; no Tessera files | runtime path sets `particles: Some`; repeated frames have no state re-upload; off/on captures; remaining perf/indirect notes explicit |
| G1b relief residual | Reduce remaining Gaussian/Holo difference from shared local-slope fix (fit residual, `env_amp` mismatch); sweep with same protocol. | `causal_matsynth.rs` / capture docs only | measurable SSIM/PSNR improvement or precise limitation; no parity claim without numbers |
| IR authoring schema P-01 | Data-only `ContinuumRecipe` and `TesseraGeometryRecipe` in foreplay-ir with serde, version, validation, roundtrip and capability metadata. | new `foreplay-ir/src/*` files + lib.rs only | recipe roundtrip + validation tests; no GPU structs |
| G5b ledger refresh | Reconcile REA ledger with Wave-C evidence, close/advance defensible claims, record remaining verification blockers; keep fail-closed validator. | `docs/ports/convergence/rea/**`, validator only | validator+self-tests pass; verified claims reflect actual gate receipts; pin updated honestly |
| G2b trim route | Wire validated mip-tail proof to a cook/asset-style loader or document exact production hook; no new ad hoc mip generation. | new player binary/module or docs+loader; no IR edits | one consumer route beyond proof binary or explicit blocked-owner note |

---

## Wave D outcome — 2026-12-21

| Gap | Status | Measured result / evidence |
|---|---|---|
| G3b Tessera view | **Delivered editor view-mode proof; T-A not closed** | New `ViewMode3D::TesseraVisBuf` in the real editor viewport + persistent `TesseraVisBufViewState` over `HardwareCompressedVisBufRenderer`/`ZeroCopyViewportBridge`; 1440×900 headless egui UI capture with 512×300 view, 6 frames, 1 renderer build. 168 tris → 2 clusters, 6,684 B (3.92×); coverage vs legacy IoU 0.9314 (lower than beech 0.99929; fan-shaped artifact documented, not diagnosed); depth p95 9.081e-4, r 0.98482. `app_view_receipt=true`; `desktop_window_screenshot=false`, `zero_copy_egui_present=false`. 10 editor tests pass. [README](tessera-main-view-slice-v1/README.md) |
| G4b Continuum production producer | **Delivered player-runtime producer proof** | `ContinuumParticleProducer` attached to public `PlayerRuntime`; real `unified_scene_input` sets `particles: Some(resident_state=true)` via PlayerRuntime offscreen unified path. Proof 13/13 pass: off→on 12,399/25,600 px changed (48.4%), 12 distinct HDR hashes; seed uploads 1 (10,240 B) + trail 1, then 11 post-seed frames 0 state uploads / 0 allocs; restoration to off==control. 3 producer tests + 4 gpu_particles tests pass. 160-particle spike only, no indirect/perf/IR scene node. [README](continuum-production-producer-v1/README.md) |
| G1b parity residual | **Ruled out; closed as no change justified** | env_amp shared / depth-range and local-slope shadow-march probes produce no material improvement (best +0.000012 SSIM, noise-level, not adopted); 24-lobe remains SSIM 0.975739 full / 0.946128 crop. Fit residual remains cause. Probe code reverted byte-identical to Wave C (`55576bf`), 4 tests pass; 24/48/64 restored captures byte-identical. [README](matsynth-causal-relief-parity-residual-v1/README.md) |
| P-01 IR recipes | **Data-only schema slice delivered** | `ContinuumRecipe` + `TesseraGeometryRecipe` modules in foreplay-ir with serde/version/validation/capability metadata, 5 canonical Continuum effects (real authored effect JSON imported as ember), Tessera beech budget, conversions where trivial. 61 unit + 4 integration tests pass (12 new). No runtime consumer / editor catalog / cook artifact; limits listed in README. [README](continuum-tessera-ir-recipes-v1/README.md) |
| G5b REA refresh | **Ledger refreshed to pin b59fcc9** | 49 claims, 118 sources, 15 unknowns, 6 owners, 9 gates; validator OK, 16 self-tests pass; wrapper deterministic, `gpu_checks_executed=false`, `gpu_gate_pass_records=3`, verified claims **3 proof-scoped** (Tessera headless visbuf, Continuum proof, all-region mip-tail proof). No row closed; T-01/C-02 remain partial/open; 3 resolved/10 open/2 blocked unknowns. [README](../ports/convergence/rea/README.md) |
| G2b trim route | **Reusable loader + route proof landed** | `TrimMipTailMaterialSet` loader validates/hashes 336 files, builds cached `ImportedPbrTextures` arcs; 12-quad route frame 1024×512 (hardware GPU), 467,497/524,288 nonblack, identical RGBA frames, steady-state pooled allocations 0. 3 loader tests + 2 route tests pass. Still proof-only, eager load (~96 MiB RGBA8), no runtime/cook integration; packed atlas zero gutter unchanged. [README](matsynth-trim-mip-tail-route-v1/README.md) |

**Lead verification:** ir tests 61+4 pass; REA validator OK + 16 self-tests OK; the agents' latest tests for Tessera (10 pass), Continuum producer (3+4), trim route (3+2), and parity cleanup (4 pass) are recorded in their README/manifests. Evidence verifier still hashes 486 proof artifacts.

**Remaining after Wave D:** production/live app integration and perf for Tessera/Continuum (T-01/C-02 open), DAG/streaming/1M gate, indirect particle draw, Continuum scene node/cook, Tessera recipe consumer, trim runtime/cook route, REA verified claims beyond 3 proof-scoped, CI actual run, T3/AO/silhouette, broad T/C/P ledger. Not claiming complete.

---

## Wave E — hard gates (Tessera T-A, Continuum scale, IR consumers, T3)

| Gap | Work package | Agent scope | Closure condition |
|---|---|---|---|
| G3c Tessera T-A residual | Diagnose/fix editor view mask artifact & low IoU; add wgpu error-scope instrumentation; attempt same-device/zero-copy present path. | `foreplay-editor/src/tessera_view.rs`, `viewport_3d.rs`, proof example + docs | sphere artifact explained/fixed or measured; error scope clean; present path truth; T-A gate met or exact unresolved listed |
| G3d Tessera DAG/high-count | First real cluster DAG / 1M gate slice: use `ClusterDagBuilder` and `PackedClusterPool` hierarchy or GPU queue consumer; don't fake 1M by struct arithmetic. | `tessera.rs`, `nanite_cluster_gpu.rs`, `nanite_compressed_visbuf.rs`, new docs | measured high-count geometry and DAG/cull receipt, or exact blockers |
| G4c Continuum indirect/scale | Alive compaction + indirect draw for `AdvancedParticlesGpuRunner`; measure 100k/60Hz if feasible; no per-frame state upload. | `gpu_particles_advanced.rs`, `unified_pipeline.rs`, new proof/docs | indirect args and alive list observed; count/GPU timing measured; scale gate status |
| G1c IR consumer | Consume `ContinuumRecipe` as the real `ContinuumParticleProducer` source rather than proof-local JSON; keep canonical 5 effects. | `continuum_producer.rs`, proof + docs; no renderer shader changes | runtime path builds from IR recipe; tests old producer behavior; no schema fork |
| G7b T3 dense truth | Build a T3 own-asset displaced-mesh/ray-traced reference for silhouette + depth truth (not AAA screenshot), measure silhouette p95 gate; AO if feasible. | scripts + new docs; no core renderer change | T3 artifact exists, silhouette metric measured and label vs T1/T2 explicit |
| G6b Cargo CI gate | Extend convergence-gates workflow with real cargo checks/tests (unit-level, path-filtered, documented commands) and local dry-run receipts; no GPU requirement claim. | `.github/workflows/**`, `scripts/run_ci_gate.sh`, docs | workflow has cargo job; local command passes; reported CI-unrun status |

---

## Wave E outcome — 2026-12-21

| Gap | Status | Measured result / evidence |
|---|---|---|
| G3c Tessera T-A gate | **T-A gate met for the gate capture; T-01 still open** | Root-caused the low IoU: visbuf camera used unpadded 480/300 aspect while 512×300 legacy target used 512/300. Fixed camera aspect/padded-view crop. 512×300 editor ViewMode3D path: mask IoU **0.931394 → 0.999004**, depth p95 **9.081e-4 → 1.270e-5**, Pearson 0.98482→0.999946; same 168 tris/cull. wgpu validation scopes clean. Added same-device `egui_wgpu::Renderer` gate-host capture: `zero_copy_present_frames=5`, presentation readbacks 1 (the initial register); stock eframe desktop host still uses CPU presentation (`zero_copy_egui_present=false` there). `ta_closed=true` for gate capture, `t01_closed=false`. 10 editor tests pass. Upper-left fan was an inward-wound sphere cap in the authored mesh, not visbuf; documented, unfixed. [README](tessera-gate-t-v1/README.md) |
| G3d Tessera DAG/high-count | **First DAG/cull slice delivered; 1M gate not closed** | 1,006,560-tri procedural displaced sphere → 11,111 clusters / 4 levels (LOD0 7,923 > 2,048 flat cap); 50-view GPU cull sweep (5 in cap / 45 over), ancestor overlap violations 0. Primary camera 1460 visbuf items / 186,706 selected tris; compressed 2,394,936 B vs 9,205,896 B equiv (3.84×), uncompressed vertex 0; coverage 67.62%, 373 interior hole px (0.09%). Flat all-cluster GPU cull read back to CPU, no hierarchical traversal; unparented roots carry ROOT_PARENT_ERROR; no legacy control; not 1M drawn. Tests 27 pass. [README](tessera-dag-first-slice-v1/README.md) |
| G4c Continuum indirect/scale | **Alive compaction + indirect draw delivered; p95 gate not robust** | Deterministic 3-pass GPU compaction + `pt_alive`/indirect args for billboards and ribbons (`draw_indirect`; old full array removed). 100k proof **22/22**: alive 90000→68845→45066→21484→0; 119 steady steps with 0 state/trail/counter/arg uploads and 0 GPU allocs; final dead frame byte-identical to off; off→on 22481/36864 px. GPU particle compute p50 0.6654 ms, p95 0.7325 ms (3 runs p95 0.8022/2.2598/0.7325; strict p95<2 ms not robust); 60 Hz step budget passes. Unified encoder GPU timing NOT_MEASURED (Metal timestamp issue). 5 gpu_particles + 1 unified test pass. [README](continuum-indirect-scale-v1/README.md) |
| G1c ContinuumRecipe consumer | **Closed for the player producer route** | Producer now stores `foreplay_ir::ContinuumRecipe`; removed proof-local schema; from JSON/embedded/legacy mapping goes through IR; validations + 13-field emitter conversion + bridge. 5 producer lib tests + 7 IR recipe tests pass; proof 13/13, exact deterministic 12-step replay restored with G4c compaction; same seed sha b6095c…, recipe sha 0c709133…; 11 post-seed zero state uploads. No editor/catalog/cook/scene node; only ember proof-rendered. [README](continuum-ir-recipe-consumer-v1/README.md) |
| G7b T3 dense truth | **T3 own-asset reference built; strict depth max still fails** | Displaced solid relief block from T1 dense height, exact column-sweep ray-height intersection, 2 views (35°/60°), 800-wide. Silhouette p95: flat quad 8.0/13.0 px FAIL; sampled grids 8tex/4tex/2tex/1tex/half all p95 ≤1 px PASS (half 0/0, 0.0%/0.0019% area). Depth strict max ≤5% PTV fails every sampled grid (edge branch flips); stated-border subset: half-tex passes all three depth gates at both views (p95 0.038/0.026 mm). T3 is own procedural, T2 absent, AO NOT_MEASURED, not AAA/T4. [README](matsynth-trim-dense-truth-t3-v1/README.md) |
| G6b Cargo CI gates | **Cargo job + local wrapper delivered; Actions unrun** | Workflow adds changes path filter, `cargo-foreplay-ir-tests` (cargo test -p foreplay-ir --locked), `gpu-gate-guard` explicitly skipped-unavailable; existing ledger job intact. `scripts/run_convergence_ci.sh --output .../receipt.json` exits 0: ledger OK, 16 tests, wrapper, 61 unit + 4 integration IR tests, `cargo_checks_executed=true`, `gpu_checks_executed=false`; receipt deterministic. No GitHub Actions run, no branch protection; megawave excluded. [README](continuum-ci-cargo-gates-v1/README.md) |

**Lead verification:** recorded agent runs: Tessera gate 10 tests, DAG 27 tests, Continuum indirect 5+1+1 tests, IR consumer 5+7 tests, T3 script run, CI local wrapper exit 0. Remaining gaps: desktop eframe zero-copy host, T-01 closure (DAG traversal, streaming, 1M drawn, materials, second backend, frame time), DAG hierarchy roots/incomplete mixing/holes/no legacy control, p95<2 ms repeatability and encoder-level timings, no spawn channel, no cook/editor consumers, T3 AO and T2/T4, actual CI. Goal not complete.

---

## Wave F — remaining hard gates

| Gap | Work package | Agent scope | Closure condition |
|---|---|---|---|
| G3e DAG hierarchy | Fix ClusterDagBuilder root/parent failure, implement hierarchical traversal and mixed-LOD cull; add legacy control; diagnose 373 hole pixels. | `nanite_cluster_gpu.rs`, `tessera.rs`, DAG proof/docs | hierarchy valid per-node; first hierarchical traversal receipt; holes/control addressed; no fake 1M |
| G3f Work-item cap | Remove/chunk the fixed 2048-work-item cap for compressed visbuf (dynamic buffers/work list), prove >2048 in-cap cut renders. | `nanite_compressed_visbuf.rs`, new proof/docs | >2048 items actual dispatch & pixel receipt, existing tests pass; qualifiers honest |
| G3g Desktop same-device host | Enable zero-copy present for stock eframe host via same-device `WgpuRenderDevice` construction; test path and capture. | `foreplay-platform`/`foreplay-render` wgpu device constructor, editor host, proof/docs | same-device host valid, zero-copy present frames count; or exact blocker |
| G4d Continuum spawn channel | Add GPU spawn/burst input + alive list update to resident runner without per-step full-state upload; measure (maybe sub-emitter). | `gpu_particles_advanced.rs`, new proof/docs; no Tessera/editor | spawn changes live count, 100k style stable, tests; honest limits |
| G7c T3 AO | Compute a CPU/ray AO reference for displaced block (hemisphere sampling) and measure AO error/occlusion vs candidate; AO gate if feasible. | scripts/dense-truth-t3 docs only | AO measured with named truth and limit; no AAA claim |
| G2c Trim runtime route | Integrate `TrimMipTailMaterialSet` into a live player runtime/offscreen path or cook manifest loader; avoid proof-only route. | player runtime/new proof, docs; no IR/Tessera | runtime consumes cached materials + mip chains, capture; remaining live gaps stated |

---

## Wave F outcome — 2026-12-21

| Gap | Status | Measured result / evidence |
|---|---|---|
| G3e DAG hierarchy | **Partial — hierarchy fixed + first traversal; holes/1M open** | Builder now gives every cluster one parent: 20,971 clusters, 4 levels, roots [0,0,0,4125], leaves [7923,0,0,0], 16,846 parent links, `validate_cluster_dag=Ok`. CPU top-down hierarchical cull equals flat GPU oracle all 50/50 views; primary visited 12,983/20,971, selected histogram [1050,76,29,305], 186,706 tris • same as flat LOD0 (1px cut no reduction); coarser/far views 57–63% tri reduction. Legacy control IoU 0.998971; 373 interior holes confirmed inside silhouette, not fixed. **13 tests pass**, new proof. No GPU hierarchy dispatch/steady-state/main view, no 1M. [README](tessera-dag-hierarchy-v1/README.md) |
| G3f Work-item cap | **Removed; 3,072-item cut renders** | Removed 2048 ceilings, added depth-resolved work-item-index buffer (u32) shared by raster/shade; `MAX_COMPRESSED_WORK_ITEMS` legacy alias only; device limit 33.5M items. 1024×576 proof: 3,072 items, 6,144 tris, dispatch raster [3072,1,1], 100% coverage, 196,614 pixels from item ≥2048, 0 mismatches, at-cap 2048 control overlap exact, execute==render; 5 tests pass. Extra 4 B/px. Flat list only, editor caller guard + payload aliases still 2048. [README](tessera-work-item-cap-v1/README.md) |
| G3g Desktop same-device host | **Same-device stock eframe handoff wired; headless zero-copy measured; window unverified** | `WgpuRenderDevice::from_existing`; editor supplies its instance/adapter/device/queue via `WgpuSetup::Existing`, `cc.wgpu_render_state` installs same-device `egui_wgpu::Renderer`; native TextureView registration then zero-copy paint, stale id freed. Host test builds=1 frames=4 readbacks=1 zero_copy=3. Gate capture 1440×900/512×300 6 frames → zero_copy 5, readbacks 1, handles same; 9 targeted editor tests pass. Actual eframe window not opened; `g3g_actual_eframe_window_zero_copy_verified=false`. T-01 open. [README](tessera-eframe-host-v1/README.md) |
| G4d Continuum spawn/burst | **Spawn/burst channel landed** | Capacity 100k: seed 60k → 54k alive; 10k append → +10k; 20k GPU burst → +19,437; alive checkpoints through step 90; 25/25 proof; seed one state upload, append 640k+320k B only, burst 80 B descriptor; post-burst 59 steps zero state uploads/allocs; unified spawn frame 6,815/25,600 px changed vs control; deterministic 2-run digests; 6 gpu tests pass. Sub-emitter still rejected; no GPU timing. [README](continuum-spawn-channel-v1/README.md) |
| G7c T3 AO | **T3 AO measured for own displaced block** | Cosine-weighted 16×24 hemisphere AO at 3072×1536 field, 4×4 camera SS; truth mean AO 0.9072/0.9071, occluded <0.5 is 4.66%/4.20%. Cheap H0 hemisphere: MAE 0.0218/0.0216 (plan MAE ≤0.05 PASS), p95 0.0902/0.0936, occlusion-fraction delta 0.0121/0.0143, occluded IoU 0.645/0.522. Shipped MatSynth AO passes MAE (0.0401/0.0425) but misses occlusion fraction by 0.039 and has p95 .17; constant-unoccluded fails. Convergence/determinism shown (bitwise repeat). Still T3 own asset, not T2/T4/AAA; 624 s CPU. [README](matsynth-trim-dense-truth-t3-ao-v1/README.md) |
| G2c Trim runtime route | **PlayerRuntime attach/select route proven** | `PlayerRuntime` optional cached `TrimMipTailMaterialSet` attachment; `unified_scene_input` emits one cached-Arc quad (pads extras/texture arrays). Proof 12/12: 512×256, 8 main/8 control frames, 6 trim tests pass; off→on 95,408/131,072 px changed (72.79%); same-tick control off equals off-after; stable Arc across 3 on frames, loader called once; steady on frames zero pooled allocs after first. Still explicit attach/select (no scene node/cook/catalog), one quad/region, eager ~96 MiB, imported uploads not pooled-metered, gutter 0. [README](matsynth-trim-mip-tail-runtime-proof-v1/README.md) |

**Lead verification:** all Wave-F artifact dirs exist; I will rerun selected test commands in the same turn. Remaining open: 373 holes and 1M drawn; GPU hierarchical traversal/streaming; editor 2048 guard; actual eframe window; sub-emitter; GPU timing; T2/T4/RSE; cook/editor/catalog consumers; CI real Actions.

---

## Wave G — close the remaining visible blockers

| Gap | Work package | Agent scope | Closure condition |
|---|---|---|---|
| G3h 373 holes | Use new cap removal to run no-backface cut; root-cause/fix the 373 interior holes found in hierarchy render; add legacy control | `nanite_cluster_gpu.rs`, `tessera.rs`, hierarchy example, new docs | holes gone or exact mechanism proven; legacy control still passes |
| G3i 1M drawn slice | With cap removed, render the modeled LOD0 7,923-cluster / 1,006,560-tri cut through GPU visbuf; report actual dispatch/coverage; update editor 2048 guard if possible | new example, optionally editor tessera_view guard, docs | actual >1M source drawn receipt, no fake arithmetic |
| G4e Resident sub-emitters | Make resident step accept sub-emitters; GPU spawn events deterministic, no full state rewrite, alive list updates; no full-state upload | `gpu_particles_advanced.rs`, new proof/docs | proof alive/live counts/tests; no claim of full C-02 |
| G4f Full-frame GPU timing | Fix `UnifiedEncoderTimestamps` Metal `Invalid GPU timestamps for geometry_shadows`, measure frame-level timings for particle path | `unified_pipeline.rs` timing code + new proof/docs | valid timestamp receipt; earlier encoder timing NOT_MEASURED resolved |
| G2d Gutter-safe atlas | Actual gutter repack for the 12-region trim atlas: required padding per mip; generate new spec/layout/artifacts and validate coverage+density | trim builder/new module + docs | output atlas with measurable gutter & sampling proof; no silent atlas destruction |

---

## Wave G outcome — G3h 373 holes — 2026-12-21

| Gap | Status | Measured result / evidence |
|---|---|---|
| G3h 373 holes | **Fixed: 373 → 0 holes; backface cone is NOT the cause.** | No-backface control actually dispatched on the G3f unlimited path: 5,466 items / 699,392 tris, raster [5466,1,1], 282,672 px from item ≥2048, 0 invalid work items; pixel-identical to backface-on (398,823 px, 373 holes, IoU 0.998971, depth p95 1.87e-5) → backface cone culling does not cause the holes. Hole-neighbour `work_item_indices`: 354/373 at cluster-boundary seams, 19 intra-cluster. Fix: `TesseraDagVisBufSelection::from_dag_selection_with_options` + `HighPrecision16B` + `GlobalGridSnap` 2^-12 m (step from 8.88 m max selected cluster span / 65535); shared boundary vertices now decode bit-identically → 399,234 px, **0 holes**, IoU **0.999980**, depth p95 **1.54e-5** (mean 6.2e-6, max 1.03e-3 vs 6.18e-4 before), same 1,460 / 186,706 selection. Hierarchical == flat GPU cull 50/50 sweep + primary both flag sets (1,460 / 5,466); overlap 0. Legacy control 399,228 px, 0 holes. 3 targeted tests pass. [README](tessera-holes-fix-v1/README.md) |

---

## Wave G outcome — G4f full-frame GPU timing — 2026-12-21 (PARTIAL, NOT CLOSED)

| Gap | Status | Measured result / evidence |
|---|---|---|
| G4f Full-frame GPU timing | **PARTIAL — empty-pass bug fixed; 100k receipt NOT_MEASURED** | Root cause of `Invalid GPU timestamps for geometry_shadows`: `UnifiedEncoderTimestamps` marker passes were empty compute passes; Metal drops encoders with no work → samples read 0. Fix: marker pipeline + one no-op `dispatch_workgroups(1,1,1)`, end marker uses `end_of_pass_write_index`, `write_timestamp`-in-pass mode for `TIMESTAMP_QUERY_INSIDE_PASSES` (false here), validation `begin!=0 && end>=begin` + up to 8 late re-resolves after queue completion, query-capacity guard, new frame fields (`timestamp_mode`, `query_capacity`, `queries_written`, `marker_dispatches`, `skipped_encoders`, `resolve_retries`). Valid 64×64/1,000-particle control: 11/11 checks, 119 on+119 off frames, 714/952 query slots + markers (capacity 10, skipped 0, retries 0), alive 900→0; `surface_overlay` p50 0.0875 ms / p95 0.6428 ms — but outliers (off geometry max 254 ms) and r=0.136 mean these are not trustworthy. 100k/192×192 still fails after the fix: `Invalid GPU timestamps for geometry_shadows: begin=4617154140958791 end=4617154140570333 ... 8 late re-resolve attempt(s) ... failed` (also deferred_lighting variants; known Metal bug, Mozilla 2088073). No valid timestamp receipt for the 100k path; G4f NOT closed. Tests: proof 11/11 at 64×64/1k; `cargo check -p foreplay-render --lib`; old indirect proof rebuilt. [README](continuum-gpu-timing-v1/README.md), [receipt](continuum-gpu-timing-v1/receipt.json), [attempts](continuum-gpu-timing-v1/attempts-100k.json) |

---

## Wave G outcome — G3i / G4e / G2d — 2026-12-21

| Gap | Status | Measured result / evidence |
|---|---|---|
| G3i 1M drawn slice | **Proof-level delivered: 1,006,560 tris through visbuf** | Rendered the LOD0 cut of validated DAG: 7,923 work items / 3,019,680 indices / **1,006,560 tris**; dispatch raster [7923,1,1], routing sw_clusters 7923, sw_triangles 1,006,560, culled 868,291, overflow 0; after applying G3h HighPrecision16B + global grid snap: covered 399,234/589,824 (67.6870%), **0 holes**, legacy IoU **0.999980**, depth p95 1.54e-5, all covered px owned by items ≥2048 (1,219 distinct owners); two readbacks bit-identical; 16 steady frames HAL delta 0; CPU submit p50 .61 ms/p95 1.30 ms (not GPU time); compressed 16,143,232 B (3.09x) vs 12,989,220 B before; editor guard per-device max, 5 editor tests. Still no main view/GPU hierarchical traversal/hw raster/perf. [README](tessera-million-draw-slice-v1/README.md) |
| G4e resident sub-emitters | **Resident sub-emitter path landed; 17/17 proof** | `step_resident` accepts sub_emitter: child pool extends active range once at seed, GPU 3-pass deterministic expansion in ascending parent-slot order, resets per-step counters, child cursor ring. 100k cap / 60k parents / 40k child pool / 120 steps: gen0=0, 40k ring children, 120,000 spawned (3 wraps), alive 60000→75993→40000; 6 gpu tests (incl. oracle parity + 6 death steps) pass; two fresh runs identical; seed state upload 1 / 6.4MB, 120 resident steps; post-seed allocation 0; 120 compaction dispatches, args consistent; no overflow; bad capacity rejected. Limits: ring-wrapping > child pool in one step undefined; no cascade; no pixel capture/timing; M5 only. [README](continuum-resident-subemitter-v1/README.md) |
| G2d Gutter-safe atlas | **Repacked atlas + 19/19 structural/footprint validation** | 12 regions, halo 128 px per side (mip6 2^(m+1)), atlas 4608×2304 @ 768 px/m = 6×3 m; content 4,718,592 px, padded 9,633,792 (90.74%), dead 9.26%; content gaps ≥256 px, edge 128; density 768 all, anisotropy 1, 100% ±5%; 336 edge cases, 451,920 boundary bilinear footprints, 0 violations/foreign; baseline zero-gutter same sweep 64,560/64,560 violations; images derived from own wrap/clamp halo, 5 channel hashes verified, reproduce identical. TrimSheetSpec validate OK; full-coverage intentionally Err due gutters; decoded ~106MB, RGBA8 4 channels ~162MB vs 72MB; CPU only, no GPU/GI/cook. [README](matsynth-trim-gutter-repack-v1/README.md) |

**Lead verification:** all artifact dirs exist. To rerun in this wave: nanite_compressed_visbuf tests have been revalidated earlier for cap; holes fix 3 targeted tests and million proof recorded by agents. Wave G still partial: full-frame GPU timing (G4f), actual eframe window, GPU hierarchy traversal/streaming/hw raster, sub-emitter cascade, etc.

---

## Wave H — GPU hierarchy / streaming / hardware-queue / timing retry

| Gap | Work package | Agent scope | Closure condition |
|---|---|---|---|
| G3j HW queue consumer | Consume `hw_cluster_queue`/`hw_indirect_args` for mode=2 near/large triangles; prove covered pixels vs a known workload. | `nanite_compressed_visbuf.rs`, new proof/docs | real hardware pass/dispatch with measured coverage; or exact blocker |
| G3k Page streaming | First real virtual-stream page residency step: page payload, evict/load one page, visible reference. | `nanite_virtual_stream.rs`, page table code, new proof/docs | measured page reload/evict proof; no fake integer-only streaming |
| G3l GPU hierarchy traversal | Move the top-down hierarchy selection onto GPU compute (or first real kernel) from the validated DAG; compare selected set to CPU oracle. | `nanite_cluster_gpu.rs`, new GPU kernel/test/docs; do not rewrite `nanite_compressed_visbuf.rs` | actual GPU dispatch receipt and set equality, or blocker |
| G4g Timing retry | Try persistent shared timestamp-query sets (disjoint per-frame ranges), queue completion resolve, Metal working path for 100k. | `unified_pipeline.rs` timing code + proof/docs | valid 100k timing or exact proven limit; no invented numbers |
| G4h Sub-emitter cascade | Allow sub-emitter children to themselves emit (cascade), deterministic, capacity bounded, no full-state upload. | `gpu_particles_advanced.rs`, new proof/docs | measured 2+ generation cascade + tests; no recursion blowup |
| G5c Ledger refresh 2 | Reconcile ledger with Wave-F/G evidence (holes fixed, 1M, gutter, subemitter, timing partial, etc.) | `docs/ports/convergence/rea/**`, validator only | updated validator/self-tests, claims/unknowns truthfully changed |
| G3m Perf comparison | Measure visbuf vs legacy frame/submit cost for 1M LOD0 slice and editor view, with explicit GPU timing method/limits. | new example/test/docs; no core timing code if H3 retry owns | reproducible timing table; no claim if unreliable |

---

## Wave H outcome — G3l GPU hierarchy traversal — 2026-12-22

| Gap | Status | Measured result / evidence |
|---|---|---|
| G3l GPU hierarchy traversal | **Delivered: first GPU compute top-down DAG traversal — 50/50 sweep set equality** | `NaniteClusterHierarchyCullerGpu` + WGSL `cs_hierarchy_cull_clusters`: topology-only upload (parent/child adjacency + roots seed; no selected ids), 4 level-synchronous compute dispatches/cull (LOD3→0), 329 workgroups/cull, 13 buffers / 3,003,812 B. 1,006,560-tri DAG (20,971 nodes): 50/50 views GPU set == CPU oracle == flat GPU cull; record fields/draw args/level stats 50/50; deterministic repeat hash 50/50, sweep hash `0d3d3ad661c1ec44`. G3e primary view reproduced (1,460 clusters / 186,706 tris, 12,983 visited). CPU oracle scale bug fixed (`self_error * max_scale`), covered by new multi-instance test. Limits: static per-level grid (no indirect dispatch), readback to verify, no Hi-Z, standalone culler not main-view wired, no GPU timing. [README](tessera-gpu-hierarchy-v1/README.md), [receipt](tessera-gpu-hierarchy-v1/receipt.json) |

---

## Wave H outcome — hardware queue / streaming / timing retry / cascade / perf / ledger

| Gap | Status | Measured result / evidence |
|---|---|---|
| G3j HW queue consumer | **First real consumer delivered (compute fallback, not RenderPass)** | New indirect compute pass `cs_compressed_hw_queue_fallback` consumes mode-2 clusters via GPU-derived indirect args. Synthetic 256×192: routing sw1/hw2, hw tris 3, args [384,2,0,0], dispatch [2,1,1], 26,190 hw pixels; covered 870→27,060 (55.05%), 31.1×; persistent==execute; vs software-split control IoU 0.999778, depth mean 5e-6; 6 nanite tests. NO hardware graphics pass/vertex pulling; 6 px boundary diff; large-only synthetic; 196-cluster limb view not rerun. [README](tessera-hwqueue-consumer-v1/README.md) |
| G3k Page streaming | **Real page payload/residency/evict/reload slice delivered** | New `nanite_cluster_pages.rs`: 64-byte TSPG header, FNV hash, parsed page, page table, HostPageResidency state, file/memory sources, upload builder. 6,016-tri sphere→114 clusters/12 pages/95,664 B; reference coverage 65,244/230,400 (28.318%). Evict page8 owns 17,473 px → 65,244→47,771; reload snapshot bit-identical to reference. Tight 2-slot budget: 12 faults/10 evictions, resident [10,11], covered 28,578. Tests 8+7; real disk reads. Still host-driven faults, synchronous I/O, full resident-pool rebuild per snapshot, no GPU page-fault feedback, no steady-state stream. [README](tessera-page-streaming-v1/README.md) |
| G4g timing retry | **NOT_MEASURED — persistent pool tried, Metal inversion persists** | Added persistent 1280-slot query pool, disjoint per-frame ranges, resolve only after `on_submitted_work_done`, double bitwise-equal resolve, monotonic chain. 100k/192px 3 rounds: 15/18 checks, structural checks pass but correlation r=-0.000039 and p95 spread 3.52; hard inversions (begin>end) survive 8 retries. Valid pool proves queries written yet values wrong; no valid 100k p50/p95 claim. 64×64/1k control also fails correlation. Driver-level fix / native command-buffer timestamps / alternate backend needed. [README](continuum-gpu-timing-v2/README.md) |
| G4h Sub-emitter cascade | **2-generation cascade landed** | `SubEmitterConfig::max_generation` (default 1 legacy; 2 = gen0→1→2), generation in state_meta high bits, event snapshot before consume, per-step child budget + overflow. 11 gpu tests pass; 100k proof 17/17: 5k parents +95k ring, 100k children (20k gen1+80k gen2), gen0/1/2 coexist, overflow 0, peak 5000/step, 70 steps, deterministic two-run, post-seed 0 uploads/allocs. Unit test + proof. Limits: no unified pixel capture/GPU timing, single backend, stateless same-step atomic ordering remains nondeterministic with multiple events. [README](continuum-subemitter-cascade-v1/README.md) |
| G5c ledger refresh 2 | **Refreshed to Wave G snapshot** | 76 claims (15 open/26 partial/2 unknown/20 superseded/13 verified/0 closed), 158 sources, 15 unknowns, 6 owners, 31 gates (28 pass/2 skipped-unavailable/1 not-run), pin 8b65c85. Validator OK +16 tests; gate wrapper deterministic `gpu_checks_executed=false`; 13 verified all proof-scoped; no row closed. [README](../ports/convergence/rea/README.md) |
| G3m perf comparison | **Benchmark-level timing table delivered; load-contended** | 1024×576 same camera, 7,923 items/1,006,560 tris. CPU encode+submit median/p95: visbuf .688/21.708 ms vs legacy 50.715/209.147 ms (73.7×); sync frame wall 7.518/59.260 vs 82.283/218.470 ms (10.9×); pipelined 15.647 vs 89.529 ms/frame (5.72×). GPU timestamp probe (validation qualified) visbuf .669/6.035 ms vs legacy 61.903/122.321; host load 100–122, tails contaminated; no app presentation/editor view. Parity exact as G3i. [README](tessera-perf-comparison-v1/README.md) |

**Lead verification:** artifact dirs present. Then run targeted tests for new code below. Wave H leaves: hardware RenderPass/vertex pulling (compute fallback only), GPU page-fault feedback/async streaming, GPU hierarchy indirect dispatch/main-view integration, Metal timestamp driver problem, cascade pixel integration. Goal not complete.

---

## Wave I — connect the pieces, evidence and artifacts

| Gap | Work package | Agent scope | Closure condition |
|---|---|---|---|
| G3n GPU-driven selection → visbuf | Consume GPU hierarchy cull's visible selection directly to produce visbuf work items (no CPU selection readback for the cut); proof 50-view sweep/1M view. | `nanite_cluster_gpu.rs`, `nanite_compressed_visbuf.rs`, new example/docs | actual GPU selected→visbuf path with zero CPU selection; compare to CPU oracle; or exact blocker |
| G3o Actual eframe window capture | Try launching the real editor window with same-device host and capture zero-copy presented view; if headless env blocks, prove exact. | editor main/example/docs only | real window screenshot/receipt or honest environmental blocker |
| G4i Continuum 100k production runtime | Scale `PlayerRuntime` `ContinuumParticleProducer` path to 100k capacity; capture; measure state/alloc/perf honestly. | `continuum_producer.rs`/runtime/new proof/docs | 100k runtime proof with per-step no upload; p95 timing caveat; no full C-02 unless all gates |
| G4j Five canonical effects | Render all 5 `ContinuumRecipe` canonical effects (rain/splash/ember/waterfall/pollen) through one runtime path; distinct images/hashes, data-only difference. | new proof/docs; reuse current producer/runtime | 5 distinct pixel receipts, no code changes needed for effect; gaps recorded |
| P-08 Scorecard rows | Add verifier scorecard rows for Tessera/Continuum/MatSynth claims with receipt/verdict/limits fields; run tests. | `foreplay-verifier` scorecard + new tests/docs | actual scorecard rows persisted/checked, no vacuous pass |
| P-03 Cook artifact seed | Immutable cooked artifact manifest for Continuum/Tessera recipes: format version, source digest, compiler version, settings hash, payload hash; content address. | `foreplay-export`/new module + CLI/docs | reproducible cooked artifact/cache test; old revision retained on failure if feasible |

---

## Wave I outcome — G4j five canonical effects — 2026-12-22

| Gap | Status | Measured result / evidence |
|---|---|---|
| G4j Five canonical effects | **Delivered: all five canonical `ContinuumRecipe` effects rendered through the production runtime path** | New `continuum_five_effects_proof` only (no runtime/producer/renderer edit): rain/splash/ember/waterfall/pollen at authored 4096/512/160/2048/1024 particles, 192×192, 12×1/60 s resident steps. Each effect: distinct seed uploads once → 11 steady frames zero state upload / zero GPU alloc / zero counter reset; strict byte-identical replay; aligned off→on changed px rain 6,170, splash 36,864, ember 34,995, waterfall 36,295, pollen 11,801 of 36,864. Five distinct framed on HDR/RGBA8 hashes and five distinct shared-camera on hashes; shared camera off frames identical. Two generic data edits (color ×2.5, seed+1) change pixels for all five. 70/70 checks; 4 binary tests; producer 6; IR 7. Limits: billboard radius floor 0.18 makes splash/waterfall saturate; curl/bounce/water/SDF forces unconsumed; proof-local framing; 12-step window; no 100k/timing. [README](continuum-five-effects-v1/README.md), [receipt](continuum-five-effects-v1/receipt.json) |

---

## Wave I outcome — GPU-driven visbuf, 100k runtime, scorecard, cook, window

| Gap | Status | Measured result / evidence |
|---|---|---|
| G3n GPU-driven selection → visbuf | **Delivered: GPU hierarchy selection drives visbuf work list on GPU, no CPU-selected ids** | New `cs_hierarchy_selection_to_visbuf_work_items` reads visible_draws + selected count, writes work items and a GPU indirect dispatch block; `HardwareCompressedVisBufRenderer::new_gpu_driven` uses `dispatch_workgroups_indirect` for SW raster. 1M DAG identity pool: 20,971 headers / 45,884,176 B (3.085× vs 141,563,400 B). Per frame at G3n time: 10 compute dispatches (4 cull +1 produce +1 clear +1 indirect raster +1 finalize +1 indirect HW fallback +1 shade); after G3r adds 3 prepare dispatches = **13/frame** (T-01 audit correction); host writes 2,744 B. Primary view 18: selected/produced 4,096 / 519,658 tris, raster args [4096,1,1], covered 114,396/589,824 (19.3949%), depth/rgba8/resolved-identity mismatches 0 vs CPU-bridge oracle; 50-view sweep produced work items == records slot-for-slot, hash 0d3d3ad661c1ec44; 3 extra full-frame views 0 mismatches; 3+16 steady frames HAL delta 0; CPU submit median .9985/p95 3.2176 ms (wall). Atomic order side counters differ slightly; resolved identity/depth/rgba8 exact. Tests 7+3+10 pass. Limits: produce grid static, no Hi-Z/main-view, no GPU frame timing. [README](tessera-gpu-driven-visbuf-v1/README.md) |
| G3o Actual eframe window capture | **BLOCKED by locked macOS console — real window opened, same-device path installed, no presented frame** | `foreplay-editor --gui` opened 2880×1732 window with WgpuSetup::Existing (instance/device/queue same, host install ok); app-side Tessera path ran `zero_copy_present_frames=479`/builds=1 on 480 UI passes, `surface acquire` returned Occluded 479/479. OS `screencapture` is all black (0 nonblack px), eframe screenshot event never arrives; minimal default eframe probe reproduces Occluded. `CGSSessionScreenIsLocked=1`. `g3o_actual_eframe_window_opened=true`, `g3o_actual_eframe_window_zero_copy_verified=false`, `t01_closed=false`. Needs screen unlocked; rerun same env command. [README](tessera-eframe-window-v1/README.md) |
| G4i Continuum 100k production runtime | **PASS 19/19 at 100,000 particles on the real PlayerRuntime path** | Real runtime→producer→unified→cached runner: 100,000 slots, 24 enabled steps, 192×192, IR recipe ember_runtime_100k. Seed 1 upload 6.4MB + trail 1 + reset 1; 23 post-seed frames zero state/trail uploads/resets/allocs. Alive 100,000→97,547(step8)→85,049(step12)→47,420(step24), equals seed-lifetime predicate all 24. Indirect args and 72 compaction dispatches, zero CPU arg uploads; 4 draw calls on vs 2 off; 24 distinct HDR hashes; off→on 19,842/36,864 px (53.82%) changed; replay exact. Harness CPU wall p50 140.7 ms/p95 242 ms (dev, loaded, incl readback; not GPU timing). `render_radius_scale` setter non-IR. [README](continuum-100k-runtime-v1/README.md) |
| G4j Five canonical effects | **Delivered: all 5 rendered via runtime, 70/70 checks** | rain/splash/ember/waterfall/pollen, authored counts, 192×192 12 steps. All five distinct on hashes, zero state upload after seed, 12 distinct HDR hashes, replay exact; off→on rain 6,170 / splash 36,864 / ember 34,995 / waterfall 36,295 / pollen 11,801 of 36,864 px. Shared-camera matrix has distinct on hashes for all five; generic color×2.5 and seed+1 edits change pixels for all five. Billboard radius floor 0.18 saturates splash/waterfall; only gravity+drag consumed. [README](continuum-five-effects-v1/README.md) |
| P-08 Scorecard rows | **14 verifier rows persisted with fail-closed receipt checks** | 8 PASS / 1 FAIL / 5 NOT_MEASURED; `all_pass=false`. Tessera T-A capture/hierarchy PASS, T-01 closure & perf NOT_MEASURED; Continuum 100k indirect/production/subemitter PASS, C-02 closure & GPU timing100k NOT_MEASURED; MatSynth area-weighted normal PASS, UV-uniform normal FAIL, mip-tail proof PASS, engine proof PASS, T3 dense truth NOT_MEASURED. Each row pins receipt id/path/sha, metric literals verified verbatim, missing/malformed/hash mismatch forces FAIL. 4 new tests; original scorecard timing test failed pre-existing debug threshold. [README](continuum-scorecard-v1/README.md) |
| P-03 Cook artifact seed | **Immutable content-addressed cook manifest/cache delivered** | `cook_artifact` in foreplay-export: schema v1, source/settings/payload digests, compiler id/version, content address recomputed on load; blobs+manifests+last-good refs; atomic publish, failure/tamper leaves previous pointer. 19 tests pass; canonical rain address e678dd4a… and Tessera beech c476f59d…; source/compiler/settings change invalidates; CLI canonical/cook/show/last-good works. JSON canonicalizer only, not GPU-ready bits; no editor/catalog/runtime wiring. [README](continuum-cook-artifact-v1/README.md) |

**Lead verification:** all dirs present. Rerun tests below. Remaining after I: actual window blocked on screen lock; 100k GPU timing still not valid; renderer still compute fallback not RenderPass; GPU page faults host-driven; main-view hookup for GPU-driven path; cook runtime consumers; rest of T/C/P ledger.

---

## Wave J — close the remaining runtime loops

| Gap | Work package | Agent scope | Closure condition |
|---|---|---|---|
| G3p Hardware RenderPass | Replace compute fallback for mode-2 triangles with real graphics RenderPass / vertex pulling, same pixels as control. | `nanite_compressed_visbuf.rs`, new example/docs | real RenderPass dispatch and coverage/depth agreement; existing tests pass |
| G3q GPU page-fault feedback | Wire GPU culler/page-miss queue to host page streaming so faults come from GPU, batch load/reload, visible next frames. | `nanite_cluster_pages.rs`, `nanite_virtual_stream.rs`, new example/docs | GPU-originated fault → load → visible proof; host-driven requests not sole trigger |
| G3r Hierarchy indirect dispatch + Hi-Z | Replace static per-level grids with indirect dispatch, add Hi-Z occlusion rejection optional; compare results. | `nanite_cluster_gpu.rs`, new example/docs | actual indirect dispatch counts and oracle equality; Hi-Z measured if done |
| G3s GPU-driven main view | Wire GPU-driven hierarchical visbuf into a real editor view (or new view mode) with 1M/mesh scene, capture; no CPU selection. | editor tessera view/proof/docs; no visbuf core edits if avoidable | window/headless view frame through GPU-driven path + oracle; limits explicit |
| G4i GPU timing native | Try native Metal command-buffer timestamps / alternate backend cross-check to escape broken wgpu timestamps; 100k p50/p95 or exact block. | new timing backend/proof/docs only if possible; no core timing code rewrite | valid trusted 100k timing or evidence why no path on host |
| G5d Ledger refresh 3 | Reconcile Wave-H/I evidence (GPU-driven visbuf, 100k runtime, five effects, scorecard, cook, window block) | docs/ports/convergence/rea/** + validator | updated ledger+validator pass; truthfully advanced claims |

---

## Wave J outcome — RenderPass, GPU page-fault loop, indirect hierarchy, live view, native timing

| Gap | Status | Measured result / evidence |
|---|---|---|
| G3p Hardware RenderPass | **Delivered: opt-in real RenderPass + draw_indirect + vertex pulling** | `HwQueueConsumerMode::{ComputeFallback,RenderPass}`; graphics pass has zero vertex buffers, vertex shader pulls from work/header/vertex/index/instance storage, `draw_indirect` from GPU-built args, 3 R32Uint attachments + Depth32Float, merge compute. 256×192 M5: renderpass vs compute fallback **IoU 1.0**, 27,060 px, payload/work-item/colour exact, depth mean 3.3e-7; vs software-split IoU .999778, depth mean 5.2e-6. 8 nanite tests pass; pipeline creation delta 1 RP; 10-warmup steady HAL delta 0; validation clean. Default constructors remain ComputeFallback; not wired to main view; single synthetic scene. [README](tessera-hw-render-pass-v1/README.md) |
| G3q GPU page-fault feedback | **Delivered: first GPU-originated page-miss loop** | `cs_page_miss_requests` reads hierarchy visible draws + selected count + cluster→page map + residency bitset and atomically appends deduped miss page IDs; host never writes page IDs (only bitset/uniform/counter reset). 114-cluster DAG selects 40/5,120 tris, 15 pages/243,552 B, 11-page working set, 11 slots, 2-page bootstrap. Frame0 GPU list 9 pages → covered 44,302/65,244, missing 20,942; by frame5 request [] and bit-identical reference (65,244). Evict page 5 → GPU request exactly [5] → reload 17,040 B → frame7 identical. All-resident bitset→0 requests; zero bitset→11 == selected pages. 10 tests pass. Host synchronous I/O, fresh renderer per snapshot, culler not residency-filtered. [README](tessera-gpu-page-feedback-v1/README.md) |
| G3r Hierarchy indirect dispatch | **Delivered: indirect dispatch; Hi-Z not done** | 4 cull dispatches now `dispatch_workgroups_indirect`; 3 1×1 prepare dispatches per cull (`4→7` dispatches). Static grid 329 → **68–242 workgroups/cull** (mean 102.36) over 50 views, 68.89% fewer; 50/50 selection equality with CPU/flat, same hash 0d3d3ad661c1ec44; primary view 18 hash/set unchanged; +48 B buffer; +1 compute dispatch set per cull. Tests 3 + oracle. Hi-Z not added; no GPU timing. [README](tessera-gpu-hierarchy-indirect-v1/README.md) |
| G3s GPU-driven main view | **Delivered: new editor ViewMode3D::TesseraVisBufGpuDriven** | View builds real DAG from viewport draw mesh, runs GPU hierarchy cull → visbuf work items → `new_gpu_driven` renderer in one encoder. 1440×900 UI / 512×300 view, 6 frames: 168 tris→5 clusters/2 LOD, 4 selected/168 tris produced, raster args [4,1,1], 8 compute dispatches/frame, oracle mismatches 0 (depth/rgba8/identity), identity hash 091950b8…, legacy IoU **0.999841**, depth p95 4.232e-6; steady HAL delta 0; 4 new + 5 old tessera tests plus viewport test pass. One DAG mesh per view (multi-mesh fails closed), CPU presentation copy, static grids, no Hi-Z/streaming/GPU timing; `t01_closed=false`. [README](tessera-gpu-driven-mainview-v1/README.md) |
| G4i-native GPU timing | **Delivered: native Metal command-buffer timestamps, valid 100k timing** | Objective-C interposition on MTLCommandQueue commandBuffer captures `GPUStartTime/GPUEndTime` at completion; no wgpu query path. 100k/192px 3×119 on-frames, 16/16 checks: all CB status4 end>start; alive vs overlay r=.9666; p95 stable across rounds (spread1.03). surface_overlay busy p50 1.462/p95 2.690 ms; pass-only 1.423/2.649; particle_step 1.071/1.147; geometry .246/.293; deferred .129/.142; tonemap .060/.062; total on-frame busy p50 2.983/p95 4.247 vs off .419/.476. Ladder overlay p50 1k/10k/100k .0915/.3114/2.5657. Native hook is macOS-specific; alternate backend unavailable (only Metal compiled). [README](continuum-gpu-timing-native-v1/README.md) |
| G5d Ledger refresh 3 | **Refreshed to pin 4f881f9a (Wave-I snapshot)** | 93 claims (14 open/30 partial/2 unknown/28 superseded/19 verified/0 closed), 252 sources, 16 unknowns (10 open/3 blocked/3 resolved), 6 owners, 44 gates (39 pass/1 fail/3 skipped-unavailable/1 not-run). Validator OK +16 self-tests; gate wrapper pass `gpu_checks_executed=false`, 27 GPU-pass records, 19 verified; no claim closed. [README](../ports/convergence/rea/README.md) |

**Lead verification:** artifacts present; rerun selected tests below. Remaining after J: locked-console actual window present; Hi-Z, offline main-view presentation, multi-mesh DAG, GPU page allocator, 60Hz full-frame gate, cascade in unified pixel capture, broader T/C/P rows and actual CI. Goal active.

---

## Wave K — final gate closures (Hi-Z, 1M view, C-02)

| Gap | Work package | Agent scope | Closure condition |
|---|---|---|---|
| G3t Hi-Z occlusion | Add conservative Hi-Z/depth-pyramid rejection to hierarchy culler with oracle and measured work reduction; don't break selection. | `nanite_cluster_gpu.rs`, new proof/docs | Hi-Z accepted flag & measured rejection/correctness, or honest no-go |
| G3u 1M GPU-driven view | Extend GPU-driven editor view or a real editor-level capture to a 1M-triangle DAG scene: same GPU cull→produce→visbuf path, capture & oracle. | editor GPU-driven view + example/docs; avoid other's files | 1M frame in view path with metrics; or exact blocker |
| G3v RenderPass in editor view | Enable opt-in hardware RenderPass consumer in the real TesseraVisBuf editor view path (default optional) and verify screenshots/tests. | editor tessera_view/viewport + proof/docs | RenderPass mode used by view and passes oracle; steady allocs |
| G4k C-02 closure dossier | Evaluate all C-02 gates against existing 100k runtime + native timing + no-alloc evidence; run any missing check; mark closed only if all pass. | new verifier/docs/script, small additive if needed | verdict with evidence per gate; no overclaim |
| G4l Cascade unified pixels | Show cascade-generated gen2 particles in a unified renderer capture with off/on and pixel diff; no invisible-only proof. | new proof/docs; minimal runtime if needed | pixel receipt proves gen2 visible, tags & counts |

---

## Wave K outcome — Hi-Z, 1M view, RenderPass view, C-02 dossier, cascade pixels

| Gap | Status | Measured result / evidence |
|---|---|---|
| G3t Hi-Z occlusion | **Delivered in hierarchy culler; standalone, no view wiring** | Conservative projected-AABB Hi-Z with R32Float pyramid, 11 mips (1024×512→1), 15 buffers/3,003,968 B (+108 B), `encode_cull_with_hiz`; 13/13 synthetic occluder cases on 1M DAG: selected 36,226→16,818 (−53.57%), tris 4,632,999→2,150,522, visited −36.37%, workgroups 2,965→1,899 (−35.95%); full-screen occluder →0 selected; CPU Hi-Z mirror equality; subset of no-HiZ; independent no-false-cull scan of 19,386 omitted clusters →0 (1,995 conservative kept). 4 hierarchy tests pass; 50-view no-HiZ sweep unchanged. Depth is known occluder raster (not previous-frame); no VisBuf/main wiring; 7 dispatches/cull. [README](tessera-gpu-hierarchy-hiz-v1/README.md) |
| G3u 1M GPU-driven view | **Delivered: 1,006,560-tri scene through real editor GPU-driven view path** | 1M displaced sphere → 20,971-cluster DAG (7,923 LOD0), 45.9 MB identity pool. GPU selected 3,787 clusters / 480,086 tris (LOD [2197,227,77,1286]); produced 3,787 slot-for-slot, 0 overflow; raster indirect [3787,1,1]; 4 indirect cull (201 wg vs static 329) + 3 prepare + produce 328 wg + clear/raster/finalize/HW fallback/shade = **13 compute dispatch/frame** (receipt reported 10, omitting prepare; T-01 audit correction). Oracle 0/0/0 depth/rgba8/identity mismatches; 31,027 px covered (20.1999%); legacy IoU .999968, depth p95 1.192e-7; steady HAL delta 0; release host median1.206/p95 4.316 ms; tests 5+1 ignored 1M passed. LIMIT: 1M item injected after UI prime; no persistent scene node (scene tick would drop), first 1M frame 5.18 s, one shared DAG, headless UI, CPU present, static produce grid, t01_closed=false. [README](tessera-gpu-driven-mainview-1m-v1/README.md) |
| G3v RenderPass in editor view | **Delivered: opt-in RenderPass consumer in real ViewMode3D::TesseraVisBuf** | `TesseraVisBufViewState::enable_hw_render_pass` / env `FOREPLAY_TESSERA_HW_RENDER_PASS=1`; default unchanged ComputeFallback. Headless full-editor UI 512×300/1440×900: gate sphere no hw clusters bit-identical fallback (IoU1.0); mode2 ground plane 1 hw cluster/2 tris, RenderPass pixels_written 67,227, indirect [384,1]; fallback 67,228; RP vs fallback IoU .999989, depth mean 5e-8, common payload/work-item/rgba equal; RP vs legacy .999892; validation clean, 3+16 steady HAL delta 0 consumer both scenes. 17 editor tests pass (4 new). Limits: headless, small synthetic, mode2 boundary 1px diff, CPU presentation excluded, no GPU timing. [README](tessera-main-view-renderpass-v1/README.md) |
| G4k C-02 closure dossier | **NOT CLOSED: 3 PASS / 4 PARTIAL / 0 FAIL / 0 NOT_MEASURED** | Gates: G1 production scene path PARTIAL (real offscreen PlayerRuntime only; attach proof API, no windowed editor 100k); G2 100k 60Hz PARTIAL (100k 24 steps dt1/60 but harness wall p50 140.7/p95 242ms includes pixel readback + 19.2MB seed clone); G3 p95 GPU sim <2ms PARTIAL (native timing particle_step p95 1.147 but series 90k alive, trail2/ribbon1/seed20261221, not production recipe 100k/trail8/sections6); G4 zero map/readback PARTIAL (frame path 0, harness verification 24; default BlockingCapture readback); G5 zero per-frame creation PASS; G6 visible pixels PASS; G7 hardware native PASS. Need exact-production timed path and windowed zero-copy readback check. [README](continuum-c02-closure-v1/README.md) |
| G4l Cascade unified pixels | **Delivered: cascade gen2 visibly changes pixels; 19/19 checks** | Tiny IR recipe (6 parents, child pool 48, max_generation2, spawn2); 24 enabled steps via PlayerRuntime unify at 256×256. At step10 cascade [gen0=1,gen1=8,gen2=4] vs max_generation1 [1,8,0]: 481/65536 px changed (0.734%), max Δ1.699; step23 [0,0,4] vs off: 1,426/65536 changed (2.176%), max Δ3.398; max_gen1 at step23 equals off. 18 queued events, 36 children, cursor36, overflow0; GPU gen counts == CPU oracle all 24; seed once 3456B, steps2-24 zero state uploads/trail/reset; 72 compaction dispatches; replay exact. 7 producer tests pass. Limits: small attribution, no GPU timing, debug readback harness only, trail off, gravity+drag only. [README](continuum-cascade-unified-pixels-v1/README.md) |

**Lead verification:** artifacts present; targeted tests below. C-02 remains open; T-01 still needs persistent scene/mesh, windowed present and production-path timing. Goal active.

---

## Wave L — close the C-02 evidence gap and 1M live-scene gap

| Gap | Work package | Agent scope | Closure condition |
|---|---|---|---|
| G4m C-02 exact-production timing | Measure the actual production 100k recipe (100k alive, trail8, sections6, seed1337) with native Metal timing; compare to C-02 p95 <2ms and 60Hz gates. | native timing proof + docs | valid exact-recipe p50/p95 and per-gate result; update C-02 dossier if justified |
| G4n C-02 readback-free frame path | Remove per-capture BlockingCapture from 100k runtime proof path: render to same-device/GPU texture; verification readback only outside timed; measure zero map/readback in frame path. | runtime/unified proof + docs | 100k 24-frame loop with readback-free frames; visible/hash evidence; update G4 gate |
| G3w Persistent 1M scene object | Make 1M displaced sphere a real persistent scene/draw item that survives editor scene sync/tick, not injection after prime; capture normal viewport path. | editor/IR scene integration + example/docs | 1M view from persistent scene object, no injection workaround; capture/tests |
| G3x Hi-Z bound to view | Bind conservative Hi-Z depth pyramid into GPU-driven editor view / visbuf path (previous-frame depth or analogous) and prove selected reduction/correctness. | editor GPU-driven view + nanite if needed + example/docs | view uses Hi-Z with oracle/no-false-cull; or exact blocker |

---

## Wave L outcome

| Gap | Status | Measured result / evidence |
|---|---|---|
| G3x Hi-Z bound to view | **Delivered: opt-in conservative Hi-Z in the real GPU-driven editor view** | `TesseraGpuDrivenViewState::enable_hiz_occlusion` (+ env `FOREPLAY_TESSERA_GPU_DRIVEN_HIZ=1`, default off). Previous-frame compressed-VisBuf depth output (reverse-Z) → standard depth via an `R32Float` upload + full-screen frag-depth `Depth32Float` pass → `NaniteHiZPyramid` (512×300 → 512×256, 10 mips) → `NaniteClusterHierarchyCullerGpu::encode_cull_with_hiz` in the same encoder. Reuse only when current `view_proj` is bitwise-equal to the depth's source `view_proj`; a camera change runs 1 plain frame + recapture; no temporal reprojection claimed. Headless editor UI 1440×900 / 512×300, Apple M5 Metal, 1M displaced sphere ×2 (front occluder 20 m closer): selected **5,012→2,282 clusters (−54.47%)**, 640,673→291,865 tris (−54.44%), visited 23,213→15,695 (−32.39%), cull wg 364→246, `hiz_tested 15,173 / hiz_culled 5,998 / skipped 0`. Subset true; depth / rgba8 / resolved-identity mismatches **0 / 0 / 0** over 77,263 px; GPU Hi-Z == CPU mirror (keys + level stats); independent scan of 2,730 omitted clusters / 1,046,424 vertices → **0 false culls** (58 conservative kept); steady 16-frame Hi-Z window HAL delta 0, depth captures 0; capture 2.08 ms once; 44 validation scopes clean. Limits: CPU depth readback on enable/camera change; bitwise static-view reuse only; unchanged G3t API creates a temp bind group per call; headless synthetic two-instance scene; host wall only (no GPU timing); `t01_closed=false`. [README](tessera-gpu-driven-view-hiz-v1/README.md) |
| G3w Persistent 1M scene object | **Delivered: persistent 1M `IrScene` node through normal sync/tick; no draw-item injection** | New `polyamour_primitive = "tessera_displaced_sphere"` + `tessera_displaced_sphere_stacks/slices/radius`; `tessera_gpu_driven_1m_scene_node` inserted via `EditorCommand::InsertNode` before UI frame 0; `resolve_node_tri_mesh` regenerates the 1,006,560-tri displaced sphere on every `sync_scene_into_reusable_input`. 309 B `.fscn` carries params only (0 mesh arrays; 505,421 verts / 3,019,680 u32 indices generated at sync). 1440×900 UI / 512×300, Apple M5: 6 normal UI frames with 5 real ticks + 1 forced-resync frame (wipe draw items + select node + tick) → draw item 1 every frame, signature changed every tick, **1 persistent view build**, 7 UI frames (26 with steady). DAG 20,971 clusters / 4 LOD; selected/produced 3,787 / 480,086 tris (LOD [2197,227,77,1286]); raster [3787,1,1]; 4 cull disp 201 wg + 3 prepare + produce 328 = **13 compute disp/frame** (receipt reported 10, T-01 audit correction); oracle 31,027/31,027 px, 0/0/0 mismatches, identity hash c89e5f44…; legacy IoU .999968; steady HAL delta 0; 25 validation scopes clean. Tests: new cheap roundtrip + 40×48 tick/sync test 2 passed, new ignored 1M sync test passed, `tessera_gpu_driven` 9 passed/2 ignored, tessera_view 7 passed. Limits: first 1M frame 13.56 s loaded host (G3u 5.18 s), per-tick 1M mesh regeneration, no dedicated UI preset, one shared DAG, headless UI/CPU present, Hi-Z opt-in off, t01_closed=false. [README](tessera-gpu-driven-mainview-1m-scene-v1/README.md) |

---

## Wave L outcome — C-02 exact timing & readback-free frame path

| Gap | Status | Measured result / evidence |
|---|---|---|
| G4m C-02 exact-production timing | **Measured; C-02 G3 now FAIL, not closed** | Exact recipe verified (100,000 alive, trail8, sections6, seed1337, recipe sha8e8b1c6e…, radius_scale .16, PlayerRuntime path), 3 fresh rounds ×24 steps=72 frames, 20/20 checks, alive 100k→47,420 matches predicate, final HDR matches 100k runtime. Native Metal timings: particle_step p50 3.159/p95 **3.592** ms (>2ms 1.80×); steady p95 3.411; surface_overlay p50 6.543/p95 7.629; sim+draw p95 11.221; total GPU busy union p50 11.059/p95 **12.493** (max15.342 <16.67ms). BlockingCapture render wall p50 247.1/p95 586.1 ms, so no 60Hz presented frame. Stage bundles overlap on 6/72 frames—do not sum. The prior 1.147ms series was 90k/trail2/section1 and does not transfer. [README](continuum-c02-exact-timing-v1/README.md) |
| G4n C-02 readback-free frame path | **Delivered at proof level; content-parity gaps** | `PlayerRuntime::render_offscreen_unified_zero_copy` + GPU-only particle/ribbon overlay onto u_final_hdr; 100k/192×192/24 steps, 29 timed zero-copy frames (3 off+24 on+2 off-again): blocking map batches delta 0, mapped-buffer delta 0, empty hdr/rgba/depth vectors; 6 verification maps (4 bridge readback_rgba8 +2 compaction) all after timed window; alive 100k→47,420, args consistent, 0 allocs, pipelines6/7/12; deterministic off/step1/step24/off-again hashes; off→on 19,612/36,864 px (53.20%) changed. 20/20 proof. BUT zero-copy skips blocking-only stages (SSGI/SSR/SSS/fog/TAA/decals/.gdshader/transparent/grooms/rays overlay), so its HDR differs from BlockingCapture (7f81… vs 65608…). No windowed present/60Hz/GPU timing. [README](continuum-c02-readback-free-v1/README.md) |

**Lead verification:** artifacts present. C-02 verdict remains NOT CLOSED; exact-recipe `particle_step` p95 3.592 ms fails the <2 ms gate; readback-free path exists but is feature-incomplete vs BlockingCapture. C02 dossier v1 still reflects pre-Wave-L snapshot (G3 PARTIAL); do not quote it as current.

---

## Wave M — push C-02 performance and close the evidence gap

| Gap | Work package | Agent scope | Closure condition |
|---|---|---|---|
| G4o C-02 particle-step optimization | Optimize the exact 100k/trail8/sections6 native particle_step p95 below 2 ms, preserving outputs/determinism. | gpu_particles_advanced.rs/unified if needed + timing proof/docs | exact-recipe p95<2ms or profiling identifies blocker |
| G4p Continuum scene node | Persistent scene node/cook-backed producer replaces proof-only attach API for the 100k recipe. | IR/editor/player scene integration + docs | scene-defined effect active in PlayerRuntime path, capture/tests |
| G3y T-01 closure audit | Re-evaluate all T-01 criteria against Wave K/L evidence, run missing confirmations; list what actually remains. | docs/verifier/script + small checks | verdict per T-01 clause; no claim if window/zero-copy missing |
| G4q Zero-copy parity | Reduce feature gap between zero-copy and BlockingCapture path so C-02 visible path is production content, or quantify exact differences. | render zero-copy pass + proof/docs | shared content receipt or precise remaining stage list |

---

## Wave M outcome — C-02 performance/parity/scene node and T-01 audit

| Gap | Status | Measured result / evidence |
|---|---|---|
| G4o C-02 particle-step optimization | **PASS: exact production p95 3.592→1.596 ms, below 2 ms** | Per-CB native profile found trail geometry write-bandwidth bound (173MB/step); changed trail geometry to section-major coalesced and switched draw-only ribbon payload to 16B/vertex `pt_ribbon_draw` with GPU color from particle (readback path+TrailVertex unchanged). Exact recipe 3 rounds 20/20: particle_step p95 **1.596292 ms**, p50 1.406710, max 4.844; 2.25× faster, final HDR hash 15359df1… identical, alive 100000→47420 all 3. G3 PASS; G2 still FAIL because blocking wall p50 80.73/p95 122.84 ms (no 60Hz); alt sim+draw 8.996 ms. Tests gpu_particles 11, unified particle tests, continuum_producer 7 pass. [README](continuum-c02-sim-optimization-v1/README.md) |
| G4p Continuum scene node | **Delivered: persistent `ContinuumEffect3D` node, no attach call** | New IR node class `ContinuumEffect3D` with `continuum_recipe` path/inline, enabled, radius; undoable EditorCommand insertion helper; PlayerRuntime::new resolves one producer from scene node; node skipped in draw. 851B `.fscn` reloaded; proof 11/11: node id4:1 valid recipe sha8e8b1c6e, 24 steps alive100k→47420, identical HDR/RGBA8 to attach proof every step, off→on 19,847/36,864 px (53.84%), deterministic replay. Tests IR continuum_recipe 9, player continuum13, editor continuum_scene_node1. No dedicated editor picker/cook envelope; cwd asset root. [README](continuum-scene-node-v1/README.md) |
| G4q Zero-copy parity | **PASS 17/17 at shared-content policy; default gap quantified** | Production default gap is entirely SSGI/SSR stack: blocking default vs zero-copy default 9,275/36,864 px (25.16%) mean3.26 max57; same as blocking default vs shared. New `apply_zero_copy_shared_content_policy()` clears blocking-only features; blocking shared vs zero-copy shared **0 changed pixels / HDR16 identical all29 frames** after fixing 1ULP blocking overlay path. Stage matrix: zero-copy skips decals/SSGI/SSR/SSS/fog/TAA/gdshader/rays but only SSGI/SSR execute in default production config; transparent/grooms run in both. map batches per on frame blocking default5 / shared4 / zero-copy0; alive 100k→47420; visible off→step24 19,612/36,864 (53.20%); hashes reproduce G4n. Tests pass (zero-copy policy). Default SSGI/SSR parity not implemented. [README](continuum-c02-zero-copy-parity-v1/README.md) |
| G3y T-01 closure audit | **NOT CLOSED: 7 PASS / 3 PARTIAL / 0 FAIL / 3 NOT_MEASURED** | PASS: real1M→editor view persistent node, GPU indirect dispatch, oracle (0 mismatches), steady no-readback/HAL0, visible31,027px, validation clean, 1M source actual. PARTIAL: per-pass dispatch count (actual **13 compute dispatches/frame**, not 10: 4 indirect cull +3 prepare +produce+clear+raster+finalize+HWfallback+shade; omission in G3u/G3w receipts), before/after lacks same-view off→on pair/reduced legacy config, perf only standalone benchmark no presented-p95. NOT_MEASURED: hero asset class, windowed/presented (console locked), second backend. Chmod/verifier 27 evidence hashes/source anchors + self-test pass. [README](tessera-t01-closure-audit-v1/README.md) |

**Correction:** earlier T‑01/1M rows saying 10 dispatches/frame omitted the three 1-workgroup `cs_hierarchy_prepare_dispatch` culls. Actual post‑G3r count is **13 compute dispatches/frame** (+composite). Numbers in G3u/G3w receipts were not updated; raw per-pass counts are correct.

---

## Wave N — close C-02 60Hz and remaining T-01 evidence gaps

| Gap | Work package | Agent scope | Closure condition |
|---|---|---|---|
| G4r C-02 release 60Hz | Measure fresh release build of exact 100k zero-copy/shared path, with/without readback; quantify host frame wall + GPU busy. Fix CPU hotspot if measured (e.g. 19.2MB seed clone). | player runtime/producer/proof, release timing docs | real frame p95 <=16.67ms or exact blocker; update G2 |
| G3z T-01 gaps | Add same-view before/after legacy pair with equal config, correct dispatch-count receipts, benchmark view frame timings; attempt remaining evidence gaps (hero real asset if feasible). | editor view/proof/docs (no core visbuf unless necessary) | T-01 clauses advance, evidence honest |
| G5e Ledger refresh 4 | Refresh REA ledger through Wave M/N evidence | docs/ports/convergence/rea + validator | pin updated, claims reconciled, validator pass |

### Wave N G3z outcome — T-01 evidence gaps

| Gap | Status | Measured result / evidence |
|---|---|---|
| G3z T-01 gaps | **11 PASS / 0 PARTIAL / 2 NOT_MEASURED; T-01 still NOT CLOSED** | Dispatch total corrected to **13** (4 cull + 3 single-workgroup prepare + 6; source formula now cull+prepare+6, old G3u/G3w receipts frozen + [correction note](tessera-t01-gap-fixes-v1/dispatch_correction.json)). New same-view **real-editor-UI** pair (legacy default `LitPbrAgx` then GPU-driven 1M, same persistent node/camera/tick, 480×300 after the editor's centred 16-column pad crop): coverage IoU **0.999967771**, both 31,027 / only-legacy 1 / only-GPU 0; whole-frame pixel diff 144,000/144,000 recorded (different shading colours). Release per-frame view timing fixed 512×300: GPU-driven presenting p95 **11.810 ms** vs legacy UnifiedSceneRenderer p95 **92.757 ms** (5 blocking-capture samples, default ray tier, after warm-up); 48+48 identical-input blocks equal RGBA SHA-256; host wall only, no GPU timestamps. Authored **beech-2.glb** (5,708 tris / 6,837 verts, 3 primitives merged) through a persistent `MeshInstance3D` `tessera_authored_glb_path` node: 345 DAG clusters, 87 selected, 9,035 covered px, 2 builds total, forced resync reuses view. Remaining NOT_MEASURED: on-screen presented frame (headless offscreen only, console locked) and non-Apple backend. [README](tessera-t01-gap-fixes-v1/README.md) · [gates](tessera-t01-gap-fixes-v1/gates.json) · [receipt](tessera-t01-gap-fixes-v1/receipt.json) |

### Wave N G4r / G5e outcome

| Gap | Status | Measured result / evidence |
|---|---|---|
| G4r C-02 release 60Hz | **Measured: G2 still FAIL on this host; CPU submit and GPU busy are inside budget** | Release build, exact recipe via persistent `ContinuumEffect3D`, zero-copy shared-content policy, 192², 3 rounds×24 steps, 22/22 checks, no per-frame readback. Frame wall wait-inclusive p50 **10.174 / p95 67.297 ms** (before p50 13.684/p95 81.050) vs 16.667 budget. CPU encode p50 **4.191**/p95 **11.808** (steady p95 7.701); GPU busy union p95 **8.354** (steady 8.173). G3 particle_step p95 1.783 ms (<2). Per-round frame-wall p95 18.74 / 67.30 / 19.45; blocker is GPU completion-wait tail / idle envelope (steady idle p95 10.91, wait p95 28.64), not CPU submit. Optimized producer: seed payload only first frame then header-only (19.2MB clone eliminated); runner skips 12.8MB trail ring scratch copy on resident non-seed steps; resident p_cnt uses capacity. Alive/hashes identical (100k→47420; RGBA checkpoints off6d586e61, step1 9f26554f, step24 7f81dd83). Tests: release gpu_particles 11, named zero-copy/unified tests pass; debug producer continuum13; release producer 10 pass +3 only debug seed-hash constant failures (known debug/release codegen). [README](continuum-c02-release-60hz-v1/README.md) |
| G5e Ledger refresh 4 | **Refreshed through Wave-M snapshot pin 4e4511ca** | 114 claims (34 verified/33 partial/31 superseded/14 open/2 unknown/0 closed), 314 sources, 16 unknowns, 6 owners, 63 gates (58 pass/1 fail/3 skipped-unavailable/1 not-run). New claims REA-E-0094..0114 (18), 62 new sources, 19 gates. Validator +16 tests pass; gate wrapper pass but `gpu_checks_executed=false`. No row closed; C-02 G3 PASS/G2 FAIL, T-01 not closed; dispatch count 13 retained. [README](../ports/convergence/rea/README.md) |

---

**Goal status after Wave N:** C-02 remains NOT CLOSED (60Hz host frame latency fails); T-01 remains NOT CLOSED (windowed/present + second backend NOT_MEASURED, new T-01 gap-fix table 11 PASS/0 PARTIAL/2 NOT_MEASURED); C02 release still 22/22 but gate fail. No fabrication.

---

## Wave O — close the 60Hz gate and second backend

| Gap | Work package | Agent scope | Closure condition |
|---|---|---|---|
| G4s C-02 frame pacing | Current release frame wall p95 67ms is GPU completion-wait tail even though CPU encode p95 11.8 and GPU busy p95 8.35. Test asynchronous/pipelined submission (no per-frame wait) for true steady throughput; maybe fix runtime path to avoid wait. | runtime/unified new proof/docs; no semantic change | true frame throughput p95 <=16.67 (submission+GPU) or exact reason impossible |
| G3aa second backend | Try wgpu GL/Vulkan-other backend availability on this host or explicit adapter fallback for the GPU-driven 1M view; document if impossible. | new test/docs only; no core changes unless safe | cross-backend frame receipt or explicit unsupported evidence |

---

## Wave O outcome — pipelined 60Hz attempt and second backend

| Gap | Status | Measured result / evidence |
|---|---|---|
| G4s C-02 frame pacing | **Pipelined path is real but G2 NOT CLOSED — 1 PASS / 3 FAIL across repeats** | 4 release repeats, 3×120 frames, depth2, exact 100k recipe zero-copy/shared, 192²: genuinely non-blocking (`in_flight {1:1,2:119}`, up to 98 incomplete CBs after submit), per-frame step seq < overlay seq, 0 map probes, post-seed 0 uploads/allocs, correct hashes/alive. Repeat A: post-seed inter-submit p95 **11.848**, heavy steps4–24 **12.305**, min steady 143.29 fps PASS. B/C/D: post-seed p95 59.82/38.91/16.86; heavy 41.23/17.64/43.89 FAIL. GPU busy union p95 5.3–7.6 all repeats; CPU encode p95 rose to 54.87/35.56/11.55 in failed repeats (host load 25–31). 120-frame p95 diluted by finite-lifetime dead frames (0 by ~step40); steps1–24 50.94/81.45/59.10/140.01 fail; serial 24-step p95 31.28/31.71/23.07/45.19 fail. Cannot cherry-pick A. G3 serial passes 1.456/1.388/1.520/1.458; pipelined per-CB G3 not preserved (2.53/1.40/1.63/1.86). [README](continuum-c02-pipelined-throughput-v1/README.md) |
| G3aa second backend | **No second-backend GPU-driven Tessera frame; T01-13 remains NOT_MEASURED** | Default wgpu build Apple = Metal only (Vulkan/GL compile-time absent). With `wgpu/vulkan-portability` + MoltenVK 1.4.2: adapter Apple M5/Vulkan/IntegratedGpu works; minimal compute/render readbacks pass, but 1M GPU-driven fails `NaniteClusterHierarchyCullerGpu::new` at MoltenVK MSL compile: undeclared `gl_WorkGroupSize`, `spvArrayCopyFromConstantToThreadGroup`; device lost then create_buffer panic. CPU-selected fallback also fails VisBuf shader MSL (`float4[8]` conversion). `wgpu/angle` GL with host ANGLE gets ES3.0 render-only (compute limits all 0; compute readback fails). Metal 1M baseline reproduced G3n exactly. Vulkan via MoltenVK remains same Apple M5 hardware—not independent non-Apple proof. [README](tessera-second-backend-probe-v1/README.md) |

**Lead verification:** Wave O artifacts present. No gate closure: G2 still not reproducible on loaded host; T01-13 remains NOT_MEASURED. Goal active.

---

## Wave P — consolidate the record and issue the closure verdict

| Gap | Work package | Agent scope | Closure condition |
|---|---|---|---|
| G4t C-02 closure dossier v2 | Rewrite gate verdicts against Wave L–O evidence: G3 pass after optimization, shared-content zero-copy pass, scene node pass, G2 still fail. | docs/design/continuum-c02-closure-v2 + verifier | accurate per-gate verdict; overall not closed |
| G5f Ledger refresh 5 | Refresh REA ledger through Wave O/pin current. | docs/ports/convergence/rea/** only | validator+tests pass |
| G3ab Final T-01/closure verdict | Consolidate T-01 v2 and overall closure verdict with remaining blocked/NOT_MEASURED clauses and exact blockers. | new final report/script | no overclaim; blocker list precise |

### Wave P outcomes

| Gap | Status | Measured result / evidence |
|---|---|---|
| G4t C-02 closure dossier v2 | **NOT CLOSED — 5 PASS / 1 PARTIAL / 1 FAIL / 0 NOT_MEASURED** | G1 PARTIAL (persistent ContinuumEffect3D node delivered; all 192² offscreen, no window/editor/cook/inspector); G2 FAIL (release wall p95 67.297 ms; pipelined 1 PASS/3 FAIL); G3 PASS (1.596292 ms exact recipe); G4 PASS scoped to shared-content zero-copy (0 maps/frame; default SSGI/SSR gap 25.16% remains); G5/G6/G7 PASS. Supersedes v1 3P/4Pa. [README](continuum-c02-closure-v2/README.md) |
| G5f Ledger refresh 5 | **Refreshed through Wave O, pin 63705c68** | 121 claims / 353 sources / 16 unknowns / 69 gates (63 pass, 2 fail, 3 skipped-unavailable, 1 not-run); 34 verified, 0 closed; new claims REA-E-0115..0121. Validator exit 0; 16 tests pass. Known gate fails: REA-G-0035 / REA-G-0068; not-run G-0004. [README](../ports/convergence/rea/README.md) |
| G3ab Final closure verdict | **NOT CLOSED — goal_achieved=false** | C02 v2 is authoritative (5 PASS/1 PARTIAL/1 FAIL); T-01 11 PASS/0 PARTIAL/2 NOT_MEASURED at time of write; G1–G8 original board not all measured; CI Actions never run (gpu_checks_executed=false), broad ledger sampled only. [README](continuum-tessera-final-closure-verdict-v1/README.md) |

---

## Wave Q — unlocked console: actual presented window captured

| Gap | Status | Measured result / evidence |
|---|---|---|
| T01-12 windowed/present | **DELIVERED — real presented eframe window screenshot captured** | After console unlocked, first retry still Occluded 640/640 because window behind frontmost fullscreen app; capture-only env fixes (always-on-top + Focus) make it succeed. Real 2880×1732 eframe screenshot, Metal Apple M5, same instance/adapter/device/queue, gate sphere `TesseraVisBuf`: zero_copy_present_frames=3, presentation_readbacks=1, registrations=1, builds=1, frames=4; screenshot at UI pass6; flags g3o_actual_eframe_window_zero_copy_verified=true, g3o_window_screenshot_captured=true. GPU-driven 1M view in actual window: 1,006,560 tris / 505,421 verts, draw_items1, DAG20,997 clusters 4 LOD, builds1, frames3, presentation_readbacks3, screenshot 2880×1732, flags g3o_gpu_driven_1m_window_captured=true; **present via CPU copy** (zero_copy_present_frames=0) — not zero-copy. Gate sphere zero-copy path proven in real window. [README](tessera-eframe-window-unlocked-v1/README.md) |

**Lead note:** this resolves the old console-lock blocker for T01-12; second backend (T01-13) remains NOT_MEASURED. Updated clause counts are being applied by `t01-window-integrate`.
