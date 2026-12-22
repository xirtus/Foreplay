# Domain 13 — Performance, Pooling, Instancing & Streaming Optimization

Research report for the Hyper GameDev Suite (GDS-C) port under the schema-first rubric ([schema-first-porting.md](../schema-first-porting.md)). Hyper is a design specification and data-schema source; this report records observed behavior, Foreplay implementation facts and gaps. Research only; no code or assets changed. 2026-12-15.

## 1. Scope and evidence

**Rows 87–92** ([01_feature_audit.md](../01_feature_audit.md) §4 lines 225–232; [parity.json](../parity.json)):

| Row | Name | Status | Parity verifier |
| ---: | :--- | :--- | :--- |
| 87 | ObjectPool / ObjectPooler | partial | walk `pool-overflow` (pooling) |
| 88 | PeriodicPlayerDistanceChecker | partial | walk `combined-range` (distance) |
| 89 | PlayerProximity | partial | rust test `quest_areas_route_by_tag_and_check_proximity` |
| 90 | Performance | partial | walk `warm-prepared` (precache) |
| 91 | HyperPSOPrecaching (C++) | partial | rust test `mounted_precache_retains_device_handles` |
| 92 | HyperInstanceOptimizer (C++) | partial | rust test `mounted_instance_plan_matches_scalar_camera_and_sun` |

**Source packages/maps:** `Content/Hyper/Core/ObjectPool`, `Content/Hyper/ObjectPooler`, `Core/PeriodicPlayerDistanceChecker`, `feature/PeriodicPlayerDistanceChecker`, `feature/PlayerProximity`, `feature/Performance`; plugins `Plugins/HyperInstanceOptimizer` and `Plugins/HyperPSOPrecaching` (C++ settings/report/planner/selection, PSO types/session/status/world-partition headers). Maps: `LI_Pooling` (5561), `LI_Distance` (5691), `LI_Precache` (5642); tests also use 9113/5729. Generated data: `pool.json`, `loading.json`, `scene/distance.json` in the port archive. Extractors: `scripts/ue_hyper_pool.py`, `ue_hyper_distance.py`, `ue_hyper_loading.py`, `ue_hyper_residency.py`, scorecard `hyper_scorecard.py`.

**Repo evidence:** [HYPER_SPEC.md](../HYPER_SPEC.md) is empty (lines 9–10), [residency/README.md](../residency/README.md), [residency/mounted-pipelines.md](../residency/mounted-pipelines.md), `residency/evidence.json`, `residency/gpu.json`, [convergence/README.md](../../convergence/README.md), [oracle-evidence.md](../oracle-evidence.md).

**Oracle gap:** no Windows oracle pack exists yet (oracle-evidence.md: "No run has been captured yet"), so all six rows rest on repository/derived evidence.

## 2. How the Hyper systems work

### 2.1 ObjectPool / ObjectPooler (row 87)

**Inputs/data:** `LI_Pooling` has three pads with local overlap sensors (`Half Size [250,250,50]`, sensor `[0,0,110]`, radius 100 cm), delays `[0.25,0.25,0.01]` s, two families with `AmountToPool=100` and `MaxLifetime=5` s, and a typed payload on the third pad (`pool.json`; `ue_hyper_pool.py`; Rust contract `crates/foreplay-player/src/hyper/session/pooling.rs`). Source Blueprint methods: `Initialize New Pool`, `Pop First Available Actor`, `Place Pooled Actor In Inactive Array`, `Return Actor To Pool`, TTL timer set/clear, hidden/collision toggling.

**State/transitions:** each pad's BeginOverlap toggles its own looping timer (`FlipFlop`); a second entry stops it. Timers request leases at 4, 4 and 100 requests/s (120 Hz ticks). The 5 s lifetime for the two 4 Hz pads and 1 s for the 100 Hz pad yield 20+100 live leases in bank 0 (pads 0+2) and 20 in bank 1 (pad 1); hard cap 128, growth on overflow. Rust uses `ObjectPool<Event>` with `idle.pop()` (last-free), checkout-order active iteration, and expiry via `update`. Pooled storage is generic; logical actors, VFX and projectiles are not merged.

**Snapshot/edge cases:** revision, three timer states, per-bank live/idle slot lists. Restore rejects revision mismatch, phase/frequency violations, wrong pad family, out-of-order serials, count limits and malformed idle/live permutations (`ObjectPool::from_parts`); a gate left enabled keeps requesting leases after the player leaves; walking away alone does not stop it (`hyper_play/navigation/pooling.rs`).

**Gap:** the Blueprint graph is represented only by the derived exhibit contract; no source for other pool configurations, VFX payloads or project-wide pool settings (row 87 `remaining`). `foreplay-core::object_pool` has no ECS integration and no typed lease handle; handles must not survive reuse.

### 2.2 PeriodicPlayerDistanceChecker + PlayerProximity (rows 88, 89)

**Inputs/data:** two `LI_Distance` displays (exports 25/26) use `AC_CH_PlayerDistance_Checker` with tick interval 0.1 s (12 ticks at 120 Hz) and `AC_PlayerProximity` spheres of radius 900 cm and 425 cm. The checker's `Get Distance Changes` uses `Greater_DoubleDouble`; trigger mode is `Only First Enter / Last Leave`. The moving display is an `InterpToMovementComponent`: 24 s, loop-reset, 33 relative control points forming a closed path; the other display is fixed (`ue_hyper_distance.py`; `scene/distance.json`).

**State/transitions:** contact is tested against actor origins at checker cadence, not per render frame: on sample ticks `visited |= near; active = near`. A label is absent before first visit, then `Some(active)`; first-enter/last-leave keeps the label after exit and never returns to unvisited. Moving positions are interpolated by phase over the closed path (`hyper/session/distance.rs`). Snapshot restore rejects `active & !visited`, out-of-range/empty mask, identity mismatch, or a sample before the first period.

**Gap:** only the two `LI_Distance` shapes/thresholds are verified; row 88 `remaining` = "Other shapes and authored thresholds", row 89 = "All proximity listeners and high population loads". Row 89's parity verifier does not exercise `AC_PlayerProximity`; the mounted test `mounted_orbit_and_first_enter_last_exit` does. High-population actor ordering is not extracted by the script.

### 2.3 Performance + HyperPSOPrecaching (rows 90, 91)

**Scope:** `LI_Precache` has four information points (26, 27, 25, 24); the guided tour has five disk checkpoints (237, 1524, 2451, 3508, 4250 ticks; control digest `ab27bbed8cb90bc3`). Signs explain preparation and never compile work; renderer preparation is measured separately (mounted-pipelines.md).

**PSO data schema (`HyperPSOPrecachingTypes.h`):**
- `FHyperPSOPreparationStatus`: title/status text, startup, waiting-for-assets, remaining/estimated precompiles, indeterminate, progress in [0,1].
- `FHyperPSOPrecachingStatus`: remaining precompiles, completion (queue completion is not proof about future content), global compute warmup pending/remaining, active loading preparations, precompiling/paused, shader- pipeline-cache/runtime-PSO flags, RHI/editor support, remaining asset compiles, runtime/precached PSO hitch counters.
- `FHyperPSOWorldPartitionStatus`: smooth-profile/spike-detector flags (40 ms threshold), last frame/spike, spike count, remaining precompiles, block-on-slow-streaming, max loading cells, streaming time limits, maximum making-visible levels.

**Transitions/edge cases:** `ShouldShowScreen` keeps the screen for startup, remaining work, existing visibility or pending preparation; `Update` combines world readiness, movie playback, minimum display/grace times, safety timeout, additional work, presentation readiness and compilation pending. Batch mode is `Background|Fast|Precompile` → `FShaderPipelineCache::SetBatchMode`. Editor compute warmup enumerates shader permutations after global shaders finish compiling. The World Partition smooth profile installs project budgets (`MaxLoadingStreamingCells=2`, update-streaming-state limit 1.5 ms, adaptive add-to-world slice 0.75–2.5 ms, target remaining 6 s, maximum making-visible levels 1, incremental GC, HLOD warmup) (`HyperPSOPrecachingProjectSettings.h`, `HyperPSOWorldPartitionSupport.cpp`).

**Foreplay facts:** `crates/foreplay-player/src/hyper_precache.rs` owns a device/format/layout-scoped `Bank` over `foreplay_core::scene_residency::LoadingGate<Stage, RenderPipeline, String>`; only successful creates count, failures keep their cause, and handles are reused across style switches/resize. `showcase_draw/warmup.rs` prepares seven required world/model pipelines. Mounted-pipelines reports 11/11 ready in Golden and 9/9 in Project style, 3 loading-exhibit handles, 0 for replication, 10,126 changed outliner pixels (2,537 visible), 6.99 ms preparation work with 0.060 ms wait after a scoped worker (earlier serial runs 418–495 ms; 891,846,656 bytes max RSS for the whole three-map test; driver memory not isolated). A missing fragment entry point produces one failed/zero-ready entry and retry succeeds.

**Gap:** row 90 `remaining` = profiling across hardware/project sizes; row 91 = Unreal shader caches, native drivers, full pipeline inventory. The Rust path has no driver cache, reference collector/preloader, compute preloader, quiet-frame detector, multiplayer ready barrier, RHI fence or async asset loader. `LoadingGate` work is synchronous build attempts plus one scoped worker, not a frame-budgeted scheduler. No `wgpu` pipeline-cache object exists in the player/render crates (grep `PipelineCache` finds none).

### 2.4 HyperInstanceOptimizer (row 92)

**Settings schema (`HyperInstanceOptimizerSettings.h`):** optimize-on-packaging (true), dry-run, protect referenced gameplay/effect meshes, preserve tagged geometry, `Auto|ISM|HISM`, min instances/group 2, max per component 512, max per actor 2048, max components/actor 16, spatial cell 10,000 cm, include geometry-only actors, combine existing instances, allow tagged Blueprint geometry (false), optional policy class, excluded meshes/materials/classes/maps, World Partition transformer, reporting/detail limits. `FHyperInstanceReport` has scanned/source/output counts, instances, analysis ms, applied/cancelled, rejection reasons, details, warnings.

**Eligibility (`HyperInstanceSelection.cpp`):** only static, non-simulated, non-ticking, non-replicated `StaticMeshComponent`/ISM/HISM (or supported plain actors); reject runtime construction, event bindings, identity tags without `HyperInstanceOptimizer.Static`, runtime asset user data, invalid/mirrored/degenerate transforms, invalid custom data, collision/overlap queries, specialized rendering/culling, streaming/material-cache overrides, painted vertex colors, baked lighting, per-slot overlays and project vetoes. A rejected actor keeps all components.

**Algorithm (`HyperInstancePlanner.cpp`):** group by `(floor(pos/cell), descriptor)`; prune groups below `MinInstancesPerGroup` to a fixed point; prune connected actor sets that do not reduce mesh-component count; sort by cell then descriptor; emit batches respecting component/actor/component-count limits. Logical identity is preserved; no instances are discarded.

**Foreplay facts:** `foreplay-core::scene_residency::planner` mirrors `GroupSources`, `PruneIncompleteActors`, `PruneNoBenefit`, `BuildOutputs` with the same normalized defaults; `hyper/batching.rs` maps mounted IR placements, protecting restricted classes/nonempty tags/`item_id`/graph-connected/hidden/unsupported nodes/mesh-id thresholds; `hyper_geometry/cells.rs` builds 128-leaf visibility pages and camera/sun masks. `CookedScene` packs 64-byte records and draw ranges; `showcase_district` reuses `InstanceMap` pages.

**Evidence:** residency README: 768 trees → 72 planned draws, 0 differing pixels when pipelines are ready (26,470 fallback, 26,490 wrong-winding); one intentional validation failure and retry. Showcase district holds 4,088 (driving) / 3,236 (flying) identical records and keeps 39,149 / 17,961 submissions across 15 views, trimming 846/1,240 further submissions — submissions, not time saved.

**Gap:** row 92 `remaining` = dynamic instance migration across the complete project and upstream performance comparison. Rust lacks the full settings schema (ISM/HISM method, referenced-mesh/material/class/map exclusions, policy, tag-set identity — currently tags are stored as 0 and `protected` is used), report output, cook-time World Partition transformer, dynamic migration and upstream timing comparison.

## 3. Current Foreplay coverage and what is genuinely left

| Area | Existing modules | Coverage |
| :--- | :--- | :--- |
| Pooling | `foreplay-core::object_pool`; `hyper/session/pooling.rs` | Generic fixed-capacity pool; exhibited 3-pad/2-family contract and snapshot checks |
| Proximity | `hyper/session/distance.rs`; `hyper_play/navigation/distance.rs` | Two displays, 0.1 s sampling, first-enter/last-leave labels, interpolation |
| Instance planning | `foreplay-core::scene_residency::planner`; `hyper/batching.rs`; `hyper_geometry/cells.rs` | Mounted IR dry-run plan, visibility pages, scalar camera/sun test |
| GPU residency | `scene_residency::{CookedScene,LoadingGate}`; `showcase_district` | Packed 64-byte records, draw ranges, ready gates, handle retention |
| Pipeline readiness | `hyper_precache.rs`; `showcase_draw/warmup.rs`; `hyper_geometry/outliner.rs`; `hyper_view/loading.rs` | Selected banks, typed failure, scoped worker, seven world pipelines |
| Streaming substrate | `city_stream`, `sector_loader::SpiralSectorStreamer`, `world_director`, `city_rules::InstanceMap` | Presentation barrier, async layer states, priority spiral streaming, Q47.16 |
| Render substrates | `foreplay-render::{meshlet, velo_cluster, vram_lean, console_magic, frame_pipeline_1000fps, gen2_moonshots}` | Meshlet/indirect structures and speculative efficiency modules; mostly standalone |
| Assets/IR | `foreplay-ir` handles/`ResourceId`; `foreplay-assets::{glb,mod_vfs,oracle_trace}` | Handles/loaders; no domain-13 schema types yet |

**Left to port/replace:** (1) `HYPER_SPEC.md` sheets for all six systems (file is empty); (2) general pool service/config + ECS lease lifecycle and VFX/projectile policies; (3) generalized proximity scheduler (shapes, trigger modes, multi-actor ordering, population tests); (4) full instance policy/report/tag-set/ISM-HISM/dynamic migration and upstream comparison; (5) streaming budget/smooth-profile behavior as Foreplay frame budgets plus spike/quiet-frame telemetry; (6) PSO completeness (reference collector, compute warmup, optional pipeline cache, async asset loading, multiplayer barrier); (7) performance gates/measurement harness (frame time, VRAM/RAM, bytes, streaming latency, authoring effort) and the headless 10,000 ticks/s target — there is still no `foreplay-sim` crate (schema-first-porting.md lines 65–69); (8) a Windows oracle run for all six rows.

**Tracking discrepancies:** parity row 89 cites a quest test instead of `mounted_orbit_and_first_enter_last_exit`; row 91's Rust verifier name `hyper_draw::precache::...` does not match the current `hyper_precache.rs`; row 90 shows walk checkpoints, not hardware profiling; all rows are `partial` while `HYPER_SPEC.md` is empty.

## 4. Better ways in Rust (schema-first)

| Hyper pattern | Schema-first Rust design |
| :--- | :--- |
| Blueprint pools, Array free-list, TTL timers | `PoolDef { family:u32, initial:u16, cap:u16, ttl_ticks:u32 }`; generational `PoolLease`; per-archetype columns; typed `LeaseExpired` events once per tick; dirty-only snapshot deltas |
| Actor `Tick` + string trigger modes | Typed `Proximity` components + interned `ProximityId(u32)`/`TriggerMode` enum; sampled systems at explicit tick phase; `ProximityEvent { target, entered }`; spatial-grid broad phase; no per-frame checks |
| Cook-time ISM/HISM actors + JSON reports | Immutable `InstanceBatchPolicy` schema (limits, protection bitflags, descriptor key) in `foreplay-ir`; `Plan` keeps a source-ordinal partition for dry-run; serializable `InstanceReport` |
| World Partition cvars + Tick polling | `StreamingBudget` with explicit microsecond slices; job states in `sector_loader`/`city_stream`; injectable frame-time feedback; no global CVar string table |
| PSO precache, permutations, `FShaderPipelineCache` | Typed `PipelineKey { shader_hash, entry, pass, format, samples, layout, blend, depth }` + immutable manifest; `LoadingGate` readiness; AOT WGSL compilation; optional backend cache; typed readiness events |
| Actor hierarchy, `OnRep`, EventDispatcher | ECS components + typed event queues; composition (`Pooled`, `LeaseOwner`, `Resident`); delta states only where save/network requires them |
| String tags/class exclusions | Interned `TagId(u32)` + bitsets/bitflags for protection, eligibility, policy and descriptor identity |
| Global frame `Tick` | Dirty-flag change detection: re-plan only changed cells; wake proximity/pool systems only on input/interval boundaries; deterministic input commands |

**Module boundaries:** extend `foreplay-core::object_pool` (no new pool crate); add typed proximity components/events in `foreplay-core`/`foreplay-sim`; keep `scene_residency::planner` canonical and add the full policy/report; put `PipelineKey`/manifest next to `foreplay-render`'s pipeline/warmup code and reuse `LoadingGate`; unify budgets in `city_stream`/`sector_loader`; define pure data schemas in `foreplay-ir`/`templates/hyper-schema` as immutable handles. A new `foreplay-sim` (`MPL-2.0`, render-free) should own headless pooling/proximity/scheduling; presentation consumes its ECS world.

## 5. Moonshots and wild bets

Speculative, unachieved; numbers are hypotheses to measure against Convergence gates.

1. **Whole-world GPU-resident instance atlas.** Pack 64-byte records per streamed region into one storage buffer, cull/compact on GPU into indirect draw lists, keep persistent page indirection instead of per-cell actor components. Measure: draw/copy calls, CPU+GPU frame time at fixed camera paths, resident VRAM, instance throughput vs the 768→72 test. Risks: backend support for multi-draw-indirect-count (WebGPU), transparency/order and overdraw, preserving identity/collision, culling correctness vs scalar tests.
2. **Procedural instancing recipes instead of payloads.** Store grammar/rule + seed + palette per cluster; reconstruct deterministic chunks at load/stream time; keep a compact authored override table. Measure: content bytes per district, stream latency, regeneration CPU cost, save delta, visual diff. Risks: exact placement fidelity, collision/gameplay identity, save compatibility, determinism, per-instance exceptions.
3. **AOT pipeline manifests, zero runtime permutations.** Enumerate exact `PipelineKey` sets at build time, compile/validate in the cooker, ship the manifest and optional backend cache; runtime creates only listed keys and fails loudly on unknown keys. Measure: p99 first-draw hitch, cold startup, pipeline creation count, failed-key rate across style/resize/device changes. Risks: `wgpu`/WebGPU cache coverage, driver stalls, shader variant explosion, cross-platform validation and tooling cost.
4. **Event-driven incremental simulation with budgets.** Deterministic tick scheduler wakes proximity regions, pool families and streaming cells only at needed cadences/dirty boundaries; fixed 60 Hz gameplay expressed with explicit phase/priority, not global polling. Measure: headless ticks/s, worst-tick latency, systems woken, equality against current walk/save digests. Risks: parity with 0.1 s sampling and timer ordering, rollback/determinism, hidden wake dependencies, subtle label/timing differences.
5. **Quantized, delta-streamed instance packets with GPU decode.** Shrink the 64-byte record to local-space quantized form + per-cell deltas; compute expands for culling/draw; transmit only changed cells. Measure: bytes per instance, upload time, VRAM, streaming latency, pixel/visibility equality. Risks: quantization error on rotated/overhanging geometry, dense update cost, ID/reflection fidelity, compute/validation differences across backends.

## 6. Recommended next steps

**Specify first in `HYPER_SPEC.md`** (each with row id, source path, verifier, oracle status): (1) ObjectPool — pad/sensor inputs, pool-family schemas, lease/TTL state machine, toggle semantics, free-list order, overflow, snapshot invariants, missing general/VFX cases; (2) proximity/distance — trigger modes, sampling cadence, shapes, first-enter/last-leave state, snapshot rules, multi-listener/high-population behavior; (3) instance batching — full settings, eligibility/protection, tag-set identity, cell/limit algorithm, report schema, ISM/HISM semantics, dynamic migration; (4) PSO/pipeline preparation — preparation/status schemas, loading-session visibility rules, batch modes, compute warmup, World Partition budgets and failure/retry; (5) performance measurement contract — frame time, resident memory, content bytes, streaming latency, authoring cost, and hardware tiers.

**Build/migrate next:** typed pool leases + ECS adapter and general pool config; proximity scheduling in the headless sim with typed events and spatial broad phase; extend `scene_residency`/planner with policy flags, tag identity, report serialization and a renderer-facing ISM/HISM-equivalent strategy; `PipelineKey`/manifest + typed gates and optional pipeline cache; explicit `StreamingBudget` in `city_stream`/`sector_loader`; a benchmark receipt harness before claiming efficiency targets.

**Verification gates:** keep the ignored mounted tests `mounted_li_pooling_overflow_and_release`, `mounted_orbit_and_first_enter_last_exit`, `quest_areas_route_by_tag_and_check_proximity`, `precache_tour_restores_boards`, `mounted_precache_retains_device_handles`, `mounted_instance_plan_matches_scalar_camera_and_sun`, plus `foreplay-render/tests/hyper_residency.rs` and the release `showcase_district` record/submission test. Add headless pool permutation/overflow/TTL and proximity edge-state invariants; add measured gates once the harness exists. For Track H parity (pool timing, proximity cadence, pipeline handle retention, instance visibility), capture a Windows oracle pack first (`oracle-runbook.md`) and compare before relaxing exhibit-specific contracts.

**Open questions:** Should Track H use UE ISM/HISM cook semantics exactly, or may Foreplay substitute its planner while preserving visibility (Track X divergence)? What is the authoritative pool cap/lifetime beyond the exhibit (`pool.json` has 100/5 s, adapter hard-caps 128 — verify Blueprint defaults)? Which trigger modes/shapes exist outside `LI_Distance`, and how are multiple listeners ordered? Should "grouping strength" be mesh-component savings or draw calls? Are World Partition budgets modeled as per-frame microsecond budgets, a job dependency graph, or both? Which hardware tiers and comparison scenes define "more efficient than Unreal" for D13?
