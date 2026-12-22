# Niagara, Continuum, Nanite and Tessera: source and live-path audit

**Status:** read-only audit · 2026-12-21. This is the result of the plan in [the REA plan](niagara-continuum-nanite-tessera-rea-plan.md), not a runtime change. It audits UE 5.9.0 (CL 61469031, built from `/Users/Shared/Epic Games/UE_5.9/Engine`) and this checkout. Source reads are the primary evidence; a compiled/test receipt is called out where used.

## Decision summary

1. **Do not add another snow or VFX solver.** The most important discovery is not missing capability; it is absent live reachability. The unified Continuum/Tessera stack is overwhelmingly a tested library and verification route. Neither is on Rainline's winter rendering path.
2. **The first snow renderer should be an ambient precipitation pass, not Nanite or a Continuum tier rewrite.** A shared stateless snow/rain renderer with pixel-footprint LOD, a near shape population and a ground-wind layer has the highest visible payoff. It does not need Continuum or Tessera.
3. **Freeze the `ContinuumWorld` "three-tier" claim.** `advance_tiers` steps Tier 0, attempts VPFM (empty by default), and skips Tier 2 unless a caller installs a GPU solver. FLIP, Vellum, Houdini fluid, ML upres and NPS are not stepped by it. Additionally, its Tier 0 GPU path maps buffers back on every step (see the 7.47 MB/step calculation below). Keep the tested standalone pieces, but do not describe the orchestrator as live until that path changes.
4. **Freeze Tessera for the snow path; keep it out of the next vertical slice.** `TesseraClusterPipeline::execute_frame_plan` is a CPU frame planner. It never issues a draw. The editor encoding path and the Megawave self-check prove codec/telemetry, not rendering. No new Tessera work should be approved until one real GPU draw path has a native frame receipt. If that cannot be produced, narrow Tessera to the codec/test utilities and retire the overlapping runtime.
5. **The Nanite family is not uniformly dead.** `fluid_flux_v2` uses `nanite_cluster_gpu` (`ClusterDagBuilder`, `NaniteClusterCullerGpu`, GPU Hi-Z, PBR and shadow `draw_indirect`) for ≥2k-triangle props. That is a real live GPU-consumed cluster path with hardware raster + vertex pulling. It is not Tessera and not a software-raster/visibility-buffer Nanite renderer. This is the only snow-receiver geometry path worth studying further; others (`nanite_sw_raster`, `nanite_compressed_visbuf`, `nanite_frame_graph`, `nanite_metropolis_runtime`) are tests/examples/dormant code in the audited tree.
6. **Use Niagara as a behaviour reference, not as a runtime to clone.** The useful ideas for us are: a stateless emitter/module path for ambient particles; separate simulation and renderer stages; per-particle persistent IDs where needed; renderer-specific alignment; pixel-coverage modes for tiny sprites; scalability by significance and category; and explicit collision providers with their latency/coverage trade-offs. The graph editor, 1,157 `.uasset` content graphs and 530 `NiagaraFluids` content assets are editor/content machinery and not a snow dependency.
7. **Next snow slice (approved by this audit as the bounded next step):** run the ambient precipitation renderer work in [the snow report](rain-snow-powder-realism.md), with one shared weather snapshot. For local powder, first reuse the existing bounded clumps and shared snow field; only then consider a small `continuum_vfx` compute pool with a renderer that consumes GPU-side state—not the current readback step. For geometry, use the existing live `nanite_cluster_gpu` path on a snow-covered boulder only after precipitation and material change pixels; do not route it through Tessera.
8. **No new runtime module is justified by this audit.** In particular, do not add a Niagara clone, a second snow gas-grid, or another DGF/Metropolis runtime. Retirements below are proposals requiring a migration/test pass, not delete-now instructions.

## Live-path gap: verified call chains

| Surface | What the source actually shows | Verdict |
|---|---|---|
| `ContinuumWorld::step` / `advance_tiers` | `advance_tiers` calls `tier0.step_gpu`, `tier1.step_vpfm`, and only calls `tier2.step_coupled_gpu` if `self.tier2.solver.is_some()`. `ContinuumWorld::new` sets `tier2 = ContinuumDeformSolver::new_cpu()` (`solver: None`) and `ContinuumMatterSolver::new` sets `flip_gpu: None`. VPFM particles start empty and no player code ingests any. [continuum.rs:1968-1982, 2011-2062](../../crates/foreplay-render/src/continuum.rs#L1968-L2062) | Tier 0 is the only substantive default step. VPFM is a no-op unless externally populated. FLIP, Vellum, Houdini fluid, ML volume, NPS and GPU cloth are not stepped by the unified path. |
| Continuum "GPU" Tier 0 | `ContinuumVfxWorld::step_gpu` calls the LBM step with `readback=true`, the gas step with `readback=true`, and the particle step, which copies particles, alive indices and indirect args to `MAP_READ` buffers and waits. `step_continuum_particles_gpu` also creates its shader module, bind layout, pipeline, uniform and storage buffers per call. [continuum_vfx.rs:788-965, 2550-2573](../../crates/foreplay-render/src/continuum_vfx.rs#L788-L965) | "GPU step" means a dispatch followed by CPU readback; it is not a retained GPU-resident simulation or a zero-readback frame path. |
| Continuum readback volume | The default LBM tier is 64×32×64 = 131,072 cells. `LbmCellFp16` is 48 B and `LbmEnvFp16` is 8 B: 6,291,456 + 1,048,576 B read back every step. The default 16³ gas grid adds 4,096 × 32 B = 131,072 B. Total **7,471,104 B (7.12 MiB) per step even with zero particles**; a full 100k particle pool adds 4.8 MB plus alive-index and indirect readback. [continuum_vfx.rs:1451-1474, 2244-2252, 2550-2573](../../crates/foreplay-render/src/continuum_vfx.rs#L1451-L1474) | At 60 steps/s that is about 427.5 MiB/s (decimal 448 MB/s) of forced staging traffic before particle data. This is a hardware-path correctness experiment, not a budget-quality production solver. No native timing receipt was run in this audit. |
| `ContinuumVfxWorld` indirect draw | The compute shader atomically compacts alive particles into 16-byte `ContinuumIndirectArgs`. `ContinuumStepOutput` returns them. No renderer consumes them: `rg` finds `ContinuumIndirectArgs` only in `continuum_vfx.rs` and tests; no `draw_indirect` call uses this buffer. [continuum_vfx.rs:126-139, 463-466, 953-964](../../crates/foreplay-render/src/continuum_vfx.rs#L126-L139) | The indirect path is a tested data product, not a drawn particle. `gpu_particles_advanced` has a different meshlet indirect path; that is not this one. |
| `MegawaveWorldRuntime` | Constructed by `foreplay-player`'s self-check and tests (`main.rs:613`; `hyper_draw.rs:5543`). `sync_megawave_runtime` in `hyper_draw.rs:3622` is `#[allow(dead_code)]` and has no caller. No production player function is shown constructing or stepping it. [main.rs:613-638](../../crates/foreplay-player/src/main.rs#L613-L638) · [megawave_runtime.rs:127-178](../../crates/foreplay-player/src/megawave_runtime.rs#L127-L178) | A verification/integration harness. Its receipts (`dgf_blocks`, `splats`, etc.) are not visible in the player frame. |
| Tessera frame plan | `execute_frame_plan` calls `cull_nanite_two_pass_cpu`, `service_page_faults`, `cull_vsm_dirty_clusters_cpu`, `skin_nanite_clusters_cpu`, `evaluate_workgraph_cpu` and a nested-dielectric check. It returns a `TesseraFramePlan` of counts/results/elapsed milliseconds. There is no `RenderPass`, indirect draw, buffer bind or swapchain submission in the method. [tessera.rs:1673-1689, 1796-1859](../../crates/foreplay-render/src/tessera.rs#L1673-L1689) | A CPU planner/measuring harness. It does not decode/rasterize/visibility-resolve on a GPU and cannot draw a snow-covered rock. |
| Tessera consumers | `MegawaveWorldRuntime::step` stores `last_tessera_plan` and copies three counters into its receipt (`megawave_runtime.rs:929-957`). The editor's `submit_tri_mesh_to_tessera_and_zero_copy` registers clusters and builds a `HardwareDrawItem3D`, but its zero-copy bridge callback is an empty closure (`\|_pass\| {}`) at `polyamour_model.rs:3171-3178`; the visible preview is the separate path-traced texture. No `Tessera` symbol appears in `hyper_draw.rs`; Rainline has no reference. [megawave_runtime.rs:929-957](../../crates/foreplay-player/src/megawave_runtime.rs#L929-L957) · [polyamour_model.rs:3171-3194](../../crates/foreplay-editor/src/tabs/polyamour_model.rs#L3171-L3194) | Testing and editor telemetry only. The Mesh Editor's "zero-copy ready" summary is not a rendered Tessera frame. |
| Actual Nanite-family live path: FluidFlux V2 | `fluid_flux_pbr.rs` (included by the `fluid_flux_v2` binary) builds `ClusterDagBuilder::build_with_config` (4 LODs) for meshes with ≥2,000 triangles, calls `pack_combined_cluster_scene`, creates `NaniteClusterCullerGpu` for primary and shadow views, encodes culling, and calls `draw_indirect` in both `nanite_shadow_pipe` and `nanite_pbr_pipe`. The vertex shaders are `vs_nanite_shadow` and `vs_nanite_pbr` with no vertex buffers (vertex pulling). [fluid_flux_pbr.rs:1953-1976, 2096-2138, 2426-2467](../../crates/foreplay-player/src/fluid_flux_pbr.rs#L1953-L1976) · [fluid_flux_v2.rs:5691, 6743](../../crates/foreplay-player/src/bin/fluid_flux_v2.rs#L5691) | **Live, GPU-consumed cluster culling and indirect raster for a specific binary.** It is partial Nanite-class: no software rasterizer, no visibility-buffer shading, no DGF-128/Tessera. |
| Other Nanite-family modules | `nanite_sw_raster`, `nanite_compressed_visbuf`, `nanite_frame_graph`, `nanite_skinned_fastpath`, `nanite_cluster_codec` and `nanite_bvh_tile` appear in tests, examples, editor summary or module-only code. `nanite_metropolis_runtime` is exported from `foreplay-player` and referenced only by its own tests (no live caller). `nanite_virtual_stream` is reused as a generic `ResidentClusterPool` by an oxide page cache; `nanite_vsm_sparse_sdf::GpuSparseSdfTree` is used by terrain clipmap/`poly_cop`. These are helper/utility uses, not a Tessera draw. | Do not count as live snow geometry. `fluid_flux_v2` is the only clear GPU draw consumer. |
| Rainline snow path | Rainline's winter rendering uses its own wgpu renderer, shared snow field, caps, clumps and contact trails. No `Continuum`, `Tessera` or `nanite_cluster_gpu` call appears in its module sources. | The winter look cannot currently be attributed to Continuum or Tessera. |

## Continuum

### What exists and what runs

`ContinuumWorld` owns a Tier 0 `ContinuumStatelessPass`, a Tier 1 `ContinuumMatterSolver`, a Tier 2 `ContinuumDeformSolver` and a `WorldField`. The Tier 1 constructor does compile several pipelines on a live device: `HoudiniFluidUpgradePipelines`, `VpfmGpuPipeline`, `MlVolumeUpresGpu`, `NpsSurfaceSharpenGpu` and `VellumGpuPipeline`. It also sets `flip_gpu: None`. These are **allocations/compiles**, not per-step executions. [continuum.rs:1477-1527](../../crates/foreplay-render/src/continuum.rs#L1477-L1527)

`advance_tiers`'s entire per-step sequence is:

1. `tier0.step_gpu(device_wrap, dt)` — Tier 0 `VortonFluidField::step_vortons` plus `ContinuumVfxWorld::step_gpu`.
2. `tier1.step_vpfm(device_wrap, dt)` — returns immediately when `vpfm_particles` is empty. No player code adds any VPFM particle.
3. Blend cloth modulation from the supplied/snapshot `WorldField` cell and Tier 0 wind.
4. If a GPU device is present and `tier2.solver.is_some()`, step it; otherwise only store `cloth_modulation`.

It then returns tier-0 alive particle count, VPFM particle count, the sampled field, cloth modulation and `used_gpu = t0.used_hardware_gpu || vpfm_gpu_used`. This means `used_gpu` can be true solely because the readback Tier 0 path ran. [continuum.rs:2011-2062](../../crates/foreplay-render/src/continuum.rs#L2011-L2062)

`ContinuumWorld::new` uses `ContinuumStatelessPass::default` (16³ gas grid, 0.5 m cells), `ContinuumDeformSolver::new_cpu` (`solver: None`) and passes `ViscosityPreset::Water` to Tier 1 construction; the default VPFM particle list remains empty. There is no per-player installation of cloth or FLIP. [continuum.rs:1968-1982](../../crates/foreplay-render/src/continuum.rs#L1968-L1982) · [continuum.rs:1845-1861](../../crates/foreplay-render/src/continuum.rs#L1845-L1861)

Default reachability (the only production-shaped calls are in the verification route):

```
main.rs self-check / hyper_draw test
  -> MegawaveWorldRuntime::new
     -> ContinuumWorld::new -> tier2 = ContinuumDeformSolver::new_cpu() [solver=None]
  -> MegawaveWorldRuntime::step
     -> ContinuumWorld::step
        -> world_field.step -> sample_world_field
        -> advance_tiers
        -> tier0.step_gpu
           -> VortonFluidField::step_vortons
           -> ContinuumVfxWorld::step_gpu
              -> LbmWindCascadeGpu::step_gpu_tier(..., readback=true)
              -> NiagaraGasGrid3D::step_gpu(..., readback=true)
              -> step_continuum_particles_gpu(... readback particles+alive+indirect)
        -> tier1.step_vpfm [vpfm_particles empty -> no-op]
        -> if tier2.solver.is_some() { step_coupled_gpu } else { store cloth_modulation }
```

Separate, non-unified reusable path: `HydratedGameSession -> Ravine::step -> ArborShowcaseBridge::step -> step_continuum_particles_cpu` (falling leaves). It does not enter `ContinuumWorld`, `ContinuumVfxWorld::step_gpu`, or any tier step.

### Duplicate and dormant pieces

| Item | Evidence | Proposed disposition |
|---|---|---|
| Two distinct `NiagaraGasGrid3D` types | `foreplay-physics::fluid_buoyancy::NiagaraGasGrid3D` is a CPU staggered MAC-grid with MacCormack advection, pressure projection, combustion and $O(1)$-per-cell arrays. `foreplay-render::continuum_vfx::NiagaraGasGrid3D` is a 32 B/voxel one-step semi-Lagrangian advect + buoyancy shader; its GPU step reads back when called. [fluid_buoyancy.rs:1744-1835](../../crates/foreplay-physics/src/fluid_buoyancy.rs#L1744-L1835) · [continuum_vfx.rs:2240-2265, 2362-2448](../../crates/foreplay-render/src/continuum_vfx.rs#L2240-L2265) | **Rename one and pick one for the live path.** The physics MAC grid is the serious algorithm; the render "NiagaraGasGrid3D" is a lightweight look-layer. Having the same name in both crates misleads every future audit. Do not add a third. |
| `ContinuumFluidBridge` / `ContinuumFluxBridge` aliases to `ContinuumStatelessPass` | [continuum.rs:139-143](../../crates/foreplay-render/src/continuum.rs#L139-L143) · [flux_swarm.rs:26](../../crates/foreplay-render/src/flux_swarm.rs#L26) | Freeze; migrate any remaining callers to the chosen owner before adding features. Aliases are not a new owner. |
| `ChronosEmitter64` / `SpectralSwarmGridConfig` inside ContinuumStatelessPass | Fields exist and `evaluate_stateless_frustum` can evaluate a reverse-frustum swarm, but `ContinuumStatelessPass::step_*` only steps the vorton field and `vfx_world`. No consumer outside `continuum.rs` calls `evaluate_stateless_frustum`. [continuum.rs:145-181, 231-263](../../crates/foreplay-render/src/continuum.rs#L145-L181) | Dormant inside the unified path. Retire from the "Tier 0 stepped" claim; prove a consumer before counting it. |
| Tier 1 FLIP, Houdini fluid, Vellum, ML upres, NPS | Constructor compiles/presents them; `advance_tiers` only calls `step_vpfm`. `upscale_volume`, `sharpen_surface_field` and `step_vellum_cpu_and_surface` have no callers outside their definitions/tests in the whole repo (`rg`). [continuum.rs:1646-1710, 1729-1751](../../crates/foreplay-render/src/continuum.rs#L1646-L1710) | **Freeze/narrow.** Do not describe as producing frames. Pick one at a time only when a snow event needs it. |
| `ContinuumStatelessPass::step_gpu` particle path, 100k indirect, per-step map readback | No consumer for `ContinuumIndirectArgs`; all per-step GPU dispatch inputs/outputs rebuilt, mapped and waited in `step_continuum_particles_gpu`. [continuum_vfx.rs:791-965](../../crates/foreplay-render/src/continuum_vfx.rs#L791-L965) | Break this path before proposing it for live snow: either retain `self.particles` in GPU storage and consume indirect args in a render pass, or use the CPU path knowingly. |
| `foreplay-player::nanite_metropolis_runtime` | Exported module, no live caller; 1,300+ lines plus tests. [nanite_metropolis_runtime.rs:403-434](../../crates/foreplay-player/src/nanite_metropolis_runtime.rs#L403-L434) | Candidate **retire** after preserving tests/useful helpers. It is another runtime name without a visible producer. |
| `gpu_particles_advanced` vs `continuum_vfx` particle pools | Both implement GPU particle step/force/collision-ish paths. `gpu_particles_advanced` has a Niagara/Nanite-style meshlet buffer and SDF/height colliders, but outside `arbor_showcase` and internal tests it has no player consumer; a unified-pipeline mention does not establish a frame call. [gpu_particles_advanced.rs:1-12, 3318-3331, 3509-3516](../../crates/foreplay-render/src/gpu_particles_advanced.rs#L1-L12) | Do not make a third; choose `continuum_vfx` for a bounded small pool or reuse the existing clump pool. |

### Narrow live helper use is real (but not the unified world)

- `ArborShowcaseBridge` stores a `ContinuumEmitterConfig` and falling-leaf `GpuContinuumParticle` pool, stepping it through **`step_continuum_particles_cpu`** (`arbor_showcase.rs:493-503`). `hydration::Ravine::step` calls `self.arbor_bridge.step(tick)`, and `HydratedGameSession` is used by player/harness paths. [arbor_showcase.rs:493-503](../../crates/foreplay-player/src/arbor_showcase.rs#L493-L503) · [hydration/ravine.rs:347-354](../../crates/foreplay-player/src/hydration/ravine.rs#L347-L354) | The CPU particle kernel is a real reusable consumer for leaves, not snow. It proves the kernel works; it is not evidence that `ContinuumWorld` runs. |
- `oxide_mst/vfx.rs` calls `spawn_water_splash_burst_at_time` from `continuum_vfx` for a water-entry helper; that is a helper use only, not Tier 0/1/2. [oxide_mst/vfx.rs:421-441](../../crates/foreplay-player/src/oxide_mst/vfx.rs#L421-L441)

### What a single bounded snow powder/spindrift slice actually needs

The smallest useful slice is not `ContinuumWorld`. It is:

- one explicit event with an authoritative snow debit (e.g. boot/tire contact on the existing shared field), a fixed particle cap and lifetime, and a closed mass ledger;
- one integrator (start with the existing CPU kernel for a small count or fix the GPU path to retain state) with per-particle size, velocity, terminal speed, curl force, world gravity and a ground/height/SDF collision;
- one render path that consumes GPU-resident particle state directly (billboard/SDF sprite or meshlet indirect), not a readback;
- optional `WorldField` snow load/wind sampling only as an input, not as a second authoring state.

The existing `continuum_vfx` compute kernel is close on data layout: 48-byte particles, 96-byte uniforms, 64-wide workgroups, alive-index compaction, 16-byte indirect args, CPU parity path. Its missing pieces for a snow slice are **retained GPU state, no per-step readback, a GPU consumer for indirect args, per-particle shape/size identity, a ledger connection and a measured budget**. [continuum_vfx.rs:25-170](../../crates/foreplay-render/src/continuum_vfx.rs#L25-L170) It does **not** need Niagara Fluid's grid or a new MPM solver.

## Tessera

### Call path, precisely

`TesseraClusterPipeline::execute_frame_plan` runs entirely on the calling thread:

1. `resident_pool.begin_frame()`.
2. `cull_nanite_two_pass_cpu(...)` → `NaniteTwoPassResult` (CPU).
3. `resident_pool.service_page_faults(...)` → page stream receipt (CPU structures).
4. `cull_vsm_dirty_clusters_cpu(...)` → shadow-cull plan (CPU).
5. `skin_nanite_clusters_cpu(...)` → skinned vertex data (CPU).
6. `workgraph.evaluate_workgraph_cpu(...)` → Velo/foliage/grass/Arbor plans (CPU).
7. Nested dielectric selection, Beer–Lambert transmittance.
8. Return counts, plan structs and `elapsed_ms`. [tessera.rs:1796-1859](../../crates/foreplay-render/src/tessera.rs#L1796-L1859)

There is no GPU device or queue parameter on the method. `TesseraFramePlan` contains no draw command, GPU buffer or pipeline handle. The DGF/visibility shader strings exist and are Naga-validated in tests, but that only proves they compile. The test `tessera_pipeline_orchestrates_dgf128_codec_streaming_vsm_and_workgraph` asserts DGF block count, a `bytes_per_triangle <= 3.5` bound, zero `uncompressed_vertex_vram_bytes`, one packed cluster and one visible foliage item; it does not read a pixel or issue a draw. [tessera.rs:2049-2165](../../crates/foreplay-render/src/tessera.rs#L2049-L2165)

```
MegawaveWorldRuntime::step (self-check/test) -> execute_frame_plan
  -> cull_nanite_two_pass_cpu -> service_page_faults -> cull_vsm_dirty_clusters_cpu
  -> skin_nanite_clusters_cpu -> evaluate_workgraph_cpu -> dielectric lookup
  -> TesseraFramePlan { counts, plans, elapsed_ms } -> last_tessera_plan
Editor model dock -> submit_tri_mesh_to_runtime_tessera -> register_cluster
  -> zero_copy_bridge.render_3d_into_native_texture(..., |_pass| {})
  -> TesseraSubmissionSummary stored for UI
No edge reaches a render pass, indirect draw, or swapchain submission from execute_frame_plan.
```

The editor helper encodes clusters and reports a summary. Its `zero_copy_bridge.render_3d_into_native_texture(device, queue, None, |_pass| {})` closure is empty; the real preview is the separate path-traced texture path. [polyamour_model.rs:3171-3194](../../crates/foreplay-editor/src/tabs/polyamour_model.rs#L3171-L3194)

### Codec and resident-byte accounting versus frame cost

- `DgfBlock128` is exactly 128 B and contains quantized **positions** and strip-encoded triangle connectivity. It does not carry normals, UVs, material IDs, motion vectors or material data. Those must be supplied by another representation. `uncompressed_vertex_buffer_bytes()` returns a constant `0` by construction; that is a definitional claim, not a measurement of the full geometry storage. [tessera.rs:103-121, 203-226](../../crates/foreplay-render/src/tessera.rs#L103-L121)
- `register_cluster` encodes into **both** `PackedClusterPool` (which quantizes color/UV/normal too) and `DgfBlockPool` (positions + topology). The PackedClusterPool has its own `headers`, `vertex_words` and `index_words`; these are not included in `dgf_bytes_per_triangle`. [tessera.rs:1737-1768](../../crates/foreplay-render/src/tessera.rs#L1737-L1768) · [nanite_cluster_codec.rs:232-248, 666-675](../../crates/foreplay-render/src/nanite_cluster_codec.rs#L232-L248)
- The frame plan also returns page-stream receipts, skinned vertices, workgraph results, etc.; its `elapsed_ms` is wall-clock CPU planning, not a GPU frame or raster cost. [tessera.rs:1673-1689, 1845-1859](../../crates/foreplay-render/src/tessera.rs#L1673-L1689)
- Total real cost would include DGF blocks, packed pool, source-asset copies, page/brick metadata, CPU plan arrays, skinned output, any material/visibility targets, shadow resources, uploads and eventual draws. None of those are totalled by the current metric. Do not use `bytes_per_triangle` as a VRAM claim.

### Decision for the snow path

**Narrow and freeze Tessera for snow.** Keep `DgfBlock128`/the GPU decode/visibility experiments if they are useful as unit-tested utilities or editor diagnostics, but remove Tessera from the snow architecture and do not add more variants to its 32.5k-line Nanite-family file set (excluding Tessera) until a single real draw path exists. If an agent later wants to revive it, the gate is one player frame that draws a snow-covered boulder through the GPU DGF path, compared with a legacy path at the same camera/light, plus actual p95 GPU/CPU time and peak resident bytes. Anything short of that is a test fixture, not a renderer.

## Nanite family in this engine

The live path is the `NaniteClusterCullerGpu` installed by `fluid_flux_pbr.rs`, not Tessera:

```
Mesh source → ClusterDagBuilder (≤128-tri clusters, 4 LOD levels)
           → pack_combined_cluster_scene
           → NaniteClusterCullerGpu for primary + shadow (GPU compute; packed cluster candidates → visible draw records + indirect args)
           → vs_nanite_pbr/vs_nanite_shadow vertex pulling (no vertex buffers)
           → hardware-raster PBR or shadow pipeline (`draw_indirect`)
```

Key evidence: `ClusterDagBuilder::build_with_config` and `NaniteClusterCullerGpu` at [fluid_flux_pbr.rs:1953-1976, 2096-2138](../../crates/foreplay-player/src/fluid_flux_pbr.rs#L1953-L1976); `vs_nanite_pbr`/`vs_nanite_shadow` pipelines without vertex buffers at [fluid_flux_pbr.rs:1724-1835](../../crates/foreplay-player/src/fluid_flux_pbr.rs#L1724-L1835); `draw_indirect` at [fluid_flux_pbr.rs:2426-2467](../../crates/foreplay-player/src/fluid_flux_pbr.rs#L2426-L2467). The culler's GPU API is in [nanite_cluster_gpu.rs:2795-3430](../../crates/foreplay-render/src/nanite_cluster_gpu.rs#L2795-L3430): build/cull pipelines, indirect args, readback of telemetry. The 128-tri limit matches UE's `NANITE_MAX_CLUSTER_TRIANGLES` (128) from UE `Shaders/Shared/NaniteDefinitions.h:22-26`.

This live path still differs from UE Nanite: it has no software/hardware split raster, no visibility-buffer material resolve, no cluster page/DAG streamer feedback in the draw loop, no Nanite assembler/tessellation, and no Lumen/ray-tracing integration. It is a **GPU-culled, vertex-pulled, hardware-raster cluster LOD**, a useful narrow step and not a Nanite parity claim.

What is *not* in a live frame (current evidence): `nanite_sw_raster`/`nanite_compressed_visbuf` (test/bench visual fixtures), `nanite_frame_graph`/`nanite_bvh_tile` (example/internal/test), `nanite_skinned_fastpath` (Tessera only), `nanite_dag_heuristics` and `nanite_breakthroughs` (Tessera/test), `nanite_metropolis_runtime` (module/tests only). `nanite_virtual_stream::ResidentClusterPool` is reused by an oxide page-cache module and `nanite_vsm_sparse_sdf::GpuSparseSdfTree` by terrain helpers; those are helper reuse, not drawn Nanite geometry.

## UE 5.9 Niagara and NiagaraFluids: reference findings

### Runtime model and stages

The source itself documents the async sequence at the top of `NiagaraSystemSimulation.cpp`: game-thread `Tick_GameThread` enqueues concurrent simulation ticks, `Tick_Concurrent` enqueues per-instance concurrent ticks in batches; spawn has its own `Spawn_GameThread`/`Spawn_Concurrent` path. [UE source: `Engine/Plugins/FX/Niagara/Source/Niagara/Private/NiagaraSystemSimulation.cpp:26-38`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Private/NiagaraSystemSimulation.cpp#L26-L38) · [functions at `:1529-1598`, `:1824-1925`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Private/NiagaraSystemSimulation.cpp#L1529-L1598)

Within an instance, `FNiagaraSystemInstance::Tick_Concurrent` iterates `GetEmitterExecutionOrder`, calls each emitter's `PreTick`, then `Tick`; GPU emitters contribute a GPU tick that is submitted on finalize. `FinalizeTick_GameThread` runs data-interface post-tick and `GenerateAndSubmitGPUTick` when needed. [UE source: `.../Private/NiagaraSystemInstance.cpp:2675-2755`, `:2854-2905`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Private/NiagaraSystemInstance.cpp#L2675-L2755)

For a CPU emitter, `FNiagaraEmitterInstanceImpl::Tick` first simulates existing particles through the Update VM context, then spawns regular and event-spawned particles through Spawn scripts, then executes event handlers. Event spawns are placed at half the tick interval in the code (`InterpSpawnStart = DeltaSeconds * 0.5`). [UE source: `.../Private/NiagaraEmitterInstanceImpl.cpp:1234-1800`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Private/NiagaraEmitterInstanceImpl.cpp#L1234-L1800)

For a GPU emitter, the game-thread side packs `FNiagaraGpuSpawnInfo` (including spawn counts and group start indices), updates constants and returns; the render/game finalize path submits the GPU tick. The render-thread `FNiagaraGpuComputeDispatch` processes `FNiagaraSystemGpuComputeProxy` entries per tick stage, builds `FNiagaraGpuDispatchGroup`/`FNiagaraGpuDispatchInstance` objects, and iterates per-simulation-stage records (StageIndex, IterationIndex, DispatchArgs) before running RDG compute passes in `DispatchStage`. [UE source: `.../Private/NiagaraEmitterInstanceImpl.cpp:1400-1528`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Private/NiagaraEmitterInstanceImpl.cpp#L1400-L1528) · [`.../Private/NiagaraGpuComputeDispatch.cpp:386-516, 900-940, 1483-1525`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Private/NiagaraGpuComputeDispatch.cpp#L900-L940)

A **generic simulation stage** selects an `IterationSource` (particles or a data interface), a `NumIterations` (with optional attribute binding), an enable binding, an optional particle-state subset range, and a data interface; it runs the stage in sequence for the set iterations. `bGpuDispatchForceLinear`/custom thread-group counts exist. [UE source: `.../Public/NiagaraSimulationStageBase.h:66-135`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Public/NiagaraSimulationStageBase.h#L66-L135)

**Implication for Foreplay:** one can implement a small stateless stage list (spawn, force, drag/curl, update age/lifetime, write render attributes) without a graph editor. Niagara's own 5.9 **stateless emitter** path is closer to that: `UNiagaraStatelessEmitter` owns an array of `UNiagaraStatelessModule` objects, including concrete `CurlNoiseForce`, `Drag`, `GravityForce`, `ShapeLocation`, `SpriteFacingAndAlignment`, `SubUVAnimation` and mesh/sprite rotation modules; each module contributes `BuildEmitterData`/shader parameter methods. [UE source: `.../Internal/Stateless/NiagaraStatelessEmitter.h:29-226`; `.../Internal/Stateless/Modules/`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Internal/Stateless/NiagaraStatelessEmitter.h#L29-L226)

The full graph translation/compilation path lives in the **NiagaraEditor** plugin (`NiagaraHlslTranslator`, `FHlslNiagaraCompiler`, `CompileScriptVM`, etc.), producing compiled data consumed at runtime. [UE source: `Engine/Plugins/FX/Niagara/Source/NiagaraEditor/Private/NiagaraCompiler.h:33-50`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/NiagaraEditor/Private/NiagaraCompiler.h#L33-L50) Do not port editor translator or visual graph machinery for snow. Use a fixed typed module list; reserve a general graph compiler for a later, separate product decision.

### Persistent state, IDs and data channels

- `FNiagaraDataSet` maintains `CurrentData` and `DestinationData`, calls `BeginSimulate`/`EndSimulate`, and swaps buffers; its buffer pool retains a current and previous buffer. It conditionally requires persistent IDs (`CompiledData->bRequiresPersistentIDs`), has a CPU free-ID table and spawned-ID table and a GPU free-ID buffer plus GPU ID-to-index table. [UE source: `.../Classes/NiagaraDataSet.h:268-416`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Classes/NiagaraDataSet.h#L268-L416) On the GPU path, `FNiagaraGpuComputeDispatch::DispatchStage` sets the persistent ID free-list SRV parameter and spawn count for the stage. [`.../Private/NiagaraGpuComputeDispatch.cpp:1600-1640`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Private/NiagaraGpuComputeDispatch.cpp#L1600-L1640)
- The emitter lifecycle stores spawn count, execution state, per-emitter random seed and instance seed, total spawned count and age; CPU particle data is a structure-of-arrays buffer, with previous buffers used for interpolation. [UE source: `.../Classes/NiagaraEmitterInstance.h:60-110, 160-235`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Classes/NiagaraEmitterInstance.h#L60-L110)
- **Data Channels** are named, typed payload channels between game code, Blueprints and Niagara systems, CPU and/or GPU. Game-level data is LWC AoS; Niagara simulation data is SWC SoA. A channel can expose current-frame data (zero latency but requires writer→reader tick order) or previous-frame data (one-frame latency, no order dependency). Both CPU and GPU data interfaces can read/write channels. [UE source: `.../Public/NiagaraDataChannel.h:1-35`; `.../Public/NiagaraDataChannelData.h:115-135`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Public/NiagaraDataChannel.h#L1-L35)
- **SimCache** captures frame-indexed system and emitter buffers, including optional data-interface data, with attribute modes All / RenderingOnly / ExplicitAttributes, optional interpolation and rebase settings. The runtime exposes read functions for position/vector/color/ID/quaternion attributes by emitter and frame index, and can be ticked directly in the instance (`SimCacheTick_GameThread`). The separate `NiagaraSimCaching` plugin is the Sequencer cache-track UI/recorder. [UE source: `.../Classes/NiagaraSimCache.h:19-135, 203-223`; `.../Private/NiagaraSimCache.cpp`; `Engine/Plugins/FX/NiagaraSimCaching/Source/.../MovieSceneNiagaraCacheTrack.h`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Classes/NiagaraSimCache.h#L19-L135) **Use:** deterministic snow-reference capture and comparison asset, not an always-on gameplay dependency.

### Scalability and culling

`FNiagaraScalabilityState` is explicit about why a component was culled: distance, instance count, visibility, global budget. `UNiagaraEffectType` carries per-quality system scalability settings (cull distance, max instances, pre-cull by view frustum), update frequency (spawn-only, low/medium/high, continuous), a significance handler (distance or age) and a cull reaction (deactivate, deactivate-and-resume, pause, etc.). The scalability manager computes significance and applies scaled settings at the configured frequency. [UE source: `.../Public/NiagaraScalabilityState.h:11-78`; `.../Classes/NiagaraEffectType.h:189-263, 365-444`; `.../Private/NiagaraScalabilityManager.cpp:256-555`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Public/NiagaraScalabilityState.h#L11-L78)

**Implication:** our precipitation needs a similar explicit cull reason/budget model (distance and pixel size, plus max near haze count), not only one `density` scalar. `FNiagaraScalabilityState` is a good naming/observability precedent.

### Renderers

| Niagara renderer | Source-visible contract | Snow/VFX use |
|---|---|---|
| Sprite | `Alignment` (automatic, unaligned, velocity-aligned, custom), `FacingMode` (camera, camera plane, custom vector, camera position, distance blend), pivot in UV space, SubImageSize/blend, sort mode (+sort-only-when-translucent), translate/previous-frame data. [UE source: `.../Public/NiagaraSpriteRendererProperties.h:17-65, 174-287`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Public/NiagaraSpriteRendererProperties.h#L17-L65) | **Snow is unaligned + per-particle rotation; rain is velocity-aligned.** This is directly appliable. |
| Sprite pixel coverage | `ENiagaraRendererPixelCoverageMode` has automatic/disabled and enabled modes with RGB, RGBA, A or no color adjustment. [UE source: `.../Public/NiagaraSpriteRendererProperties.h:65-83`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Public/NiagaraSpriteRendererProperties.h#L65-L83) | A better modern analogue for "responsive AA" on tiny translucent flakes. Use for the subpixel snow transfer rather than relying on TAA. |
| Mesh | Mesh list, material overrides, mesh flipbook, sort mode, facing modes (default/local transform, velocity, camera position, camera plane), pivot/locked axis, per-particle scale/rotation etc. `UNiagaraMeshRendererProperties` also exposes mesh index/SubImage. [UE source: `.../Public/NiagaraMeshRendererProperties.h:25-46, 202-305, 331-436`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Public/NiagaraMeshRendererProperties.h#L25-L46) | Near clump/aggregate meshes use explicit own rotation/scale. Do not make them velocity-aligned by default. |
| Ribbon / light / volume | Ribbon renderer exposes curve/tessellation (`TessellationFactor=16`, `TessellationAngle=15` by default), material and per-particle bindings; light and volume renderers exist with their own materials and volume resolution/world-space size bindings. [UE source: `.../Private/NiagaraRibbonRendererProperties.cpp:60-85`; `.../Public/NiagaraVolumeRendererProperties.h:86-146`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Private/NiagaraRibbonRendererProperties.cpp#L60-L85) | Mostly out of snow scope. Volume renderer is a candidate for local powder mist, not falling snowfield. |
| NiagaraNanite | The `Nanite Renderer` consumes Niagara particle data and populates GPU Scene instance transforms/custom floats for static-mesh instances; it has position/rotation/scale/previous and mesh-index/mesh-list bindings, CPU or GPU instance update. [UE source: `Engine/Plugins/FX/NiagaraNanite/Source/NiagaraNanite/Internal/Renderer/NiagaraNaniteRendererProperties.h` and `.../Private/Renderer/NiagaraRendererNanite.cpp:119-225`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/NiagaraNanite/Source/NiagaraNanite/Private/Renderer/NiagaraRendererNanite.cpp#L119-L225) | Snow hero clumps could use this architecture (simulation → GPU Scene instances → Nanite mesh), but our `nanite_cluster_gpu` is the live analogue. No need to call it "NiagaraNanite" or add a Nanite dependency to the ambient precip pass. |

### Collision, SDF and ray tracing

- The **Collision Query** data interface declares sync and async CPU queries and a GPU scene-depth query; it requires the global distance field and depth buffer. [UE source: `.../Classes/NiagaraDataInterfaceCollisionQuery.h:26-60`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Classes/NiagaraDataInterfaceCollisionQuery.h#L26-L60)
- **AsyncGpuTrace** is explicitly documented as “latent (delayed 1 frame) traces against the scene for GPU simulations”; it exposes `MaxTracesPerParticle`, `MaxRetraces` and a provider choice. The provider enum is Default / HWRT / GSDF / None. [UE source: `.../Classes/NiagaraDataInterfaceAsyncGpuTrace.h:14-55`; `.../Public/NiagaraSettings.h:92-105`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Classes/NiagaraDataInterfaceAsyncGpuTrace.h#L14-L55)
- The Occlusion data interface is GPU-only and reads depth/cloud-volumetric textures; it is not a world collision solver. [UE source: `.../Classes/NiagaraDataInterfaceOcclusion.h:10-55`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/Niagara/Source/Niagara/Classes/NiagaraDataInterfaceOcclusion.h#L10-L55)

**Implication:** use CPU/analytic ground and heightfield/SDF collision for the cheap snow field. Reserve near-pool ray/SDF traces for hero collisions with declared latency; don't sell async GPU traces as exact instantaneous collisions. Our `ContinuumEmitterConfig` currently has only an analytic sphere SDF + floor + water plane, not a general scene SDF. [continuum_vfx.rs:156-203](../../crates/foreplay-render/src/continuum_vfx.rs#L156-L203)

### NiagaraFluids

The audited 5.9 installation has **530 `.uasset` files and only 2 C++/header files** in `Engine/Plugins/FX/NiagaraFluids` (plus two shader include files). The actual shapes of its grid stages are in content graphs (e.g. `Content/Modules/Grid3D/Grid3D_AdvectVector`, `Grid3D_ComputeCurl`, `Grid3D_ComputeDivergence`, `Grid3D_ComputeGradient`) and `Shaders/NiagaraFluids.ush`; there is no standalone C++ fluid solver in the plugin to port. The earlier [ChaosFlesh/vehicles/NiagaraFluids audit](../ports/ue59-chaos-flesh-vehicles-niagara-blast/01_feature_audit.md) already mapped the grid module family and documented the Foreplay physics MAC-grid implementation. [local source: `Engine/Plugins/FX/NiagaraFluids/Content/Modules/Grid3D/`, `Source/NiagaraFluids/`, `Shaders/NiagaraFluids.ush`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Plugins/FX/NiagaraFluids)

Conclusion: for snow, NiagaraFluids adds little beyond local powder/mist maybe. The real port already exists in `foreplay-physics::fluid_buoyancy` and is test-backed; do not treat `continuum_vfx`'s much simpler gas shader of the same name as completed NiagaraFluids parity.

## UE 5.9 Nanite: pipeline, exclusions, and a fair comparison

### Pipeline observed in source

1. **Builder/data model.** Nanite geometry is built into clusters (UE constants: 128 triangles, 256 vertices) and a hierarchy with streaming pages/root pages. `Shaders/Shared/NaniteDefinitions.h:22-26` sets the cluster limits; `NaniteDefinitions.h:313` has per-level culling arg arrays. `FStreamingManager` holds root-page info, cluster page data and a priority-request stream; it can request pages, process installed/uninstalled pages, and reclaim ray-tracing CLAS pages. [UE source: `Engine/Source/Runtime/Engine/Public/Rendering/NaniteStreamingManager.h:56-335`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Source/Runtime/Engine/Public/Rendering/NaniteStreamingManager.h#L56-L335)
2. **Per-view culling traversal.** `NaniteHierarchyTraversal.ush` walks a BVH frontier of candidate nodes, outputs cluster-cull indirect args, then culls clusters; `NaniteCulling.ush` packs candidate-node view/instance/node/flags. [UE source: `Engine/Shaders/Private/Nanite/NaniteHierarchyTraversal.ush:50-120`; `NaniteCulling.ush:18-70`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Shaders/Private/Nanite/NaniteHierarchyTraversal.ush#L50-L120)
3. **Primary-view schedule.** `FDeferredShadingSceneRenderer::RenderNanite` initializes a visibility-buffer raster context, sets a two-pass occlusion culling config (`bTwoPassOcclusion`, `bUpdateStreaming`, `bPrimaryContext`), creates the Nanite renderer (`Nanite::IRenderer::Create`), calls `DrawGeometry` and `ExtractResults`, then emits depth targets for the base pass. [UE source: `.../Private/DeferredShadingRenderer.cpp:1350-1450, 1660-1715`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Source/Runtime/Renderer/Private/DeferredShadingRenderer.cpp#L1350-L1450)
4. **Raster modes.** `ERasterScheduling` has `HardwareOnly`, `HardwareThenSoftware` (large triangles hardware, small compute) and `HardwareAndSoftwareOverlap`; raster context outputs either visibility buffer (ID+depth) or depth only. The source exposes `bComputeRasterization`/programmable-raster CVars. [UE source: `.../Private/Nanite/NaniteCullRaster.h:25-66`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Source/Runtime/Renderer/Private/Nanite/NaniteCullRaster.h#L25-L66)
5. **Material resolve.** `DispatchBasePass` takes the visibility results and dispatches material work (including programmable-raster, displacement and translucency variants). The base pass calls it from `RenderBasePassInternal`; the extended base-pass shading dispatch lives in `NaniteShading.cpp`. [UE source: `.../Private/BasePassRendering.cpp:1392-1425`; `.../Private/Nanite/NaniteShading.cpp:1874`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Source/Runtime/Renderer/Private/BasePassRendering.cpp#L1392-L1425)
6. **Feedback and streaming.** The cull context can set `NANITE_RENDER_FLAG_OUTPUT_STREAMING_REQUESTS`; `Nanite::GStreamingManager.GetStreamingRequestsBuffer` is bound as a UAV to the culling pass. `NaniteStreamOut.cpp` builds the request/queue passes and reads the hierarchy and cluster page SRVs. [UE source: `.../Private/Nanite/NaniteCullRaster.cpp:4187-4564`; `.../Private/Nanite/NaniteStreamOut.cpp:50-503`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Source/Runtime/Renderer/Private/Nanite/NaniteCullRaster.cpp#L4187-L4564)
7. **Translucency and deformation.** 5.9 has a separate `NaniteTranslucency.cpp` path (AVBOIT extinction + translucent renderer using a Nanite translucency vertex factory) and a `NaniteVertexDeformation.ush`/tessellation path; these are additional passes, not free. [UE source: `.../Private/Nanite/NaniteTranslucency.h:1-80`; `.../Private/Nanite/NaniteShading.cpp:830-957`](file:///Users/Shared/Epic%20Games/UE_5.9/Engine/Source/Runtime/Renderer/Private/Nanite/NaniteTranslucency.h#L1-L80)

### What is relevant to snow

**Snowflakes:** not a good Nanite target. Millions of tiny translucent, thin, moving flakes are a particle/sprite problem with tight per-particle shape LOD. Nanite's strengths are triangle-density reduction and GPU-driven cluster visibility on solid surfaces; a 1–12 mm flake at typical distance is subpixel to a few pixels. Adding cluster hierarchy/streaming and visibility resolution for it adds machinery without solving the silhouette/coverage problem.

**Snow-covered receivers:** relevant later. Rocks, rails, terrain outcrops, bark and caps benefit from cluster LOD and screen-error-driven simplification so snow-loaded silhouettes stay detailed without authoring LODs. The `fluid_flux_v2` live path is the closest usable foundation and already passes `draw_indirect` real frames—unlike Tessera. Use it on a snow-covered boulder only after the snow look has advanced; report actual p95 GPU/CPU and residency.

**Not a direct fit without design:** translucent ice/snow layers (UE uses an AVBOIT pass and separate factory; our path has no such integration), runtime tessellation/displacement (helpful for caps, not needed for flakes), world-position-offset/skinning (extra vertex passes; useful for loaded branches later), and Nanite's editor/builder content pipeline (we cannot import assets or code from Epic). Nanite does not own snow depth/contact/physics or wind transport.

## Capability/exclusion matrix

| Need | What UE/Niagara shows | This checkout's current evidence | Decision |
|---|---|---|---|
| Ambient snow with visible crystal silhouettes | Separate sprite renderer; alignment modes; pixel-coverage modes; stateless modules | `atmosphere` static shader only (validation), no live caller | Build the shared precipitation pass; use procedural SDF LOD. |
| Persistent local powder/vapor | Niagara simulation stages + data channels + renderer separation | `continuum_vfx` compute has curl/drag/collision/indirect data but per-step readback and no draw consumer; `ContinuumWorld` mostly dormant | First use existing clump pool; a bounded pool only after retained-GPU-state work. |
| Snow-covered mesh detail | Nanite clusters, hierarchy, GPU cull, streaming, SW/HW raster, visibility/material resolve | Live `nanite_cluster_gpu` culling + vertex pull + indirect in `fluid_flux_v2`; Tessera CPU plan only | Use existing live cluster path; freeze Tessera. |
| Accumulation, compaction, snow mass | No UE snowpack authority; our seasonal/shared field owns it | Mass-conserving `SnowpackField` + Rainline shared field/contact trails | Keep as owner. Do not import Niagara or shader accumulation as depth authority. |
| Small-tiny translucent flakes | Sprite pixel-coverage adjustments and alignment; avoid TAA loss | Current snow is a ribbon-style sprite; no procedural flake geometry | Priority one. |
| Near collisions | CPU colliders, async GPU trace (one-frame delayed), GSDF/HWRT, scene depth | Analytic sphere/ground/water only in `ContinuumEmitterConfig` | Add height/SDF only for a small hero pool; never for far snow. |
| Scale/visibility control | Niagara scalability state with explicit cull reason, effect type, max instances, significance | no comparable per-instance cull-reason/budget telemetry in the audited snow path | Add explicit budget/LOD counters for precipitation. |
| Deterministic cinematics | SimCache frames/attributes/DI data, optional interpolation and rebase | Existing snow journal/reopen is good; no precipitation capture | Add precipitation capture fixture; use our own serialization/receipts. |

## Duplicate/retirement list

Prioritized; none are deletes performed by this read-only audit.

| Priority | Candidate | Action after tests/migration |
|---:|---|---|
| 1 | `foreplay-player::nanite_metropolis_runtime` | **Retire** unless a caller/asset shows it in a frame. It is currently module/tests only; a second unused Nanite runtime under another name is the exact pattern to stop. |
| 2 | Tessera `execute_frame_plan` as a "render" path | **Freeze**; stop citing it as drawing. Retain only as planner/benchmark. If no GPU draw is built, narrow Tessera to DGF codec + utilities and retire the overlapping runtime fields. |
| 3 | `foreplay-render::continuum_vfx::NiagaraGasGrid3D` | **Rename** to a distinct gas-look helper and keep the physics MAC-grid owner as the only `NiagaraGasGrid3D`; freeze the renderer duplicate for snow. |
| 4 | Unstepped Tier 1/Tier 2 claims in `continuum.rs` docs and `ContinuumWorld` orchestrator | **Correct contract**: mark `new` CPU Tier 2 / `flip_gpu=None`; don't present tiers as live. If no caller installs a solver, move orchestrator to tests/examples or remove from the public feature map. |
| 5 | `nanite_sw_raster` / `nanite_compressed_visbuf` / `nanite_frame_graph` / `nanite_bvh_tile` / `nanite_skinned_fastpath` | **Narrow/freeze**. They are unproven GPU draw paths; keep only if a concrete consumer is added. They are not part of the live `fluid_flux_v2` path. Do not start a second cluster runtime like Nanite Metropolis. |
| 6 | `ContinuumFluidBridge` / `ContinuumFluxBridge` aliases and `ChronosEmitter64`/`spectral swarm` in the stepped claim | **Freeze/migrate**. Adapters are not new owners; chronos/swarm evaluation has no caller outside its module. |
| 7 | `foreplay-physics::fluid_buoyancy::NiagaraGasGrid3D` vs renderer duplicate | Keep the physics MAC-grid implementation for real gas; delete/rename the duplicate name after nothing consumes it. |

## Recommended next snow vertical slice

**P0 — ambient precip, no Continuum/Tessera dependency (next visible win).**

Implement the shared precipitation pass from the snow report: one weather snapshot; camera-wrapped stateless volume; unaligned procedural snow flakes with pixel-footprint LOD (splat → sixfold star → branch SDF → optional hero), rain velocity-aligned with size distribution/terminal speed/exposure, soft depth, max near population, optional lens drop. Add a capture fixture and a per-stage p50/p95 receipt. Use the existing snow field and materials without modifying them. Do not add Niagara graph infrastructure. Start no Nanite/Tessera work.

**P1 — one local snow event with the existing owner.**

Boot/contact snow dust or a tire clump burst through the existing shared field/clump pool; use a closed mass ledger. Only if the particle look needs more, retain GPU state for a small `continuum_vfx` pool (fix readback + connect indirect to a render pipeline) and gate ≤0.3 ms GPU / ≤0.1 ms CPU p95 on the Apple M5 target. Do not initialize `ContinuumWorld` for snow.

**P2 — snow-covered receiver via the live cluster path.**

Only after P0/P1 pass: load one snow-covered boulder or rail into `fluid_flux_pbr`'s live cluster culler; compare to the normal instanced path, inspect `draw_indirect` output and capture. Report actual p95 frame and residency, not DGF bytes. Keep Tessera frozen.

**P3 — research ports, one at a time.**

Fluid/FP etc. can be benchmarked against the offline MPM/Houdini fixtures from the snow report. Do not let these block the snow visual pass.

## Verification and remaining unknowns

### Receipt run

- Command: `cargo test --locked --offline -p foreplay-render --lib tessera_pipeline_orchestrates_dgf128_codec_streaming_vsm_and_workgraph -- --nocapture`
- Result: `1 passed; 0 failed; 0 ignored; 0 measured; 640 filtered out; finished in 0.01s`; test finished compiling in 6m51s. It asserts DGF block count, `bytes_per_triangle <= 3.5`, zero uncompressed VBO bytes, one packed cluster and one visible foliage item. **It is not a render test.** Build warnings in the concurrent `precipitation.rs` file are unrelated to this audit.
- `rg` call-path queries and source hashes are recorded in [the optional evidence directory](evidence/niagara-continuum-nanite-tessera-rea/) (if present).

### Unknowns / not measured

- No native frame timing was run for Continuum's Tier 0 readbacks, `fluid_flux_v2`', or Niagara/Nanite (UE). The 7.47 MB/step calculation is from exact struct sizes and constants, not a profiler.
- The actual p95 of `fluid_flux_v2`'s live Nanite path is not measured here; its presence and draw call are observed in source. Exact frame counts require a runtime capture.
- NiagaraFluids modules are mostly `.uasset` content. Their graphs were not fully decoded here; the existing audit's High-level description and the shader includes were used. Treat the prior audit as supporting, not independently re-verified for every node.
- This audit does not claim that no `Tessera` pixel is ever produced by any future/unseen caller; it shows there is no current `draw_indirect`/render call in the audited call graph and no live caller. Any contrary claim needs a frame capture showing the path.
- Exact UE source license terms govern all Epic files; no Epic source or content has been copied. This audit is descriptive only.
- Which of the live `fluid_flux_v2` cluster path's hardware raster and LODs should be reused for snow receivers is a next experiment, not a settled design.

## Source map

**Engine (this checkout).** [continuum.rs](../../crates/foreplay-render/src/continuum.rs) · [continuum_vfx.rs](../../crates/foreplay-render/src/continuum_vfx.rs) · [tessera.rs](../../crates/foreplay-render/src/tessera.rs) · [nanite_cluster_gpu.rs](../../crates/foreplay-render/src/nanite_cluster_gpu.rs) · [nanite_cluster_codec.rs](../../crates/foreplay-render/src/nanite_cluster_codec.rs) · [nanite_virtual_stream.rs](../../crates/foreplay-render/src/nanite_virtual_stream.rs) · [nanite_compressed_visbuf.rs](../../crates/foreplay-render/src/nanite_compressed_visbuf.rs) · [nanite_sw_raster.rs](../../crates/foreplay-render/src/nanite_sw_raster.rs) · [nanite_vsm_sparse_sdf.rs](../../crates/foreplay-render/src/nanite_vsm_sparse_sdf.rs) · [gpu_particles_advanced.rs](../../crates/foreplay-render/src/gpu_particles_advanced.rs) · [fluid_flux_pbr.rs](../../crates/foreplay-player/src/fluid_flux_pbr.rs) · [fluid_flux_v2.rs](../../crates/foreplay-player/src/bin/fluid_flux_v2.rs) · [megawave_runtime.rs](../../crates/foreplay-player/src/megawave_runtime.rs) · [main.rs](../../crates/foreplay-player/src/main.rs) · [arbor_showcase.rs](../../crates/foreplay-player/src/arbor_showcase.rs) · [hydrated ravine](../../crates/foreplay-player/src/hydration/ravine.rs) · [editor model dock](../../crates/foreplay-editor/src/tabs/polyamour_model.rs) · [fluid_buoyancy.rs](../../crates/foreplay-physics/src/fluid_buoyancy.rs) · [snow report](rain-snow-powder-realism.md) · [plan](niagara-continuum-nanite-tessera-rea-plan.md).

**UE 5.9 files read (paths relative to `/Users/Shared/Epic Games/UE_5.9/Engine`).** `Build/Build.version`; `Plugins/FX/Niagara/Source/Niagara/{Private/Public,Classes,Internal/Stateless}`: `NiagaraSystemSimulation.cpp`, `NiagaraSystemInstance.cpp`, `NiagaraEmitterInstanceImpl.cpp`, `NiagaraGpuComputeDispatch.cpp`, `NiagaraDataSet.h`, `NiagaraEmitterInstance.h`, `NiagaraSimulationStageBase.h`, `NiagaraDataChannel.h`, `NiagaraDataChannelData.h`, `NiagaraSimCache.h`, `NiagaraScalabilityState.h`, `NiagaraEffectType.h`, `NiagaraScalabilityManager.cpp`, `NiagaraSpriteRendererProperties.h`, `NiagaraMeshRendererProperties.h`, `NiagaraRibbonRendererProperties.cpp`, `NiagaraVolumeRendererProperties.h`, `NiagaraDataInterfaceCollisionQuery.h`, `NiagaraDataInterfaceAsyncGpuTrace.h`, `NiagaraDataInterfaceOcclusion.h`, `NiagaraSettings.h`, `NiagaraStatelessEmitter.h` and stateless module headers; `Plugins/FX/NiagaraEditor/Private/NiagaraCompiler.h`; `Plugins/FX/NiagaraFluids/Content` + `Shaders/NiagaraFluids.ush`; `Plugins/FX/NiagaraNanite/Source/NiagaraNanite/.../NiagaraNaniteRendererProperties.h`, `NiagaraRendererNanite.cpp`; `Plugins/FX/NiagaraSimCaching/Source/.../MovieSceneNiagaraCacheTrack.h`; `Source/Runtime/Renderer/Private/DeferredShadingRenderer.cpp`; `.../Renderer/Private/Nanite/NaniteCullRaster.h/.cpp`, `NaniteShading.cpp`, `NaniteTranslucency.h/.cpp`, `NaniteStreamOut.cpp`; `Shaders/Private/Nanite/NaniteHierarchyTraversal.ush`, `NaniteCulling.ush`, `NaniteVertexDeformation.ush`; `Shaders/Shared/NaniteDefinitions.h`; `Source/Runtime/Engine/Public/Rendering/NaniteStreamingManager.h`.
