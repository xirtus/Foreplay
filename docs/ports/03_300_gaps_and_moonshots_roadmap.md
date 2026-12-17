# Foreplay Engine — Master Gap Encyclopedia, Lean Reinvention & Moonshot Roadmap (`#001–#320`)

> **Owner Artifact:** Track 16A Architecture & R&D Encyclopedia  
> **Engine Root:** `/Users/xmacbookm5/Projects/sexlife/Foreplay`  
> **Baseline Audited:** Waves 1–15 COMPLETE (`24` crates: `17 MPL-2.0` runtime + `7 GPL-3.0-only` tooling/editor/export/verifier; `105/105` adversarial `foreplay-verifier` suites; `8` playable `.fscn` slices; `~130+ GB` UE packs scraped).  
> **Brutal Honesty Audit:** While Waves 1–15 built extraordinary architectural breadth across `24` crates, several next-gen modules (`lumen_zero.rs`, `velo_cluster.rs`, `visbuf_pipeline.rs`, `neural_microframe.rs`, `bobbin_jit.rs`, `console_magic.rs`, `vram_lean.rs`, `feel_autotuner.rs`, `prover_10kx.rs`, `acoustic_raytrace.rs`, `sexos_runtime.rs`) currently exist as **deterministic CPU reference scaffolds or unit-tested contracts** rather than live end-to-end WGSL GPU compute pipelines, real SIMD/AVX2/NEON batch kernels, real binary JIT codegen, or live SexOS syscall bindings. Furthermore, **82% of UE 5.9's built-in 961 plugins & C++ runtime**, **88% of `j3games`'s ~107+ local games**, and **85% of sibling SexOS/Soma/Klank/PMS/Moan capabilities** remain unmined!

---

## 1. Executive Codebase Exhaustion Scorecard

| Source Category | On-Disk Inventory Verified | % Mined | % Remaining | Remaining Goldmine & Immediate Action |
| :--- | :--- | :---: | :---: | :--- |
| **(a) Downloaded UE Marketplace / Fab Packs** | `~130+ GB` scraped + `MyProject/Plugins` (`AthenaAI`, `CrowdSim`, `NPCEyes`, `WorldDir`, `Multipla`) + paused `City Sample` (`100 GB`) & `Electric Dreams Env` (`54 GB`) | **95%** | **5%** | Only paused `City Sample` (100 GB) & `Electric Dreams Env` (54 GB) media/PCG scraping + minor `MyProject` `Multipla` edge cases remain. |
| **(b) UE 5.9 Built-In Plugins & C++ Runtime + UE 4.27** | `/Users/Shared/Epic Games/UE_5.9` (`45 GB`, **`961` `.uplugin` files** + `Engine/Source/Runtime/*`) + `UE_4.27` (`21 GB`, `BlastPlugin`, `ApexDestruction`, `AlembicImporter`) | **18%** | **82%** | **Massive unmined C++ goldmine:** `MegaLights`, `Substrate`, `Lumen`, `VirtualShadowMaps`, `HairStrands`, `HeterogeneousVolumes`, `MaterialCache`, `AVBOIT`, `VariableRateShading`, `Mutable`, `GaussianSplat`, `ControlRig`, `DeformerGraph`, `MLDeformer`, `ACLPlugin`, `RigLogic`, `ChaosVehicles`/`Flesh`/`Cloth`, `NiagaraFluids`, `Harmonix`, `Metasound`, `Iris`, `ReplicationGraph`, `NNE`, `LearningAgents`, `MassEntity`, `DaySequence`, `AutoRTFM`, `StateStream`. |
| **(c) `j3games` Local Games Archive** | `/Users/xmacbookm5/Projects/j3games` (**`93`** top-level dirs + **`28`** sub-projects inside `onslaught-shooter` ≈ **`120`** projects total) | **12%** | **88%** | **Huge unmined gameplay & rendering library:** `raingame`, `rosebud`, `spider-city`, `liquidcraft`, `planecrash2`, `slowroads`, `submariner`, `stereopolis`, `xirtus-humankit`, `xmetaspace`, `xverse`, `valleygirlofdeath`, `zendrive`, `mendalhop`, `suprasurfer` barrel redesign, `onslaught-shooter/*` (`heatsink`, `gigacity`, `powder-rush`, `luminous-garden`). |
| **(d) External Rust Ports & Decomps** | `skate2`, `horizon`, `rrt2-decomp`, `z-rust`, `nxrs`, `reone`/`kotor-coop`, `dx-rust`, `melee-pc`, `reburn3`, `libsm64`, `openkumite`, `sculta`, `ntc` | **65%** | **35%** | Deeper `veloren` voxel/climate networking, `n64recomp` microcode-to-WGSL lifting, `OpenTTD` path-signals, `Factorio` circuit/fluid networks, `OpenMW` full record graph, `idTech` PVS/BSP baking. |
| **(e) Sibling SexOS / Soma / PMS / Klank / Moan / Polyamour / SexChips** | `/Users/xmacbookm5/Projects/{Sex, SexChips, soma, pms-physicalmodelingsynthesis, Klank, polyamour}` | **15%** | **85%** | **Unwired native superpowers:** `Klank` zero-alloc modal percussion, `PMS` waveguide strings/brass, `Moan` vocal/phoneme DSP, `Sex` SASOS PKU views & `drag-vmm` & `sex-3d` CAD/compositor, `SexChips` Armv9/RV64/Apple HAL, `soma` LoRA sleep-consolidated micro-brains. |

---

## 2. 24-Crate Workspace AAA Gap & V2 Upgrade Summary

| Crate | License | Current Baseline (Waves 1–15) | Primary AAA Gaps & V2 Reinvention Targets |
| :--- | :--- | :--- | :--- |
| `foreplay-ir` | `MPL-2.0` | Canonical `IrScene`, 63-node catalog, 10 `EditorCommand`s, `.fscn` | Add transaction/AutoRTFM delta ops, `Substrate` material graphs, `DaySequence`/multi-world portal schema, `3DGS` splat nodes, binary delta patching (`#005`, `#263`, `#311`). |
| `foreplay-assets` | `MPL-2.0` | `.glb` loader, `.bvh`, `ModOverlayVfs`, 6-dialect mannequins | Add `ACLPlugin` variable-bitrate track compression, `RigLogic` DNA facial rigs, `Mutable` runtime garment/mesh surgery, `gaze-core` contact-sheet triage (`#037`, `#038`, `#057`, `#157`). |
| `foreplay-core` | `MPL-2.0` | Bevy `0.20.1` `SceneTree`, `locomotion_crafter`, `mass_city`, `spatial_bubble_rollback` | Add true SIMD SoA batch kernels, `MassEntity` chunked fragments, `SignificanceManager`, true `CoW` multiverse world forking, `ControlRig` FBIK/SplineIK (`#025`, `#085`, `#179`, `#263`). |
| `foreplay-abilities` | `MPL-2.0` | Canonical GAS, `chooser`, `duel`, `cyberware`, `fighter3d` | Add `GameplayTargetingSystem` async probes, `InteractionInterface` arbitration, `AutoRTFM` rollback hooks, karma-branched power trees (`#079`, `#080`, `#084`, `#143`). |
| `foreplay-ai` | `MPL-2.0` | Utility, HTN, GOAP, ORCA, `StateTree`, `SmartObjects`, `tactical_hotswap` | Add `LearningAgents` PPO/imitation RL policies, `Soma` `< 2 MB` INT4 WGSL micro-brains + sleep consolidation, MCTS world-forking combat AI, bystander rain/shelter AI (`#089`, `#093`, `#265`, `#273`). |
| `foreplay-rpg` | `MPL-2.0` | Inventory, quests, crafting, `turn_combat`, `kotor_immersive`, `factory_waves` | Add Sims-style household needs/pantry economy, `raingame` trunk/belt/home item locker, `OpenTTD` path-signals, district territory control (`#091`, `#104`, `#143`, `#165`). |
| `foreplay-fps` | `MPL-2.0` | Ballistics, `HitboxHistoryRing`, attachments, `arena_kinetic` | Add `FirstPersonSceneExtension` anti-clip dual-FOV render tagging, subsonic/supersonic crack acoustic delay, thermal weapon heat/ramjet risk, 6-archetype melee/ranged counter cues (`#077`, `#115`, `#147`, `#299`). |
| `foreplay-polyamour` | `MPL-2.0` | `HalfEdgeMesh`, 9 modifiers, `.blend`/glTF, BVH sculpt, `mesh_slicer` | Add `sex-3d` CAD sketch/extrude/retopo/grease-pencil, `GeometryScripting` runtime booleans, `Nanite`-style QEM meshlet DAG + octahedral impostor baker, modal eigenvalue extractor (`#067`, `#155`, `#173`, `#293`). |
| `foreplay-platform` | `MPL-2.0` | `HostTarget`, `InputMap`, `gilrs`, `sexos_runtime`/`ring_transport` scaffolds | Wire real `Sex` SASOS PKU (`PR #411`) & `Syscall 90` GPUDirect, `SexChips` Armv9/RV64/Apple HAL, work-stealing fiber scheduler, compositor-bypass scanout (`#159`, `#160`, `#182`, `#303`). |
| `foreplay-render` | `MPL-2.0` | `wgpu 30` Forward+ PBR; CPU scaffolds for `lumen_zero`, `visbuf`, `velo`, `fntc` | **Massive V2 Priority:** Wire real WGSL `VisBuffer` + `MultiDrawIndirectCount`, `MegaLights`, `Substrate`, `Lumen` Surface Cache, `VSM`, `HairStrands`, `HeterogeneousVolumes`, `3DGS`, `NNE` RDG inference (`#001–#024`, `#166–#178`, `#253`). |
| `foreplay-physics` | `MPL-2.0` | `Rapier2D/3D`, `mover2`, `skate`, `chemistry_recall`, `euphoria_ragdoll` scaffold | Add `ChaosVehicles`/`ModularVehicle`, `ChaosFlesh` corotated tet XPBD, `ChaosCloth` self-collision, Voronoi strain-graph fracture, `spider-city` web-pendulum, `planecrash2` body-frame AVBD, fixed-point mode (`#043–#055`, `#112`, `#124`, `#187`). |
| `foreplay-audio` | `MPL-2.0` | `cpal`, `symphonia`, `imuse`, `acoustic_raytrace` & `procedural_synth` scaffolds | Wire **`Klank`** modal percussion, **`PMS`** waveguide strings/brass, **`Moan`** vocal tract/phonemes, `Metasound` node DSP, `Harmonix` MIDI sync, `AudioGameplayVolume`, GPU acoustic raytracing (`#069–#077`, `#149–#154`, `#293–#302`). |
| `foreplay-net` | `MPL-2.0` | `CompactReplayFrame`, `horizon` relay, `survival_server` | Add `Iris` quantized `NetSerializer` + spatial bitmask filtering, `ReplicationGraph` dormancy grids, QUIC/WebTransport datagram transport, `NetworkPrediction` generic rewind (`#081–#083`, `#226–#228`). |
| `foreplay-script` | `MPL-2.0` | `QuickJsComponentRunner`, `.dylib` hot-reload, `sexlife_bridge` | Add bytecode precompilation + zero-GC arena isolates, `drag-vmm` untrusted mod sandboxing, hot-reload state schema diffing (`#156`, `#231`, `#306`). |
| `foreplay-gdscript` | `MPL-2.0` | GDScript 2.0 AST, `GdVm`, coroutines, LSP | Add Cranelift/WASM AOT JIT for hot `GdVm` loops, typed array SIMD intrinsics, debugger DAP wire protocol (`#229`, `#230`). |
| `foreplay-gdext` | `MPL-2.0` | 82 C ABI endpoints, `.gdextension` manifest loader | Add full live `dlopen` C++ plugin bridge (`Jolt`/Godot addons), zero-copy slice marshaling, PKU-isolated untrusted extensions (`#230`, `#305`). |
| `foreplay-player` | `MPL-2.0` | `HydratedGameSession`, `embedded_pack`, `zero_parse_boot` scaffold | Wire real `mmap`/GPUDirect zero-parse boot (`< 5 ms`), live HTTP `206` range-streamed assets + OPFS eviction, `<= 64–128 KiB` `no_std` micro-player binary (`#184`, `#193`, `#204`). |
| `foreplay-atlas` | `GPL-3.0-only` | `VisualGraph`, `FeelSpecValidator`, 600-frame `TimeTravelAtlasRecorder` | Add live shader/StateTree/Metasound/PCG visual graph compiler, blast-radius causal trace across ECS + WGSL, multi-timeline diff graph (`#234`, `#271`). |
| `foreplay-harness` | `GPL-3.0-only` | MCP stdio RPC, `poly_mcp`, `feel_autotuner` & `prover_10kx` scaffolds | Upgrade `feel_autotuner` + `prover_10kx` to SIMD/GPU parallel 10,000x CMA-ES / differentiable rollouts, live agent screenshot+VisBuffer inspection (`#283–#292`, `#311`). |
| `foreplay-porthost` | `GPL-3.0-only` | `.tscn`/`.tres`, `.bvh`, `static_recomp_hal`, `recomp_manifest` | Add `n64recomp`-class microcode-to-WGSL HLE translator, UE MaterialGraph/HLSL & Unity ShaderLab auto-transpiler, `OpenMW`/`ESM` & `idTech` BSP loaders (`#164`, `#238`, `#239`). |
| `foreplay-threejs` | `GPL-3.0-only` | Three.js `^0.186.0` `WebGPURenderer`/`TSL` compiler & importer | Emit `TSL` compute shaders for `VeloCluster` LODs, `.fntc` inline MLP decoding, `Klank`/`PMS` WebAudio AudioWorklet nodes, live `three/webgpu` round-trip (`#232`, `#233`, `#317`). |
| `foreplay-export` | `GPL-3.0-only` | `FpckArchive`, `WASM` custom-section, `range_streamer`, `sexpkg_zero` baker | Implement **"Impossible Ports" `200 GB -> 2 GB` Hardware Transcoder** (auto `.fntc` + QEM meshlets + VAT impostors + `Klank` audio replacement) + `<= 64 KiB` demopack linker (`#197`, `#213`, `#241–#252`). |
| `foreplay-editor` | `GPL-3.0-only` | `StudioObsidianPro`, 8 workspaces, 5 Toolkit tabs, FCP Timeline | Add GPU Profiler Flamegraph & Overdraw Heatmap dock, `ChaosVD` physics scrubbers, `ControlRig`/`StateTree`/`Metasound` visual node workspaces, collaborative CRDT multi-cursor (`#216`, `#235`, `#237`). |
| `foreplay-verifier` | `GPL-3.0-only` | `105/105` adversarial `proptest` suites + `scorecard.rs` | Add live `wgpu` headless SSIM/FLIP GPU pixel verification, zero-heap-alloc release runtime monitor, adversarial softlock/impossible-jump automated prover (`#222`, `#191`, `#291`, `#320`). |

---

## 3. Section A (`#001–#090`): Unmined UE 5.9 C++ Engine & `961`-Plugin Systems

> **Scope:** Genuine C++ runtime & plugin capabilities verified on disk in `/Users/Shared/Epic Games/UE_5.9/Engine/{Source/Runtime,Plugins}` and `/Users/Shared/Epic Games/UE_4.27/Engine/Plugins`, strictly excluding systems already ported in Waves 1–15.

### A.1 Next-Gen Rendering, Lighting & Virtualization (`#001–#024`)

- **`#001` — `MegaLights` Stochastic Direct Light Importance Sampling** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Source/Runtime/Renderer/Private/MegaLights/{MegaLights.cpp, MegaLightsSampling.cpp}`
  - *Win:* Replace fixed/clustered light loops with screen-tile stochastic importance sampling over thousands of analytic/emissive/textured area lights using minimal rays per pixel.
- **`#002` — `MegaLights` Temporal Light-Power Delta Resampling** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/.../MegaLights/MegaLightsLightPowerDelta.cpp`
  - *Win:* Track per-frame light intensity/transform deltas to invalidate only perturbed light reservoirs instead of wiping temporal shadow history on dynamic lights.
- **`#003` — `MegaLights` Hybrid Screen-Trace + Ray-Trace Shadow Resolve** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/.../MegaLights/{MegaLightsRayTracing.cpp, MegaLightsResolve.cpp, MegaLightsDenoising.cpp}`
  - *Win:* Pair short screen-space Hi-Z traces with CWBVH8/ray-traced long-range visibility + variance-guided bilateral denoising for soft area shadows at fixed frame cost.
- **`#004` — `MegaLights` Complexity & Budget Visualization Overlay** (`foreplay-editor`, `foreplay-render` · `GPL-3.0-only` / `MPL-2.0`)
  - *Source:* `UE_5.9/.../MegaLights/MegaLightsVisualizeLightComplexity.cpp`
  - *Win:* Add live heatmap overlays showing sampled lights/pixel and ray divergence inside the Studio 3D viewport.
- **`#005` — `Substrate` Arbitrary BSDF Slab Graph & Topological Simplifier** (`foreplay-render`, `foreplay-ir` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Source/Runtime/Renderer/Private/Substrate/{Substrate.cpp, Substrate.h}`
  - *Win:* Replace rigid fixed metallic-roughness PBR with composable energy-conserving BSDF slabs (clearcoat, fuzz, thin-film iridescence, hair, eye, anisotropy) compiled at material-cook time into packed `u32` GPU slab headers.
- **`#006` — `Substrate` Physically-Based Rough Refraction & Dual-Lobe Subsurface** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/.../Substrate/SubstrateRoughRefraction.cpp`
  - *Win:* Render frosted glass, ice, jade, and skin multi-lobe scattering with screen-space pre-convolved rough background blur.
- **`#007` — `Substrate` Stochastic Micro-Facet `Glint` Sparkle Shader** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/.../Substrate/Glint/`
  - *Win:* Render sub-pixel metallic flake, snow, wet sand, and car-paint glints analytically without moiré aliasing or massive normal maps.
- **`#008` — `Substrate` Slab Complexity & Memory Footprint Inspector** (`foreplay-editor` · `GPL-3.0-only`)
  - *Source:* `UE_5.9/.../Substrate/SubstrateVisualize.cpp`
  - *Win:* Display per-pixel byte/slab budget and auto-merge redundant slabs when exporting to mobile/WebGPU tiers.
- **`#009` — `Lumen` Surface-Cache `MeshCard` Atlas Baker & Runtime Injection** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Source/Runtime/Renderer/Private/Lumen/{LumenMeshCards.cpp, LumenMeshSDFCulling.cpp}`
  - *Win:* Upgrade Foreplay's CPU-prototyped `lumen_zero.rs` by baking 6-axis orthonormal `MeshCards` per static/Nanite object into a dynamic GPU surface-cache atlas for multi-bounce diffuse GI.
- **`#010` — `Lumen` World-Space Clipmap `RadianceCache` Probes** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/.../Lumen/{LumenRadianceCache.cpp, LumenRadianceCacheHardwareRayTracing.cpp}`
  - *Win:* Maintain hierarchical camera-centered octahedral radiance probe clipmaps updated asynchronously over multiple frames so distant indirect rays terminate cheaply.
- **`#011` — `Lumen` Surface-Cache `Radiosity` Multi-Bounce Probe Gather** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/.../Lumen/LumenRadiosity.cpp`
  - *Win:* Inject direct + previous-frame emissive/indirect lighting back onto Surface Cache texels via hemispherical probe gather for true infinite-bounce interior GI.
- **`#012` — `Lumen` `ReSTIRGather` Screen-Probe GI & Glossy Reflection Pipeline** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/.../Lumen/{LumenReSTIRGather.cpp, LumenReflectionTracing.cpp, LumenReflections.cpp}`
  - *Win:* Combine jittered screen-probe spatial-temporal ReSTIR GI with dedicated rough-to-mirror reflection cone tracing across screen + surface cache + CWBVH8.
- **`#013` — `Lumen` Heightfield & `LumenPT` Reference Ground-Truth Sync** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/.../Lumen/LumenHeightfields.cpp` & `UE_5.9/.../LumenPT/`
  - *Win:* Trace far terrain heightfields directly in WGSL compute and calibrate `LumenZero` energy loss against `LumenPT` unbiased reference renders in `foreplay-verifier`.
- **`#014` — `VirtualShadowMaps` Clipmap Cascade & Local-Light Cube Page Allocator** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Source/Runtime/Renderer/Private/VirtualShadowMaps/{VirtualShadowMapArray.cpp, VirtualShadowMapClipmap.cpp}`
  - *Win:* Replace fixed 2048px cascades with 16K-equivalent sparse `128×128` virtual shadow page tables allocated only for visible VisBuffer pixels.
- **`#015` — `VirtualShadowMaps` Persistent Cache & Per-Bounds Page Invalidation** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/.../VirtualShadowMaps/VirtualShadowMapCacheManager.cpp`
  - *Win:* Cache static shadow pages across frames and invalidate strictly the dirty page rects overlapping moving objects or animated foliage.
- **`#016` — `VirtualShadowMaps` Screen-Space Ray-Marched SMRT Contact Shadows** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/.../VirtualShadowMaps/VirtualShadowMapProjection.cpp`
  - *Win:* Combine VSM page sampling with short-ray ray-marching (`SMRT`) for crisp contact shadows and physically plausible umbra/penumbra softening.
- **`#017` — `HairStrands` Marschner Dual-Lobe Shader, Deep Shadows & Strand-to-Card LOD** (`foreplay-render`, `foreplay-assets` · `MPL-2.0`)
  - *Source:* `UE_5.9/.../HairStrands/{HairStrandsRendering.cpp, HairStrandsDeepShadow.cpp, HairStrandsLUT.cpp}` & `Plugins/Runtime/HairStrands`
  - *Win:* Render individual geometric hair/fur strands with Marschner R/TT/TRT scattering LUTs and deep opacity shadow maps, cross-fading smoothly to hair cards/meshes at distance.
- **`#018` — `HeterogeneousVolumes` Sparse Voxel Smoke, Fire & Material Baking** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/.../HeterogeneousVolumes/{HeterogeneousVolumesLiveShadingPipeline.cpp, HeterogeneousVolumesSparseVoxelPipeline.cpp, HeterogeneousVolumesMaterialBakingPipeline.cpp}`
  - *Win:* Support physically-illuminated 3D volumetric fluids, god-ray clouds, and pyro explosions that cast and receive shadows on opaque VisBuffer geometry.
- **`#019` — `AVBOIT` Adaptive Volumetric Blended Order-Independent Transparency** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Source/Runtime/Renderer/Private/OIT/{AVBOIT.cpp, AVBOITExtinctionPass.cpp}`
  - *Win:* Replace depth-sorted alpha blending failure on overlapping glass, smoke, hair, and foliage with bounded-memory per-pixel transmittance compression.
- **`#020` — `VariableRateShading` Contrast-Adaptive & Foveated Shading Rate Generators** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/.../VariableRateShading/{ContrastAdaptiveImageGenerator.cpp, FoveatedImageGenerator.cpp}`
  - *Win:* Generate `2×2`/`4×4` coarse shading rate images in low-contrast / peripheral regions to boost Steam Deck, mobile, and XR frame rates by 25–40%.
- **`#021` — `MaterialCache` Virtual Texture Baked Procedural Material Shading** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Source/Runtime/Renderer/Private/MaterialCache/{MaterialCacheSceneExtension.cpp, MaterialCacheVirtualProducer.cpp}`
  - *Win:* Pre-evaluate expensive multi-layer procedural/Substrate materials once per visible UV page into a persistent virtual texture cache instead of every frame.
- **`#022` — `RuntimeVirtualTexture` (`VT`) Adaptive Terrain & Decal Splats** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Source/Runtime/Renderer/Private/VT/{AdaptiveVirtualTexture.cpp, RuntimeVirtualTextureProducer.cpp, MeshPaintVirtualTextureSceneExtension.cpp}`
  - *Win:* Composite roads, tire skids, crater scorch, blood splatters, and 16-layer terrain splats on demand into streaming virtual texture pages with O(1) base-pass fetch cost.
- **`#023` — `GaussianSplat` Scene Extension & Niagara Particle Splatting** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/GaussianSplat/Source/GaussianSplat/`
  - *Win:* Foundation for native 3DGS SH evaluation, covariance projection, and dynamic Niagara-driven splat clouds inside `foreplay-render`.
- **`#024` — Real-Time WGSL / Host-Native Denoisers (`NFORDenoise` / `OpenImageDenoise` / `OptiXDenoise`)** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Experimental/{NFORDenoise, OpenImageDenoise, OptiXDenoise}`
  - *Win:* Plug both fast GPU NFOR temporal regression denoising for real-time path-tracing and high-quality albedo/normal-guided OIDN offline baking into `gpu_pathtracer.rs`.

### A.2 Skeletal Animation, Deformers & Groom Simulation (`#025–#042`)

- **`#025` — `ControlRig` Full-Body Power-Based IK (`PBIK`) Solver** (`foreplay-core` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Animation/ControlRig/Source/` & `Plugins/Animation/IKRig/`
  - *Win:* Multi-effector whole-body IK solver with bone stiffness weights, pole vectors, and rotation limits for uneven climbing, weapon bracing, and seated driving poses.
- **`#026` — `ControlRigSpline` Procedural Spine, Tail & Tentacle Curves** (`foreplay-core` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Animation/ControlRigSpline/`
  - *Win:* Drive arbitrary multi-bone chains (dragons, tentacles, whips, scarves, flexible hoses) cleanly along parametric splines with stretch/twist clamping.
- **`#027` — `ControlRigDynamics` & `ControlRigPhysics` Ragdoll-Rig Hybrid** (`foreplay-core`, `foreplay-physics` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Experimental/{ControlRigDynamics, ControlRigPhysics}`
  - *Win:* Blend live spring/verlet secondary dynamics and active Rapier joint physics straight inside modular `ControlRig` node graphs without full-body ragdoll takeover.
- **`#028` — `ControlRigModules` Reusable Modular Rig Assembly Graph** (`foreplay-core`, `foreplay-editor` · `MPL-2.0` / `GPL-3.0-only`)
  - *Source:* `UE_5.9/Engine/Plugins/Animation/ControlRigModules/`
  - *Win:* Composable biped/quadruped/wing/finger rig modules auto-binding to any of Foreplay's 6 skeleton dialects (`OwnSkinRetargeter`).
- **`#029` — `DeformerGraph` (`OptimusCore`) GPU Compute Deformation Pipeline** (`foreplay-render`, `foreplay-core` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Animation/DeformerGraph/Source/OptimusCore/Public/`
  - *Win:* Replace CPU vertex skinning bottlenecks with a composable WGSL compute node graph (`OptimusKernelSource`, persistent morph/skin buffers) supporting arbitrary per-vertex shaders.
- **`#030` — Dual-Quaternion + Corrective Volume-Preserving GPU Skinning Kernel** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/.../DeformerGraph/` & `UE_5.9/.../Renderer/Private/Skinning/`
  - *Win:* Eliminate "candy-wrapper" elbow/shoulder/wrist collapse on extreme poses across all Foreplay mannequin silhouettes.
- **`#031` — GPU Persistent Morph-Target & Wrinkle-Map Accumulation** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/.../DeformerGraph/OptimusPersistentBufferProvider.h`
  - *Win:* Evaluate 100+ active facial blendshapes + strain-driven normal-map wrinkles in a single sparse compute dispatch.
- **`#032` — `DeformerGraph` GPU Readback to Physics/Raytracing BLAS** (`foreplay-render`, `foreplay-physics` · `MPL-2.0`)
  - *Source:* `UE_5.9/.../DeformerGraph/IOptimusDeformerGeometryReadbackProvider.h`
  - *Win:* Refit `Cwbvh8` BLAS nodes and optional hit-test capsules from deformed mesh buffers so ray-traced reflections and hits match sculpted/morphed meshes.
- **`#033` — `MLDeformer` `VertexDeltaModel` Nonlinear Muscle & Cloth Inference** (`foreplay-render`, `foreplay-core` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Animation/MLDeformer/Source/{MLDeformerFramework, VertexDeltaModel}`
  - *Win:* Predict offline-simulated muscle bulge or jacket creases at runtime from joint quaternions via tiny `< 500 KB` neural MLP weights in WGSL compute.
- **`#034` — `MLDeformer` Full-Mesh `NeuralMorphModel` GPU Compute & `NearestNeighborModel`** (`foreplay-render`, `foreplay-core` · `MPL-2.0`)
  - *Source:* `UE_5.9/.../MLDeformer/Source/{NeuralMorphModel, NearestNeighborModel}` (extends `foreplay-core::metahuman_contextual::NeuralMorphDeformer`)
  - *Win:* Upgrade `NeuralMorphDeformer` CPU PCA evaluation into WGSL compute vertex shaders plus nearest-neighbor residual cloth lookup at < 0.1 ms GPU cost.
- **`#035` — `MLDeformer` Training Pipeline (`ChaosClothGenerator` / `ChaosFleshGenerator`)** (`foreplay-export`, `foreplay-physics` · `GPL-3.0-only` / `MPL-2.0`)
  - *Source:* `UE_5.9/.../MLDeformer/Source/{ChaosClothGenerator, ChaosFleshGenerator}`
  - *Win:* Generate synthetic training pose sweeps offline via Foreplay's XPBD cloth/flesh solvers to bake runtime `MLDeformer` weights automatically.
- **`#036` — `RigLogic` Binary `.dna` Asset Importer & WGSL GPU Facial Wrinkle/Joint Solver** (`foreplay-assets`, `foreplay-core` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Animation/RigLogic/Source/RigLogicModule/Public/{DNAAsset.h, RigLogic.h, AnimNode_RigLogic.h}` (extends `foreplay-core::metahuman_contextual::RigLogicDnaRig`)
  - *Win:* Upgrade `RigLogicDnaRig` with native binary MetaHuman `.dna` file parsing (`DNAReader`), full 256+ FACS corrective blendshape streams, and GPU wrinkle-map drivers.
- **`#037` — `ACLPlugin` Variable-Bitrate Animation Compression Codec** (`foreplay-assets`, `foreplay-core` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Animation/ACLPlugin/Source/ACLPlugin/Public/{ACLImpl.h, ACLDecompressionImpl.h}`
  - *Win:* Compress 100+ MB of dense 60/120 Hz `.bvh`/`.glb` skeletal clips by 10–15× with SIMD constant-time random access and sub-millimeter error bounds.
- **`#038` — `BlendStack` Inertialized Multi-Pose Animation Cache** (`foreplay-core` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Animation/BlendStack/`
  - *Win:* Maintain bounded active animation player stack that automatically prunes zero-weight blends and applies Bollo inertialization on abrupt `PoseSearch` cuts.
- **`#039` — `PoseSearch` v2 Trajectory-Predicted Motion Matching + Event Channels** (`foreplay-core` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Animation/PoseSearch/Source/Runtime/`
  - *Win:* Add future root-trajectory curving weights, foot-plant contact tags, and interaction-object alignment channels to Foreplay's motion matching database.
- **`#040` — `AnimationBudgetAllocator` Significance-Scaled Tick Throttling** (`foreplay-core` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Runtime/AnimationBudgetAllocator/`
  - *Win:* Dynamically drop offscreen/distant character skeleton evaluation from 60 Hz to 15/5 Hz or skip IK passes while preserving a strict millisecond CPU animation budget.
- **`#041` — `PhysicsControl` World/Parent-Space Active Muscle Constraints** (`foreplay-physics` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Animation/PhysicsControl/Source/PhysicsControl/`
  - *Win:* Expose granular per-bone linear/angular spring stiffness, damping, and gravity-compensation multipliers for hit reactions, recoil flinch, and grapple grabs.
- **`#042` — `HairStrandsSolver` XPBD Guide-Strand & Capsule Collision** (`foreplay-physics`, `foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Runtime/HairStrands/Source/HairStrandsSolver/`
  - *Win:* Simulate real-time dynamic long hair, ponytails, and fur tufts reacting to head motion, wind gusts, and shoulder/collar capsules in WGSL compute.

### A.3 Physics, Vehicles, Destruction, Soft-Bodies & Water (`#043–#056`)

- **`#043` — `ChaosVehiclesPlugin` Multi-Axle Differential, Aerofoils & Torque Maps** (`foreplay-physics` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Experimental/ChaosVehiclesPlugin/Source/ChaosVehicles/Public/`
  - *Win:* Upgrade Foreplay's `TransmissionGearbox` with Pacejka tire slip curves, front/rear/center LSD differentials, anti-roll bars, and downforce wings.
- **`#044` — `ChaosModularVehicle` Composable Chassis/Wheel/Thruster/Wing Graph** (`foreplay-physics` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Experimental/ChaosModularVehicle/Source/ChaosModularVehicleEngine/Public/`
  - *Win:* Build arbitrary multi-body vehicles (articulated trucks, mech walkers, VTOL jets, boats-with-wheels) from modular physics parts with breakable joints.
- **`#045` — `ChaosVehicles` Async Physics Callback & Network Snapshot Rewind** (`foreplay-physics`, `foreplay-net` · `MPL-2.0`)
  - *Source:* `UE_5.9/.../ChaosVehicles/Public/{ChaosVehicleManagerAsyncCallback.h, SnapshotData.h}`
  - *Win:* Decouple fixed-rate 120/240 Hz vehicle wheel sub-stepping from variable render FPS with deterministic snapshot rollback.
- **`#046` — `ChaosFlesh` Corotated Tetrahedral XPBD Soft-Body Deformer** (`foreplay-physics` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Experimental/ChaosFlesh/` & `Runtime/Experimental/Chaos/Public/Chaos/BlendedXPBDCorotatedConstraints.h`
  - *Win:* Simulate deformable tires, squishy creatures, anatomical soft tissue, and vehicle panel denting via tetrahedral meshes coupled to rigid bones.
- **`#047` — `ChaosCloth` + `ChaosOutfitAsset` Cloth-to-Cloth Collision & `DynamicWind` GPU XPBD** (`foreplay-physics`, `foreplay-assets` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/ChaosClothAsset/` & `UE_5.9/Engine/Plugins/ChaosOutfitAsset/` (extends `foreplay-physics::destruction_cloth_crush::XpbdClothMesh`)
  - *Win:* Upgrade `XpbdClothMesh` with continuous cloth-to-cloth self-collision, layered `ChaosOutfitAsset` garment proxies, and WGSL compute XPBD solving for 10,000+ verts.
- **`#048` — `FieldSystemPlugin` Transient & Persistent Destruction Force Fields** (`foreplay-physics` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Experimental/FieldSystemPlugin/`
  - *Win:* Author modular spatial force fields (radial blast, vortex, sleep-anchor freeze, strain threshold weaken) driving fracture, cloth, particles, and grass uniformly.
- **`#049` — `ChaosVD` (`ChaosVisualDebugger`) Deterministic Physics Frame Trace & Scrubbing** (`foreplay-physics`, `foreplay-editor` · `MPL-2.0` / `GPL-3.0-only`)
  - *Source:* `UE_5.9/Engine/Source/Runtime/Experimental/{ChaosVDData, ChaosVisualDebugger}`
  - *Win:* Record binary contact manifolds, constraint impulses, broadphase AABBs, and solver iterations per tick so Studio users can scrub physics bugs frame-by-frame.
- **`#050` — `GeometryCollectionEngine` + `PlanarCutPlugin` + `Voronoi` Real Mesh Fracture & UVs** (`foreplay-physics`, `foreplay-polyamour` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Source/Runtime/Experimental/{GeometryCollectionEngine, Voronoi}` & `Plugins/Experimental/PlanarCutPlugin/` (extends `StrainDestructionGraph` + `chaos_fracture.rs`)
  - *Win:* Couple `StrainDestructionGraph` with actual runtime 3D Voronoi/planar mesh cutting (`PolyMesh`), interior fracture UV generation, and sleeping island merge into Rapier.
- **`#051` — `UE_4.27` `BlastPlugin` Hierarchical Stress-Graph & Chunk Damage** (`foreplay-physics` · `MPL-2.0`)
  - *Source:* `UE_4.27/Engine/Plugins/Experimental/BlastPlugin/`
  - *Win:* Fast static stress-solver for large multi-story buildings that computes load paths cheaply and fractures along weakest structural joints.
- **`#052` — `GeometryCollection` `ConvexOptimizer` & Clustered BVH Particles** (`foreplay-physics` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Source/Runtime/Experimental/Chaos/Public/Chaos/{ConvexOptimizer.h, BVHParticles.h}`
  - *Win:* Merge fractured convex hulls into minimal compound shapes and collide thousands of debris shards via point-cloud BVH particles instead of triangle meshes.
- **`#053` — `Water` + `Buoyancy` Multi-Pontoon Wave-Height Sampling & Wake Coupling** (`foreplay-physics`, `foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Experimental/{Water, Buoyancy}/Source/Runtime/Public/`
  - *Win:* Unify GPU JONSWAP/river water surface queries with Rapier multi-pontoon buoyancy, hydrodynamic drag/lift tensors, and propeller cavitation wake fields.
- **`#054` — `Landmass` Non-Destructive Spline Terrain Carving & Falloff Brushes** (`foreplay-core`, `foreplay-polyamour` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Experimental/Landmass/Source/Runtime/Public/{BrushEffectsList.h, TerrainCarvingSettings.h}`
  - *Win:* Carve roads, riverbeds, craters, and building pads into terrain heightfields non-destructively via layered procedural curl/noise falloff curves.
- **`#055` — `ChaosCloth` `Dataflow` Parametric Asset Graph (`Dataflow` Runtime)** (`foreplay-core`, `foreplay-physics` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/ChaosClothAssetDataflowNodes/` & `UE_5.9/Engine/Plugins/Dataflow/`
  - *Win:* Re-evaluate garment patterns, fracture trees, and hair grooms deterministically via typed DAG asset graphs when mesh parameters change.
- **`#056` — `ChaosCaching` (`ChaosCachingUSD`) Deterministic Recorded Sim Playback** (`foreplay-physics`, `foreplay-porthost` · `MPL-2.0` / `GPL-3.0-only`)
  - *Source:* `UE_5.9/Engine/Plugins/Experimental/{ChaosCaching, ChaosCachingUSD}`
  - *Win:* Record complex 10,000-shard bridge collapses offline and scrub/blend/replay them deterministically at 0.05 ms runtime CPU cost (with USD export/import).

### A.4 Procedural Content, `Mutable`, `Niagara` & World Tools (`#057–#068`)

- **`#057` — `Mutable` (`CustomizableObject`) Runtime Mesh/Texture Merge & Clipping Removal** (`foreplay-assets`, `foreplay-polyamour` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Mutable/Source/{CustomizableObject, MutableRuntime}/`
  - *Win:* Replace separate outfit sub-meshes with runtime bone-aware mesh/texture stitching, hidden skin triangle culling (under armor/boots), and body-morph propagation across outfits.
- **`#058` — `MutableClothing` & `HairStrandsMutable` Dynamic Wardrobe Swap** (`foreplay-assets`, `foreplay-physics` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Experimental/{MutableClothing, HairStrandsMutable}`
  - *Win:* Merge cloth simulation masks and hair-strand scalp bindings cleanly whenever characters swap jackets, hats, or helmets mid-game.
- **`#059` — `TextureGraph` GPU-Accelerated Procedural PBR Texture Authoring** (`foreplay-render`, `foreplay-editor` · `MPL-2.0` / `GPL-3.0-only`)
  - *Source:* `UE_5.9/Engine/Plugins/TextureGraph/`
  - *Win:* Author Substance-Designer-class procedural PBR height/normal/roughness/curvature graphs directly in WGSL compute and export straight into `.fntc` neural packs.
- **`#060` — `Landscape` Non-Destructive Edit Layers & `VirtualHeightfieldMesh`** (`foreplay-render`, `foreplay-core` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Source/Runtime/Landscape/Public/{LandscapeEditLayerMergeContext.h, LandscapeEditResourcesSubsystem.h}` & `Plugins/Experimental/VirtualHeightfieldMesh`
  - *Win:* GPU-merged terrain edit layers (erosion, paths, footprints, craters) rendered with screen-space adaptive meshlet displacement without high-res CPU collision meshes.
- **`#061` — `NiagaraFluids` GPU 2.5D Shallow Water & 3D Eulerian Grid Solvers** (`foreplay-render`, `foreplay-physics` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/FX/NiagaraFluids/`
  - *Win:* Real-time interactive puddle ripples, localized river eddies, and 3D Navier-Stokes smoke/fire/explosion grids in WGSL compute driven by moving character velocity fields.
- **`#062` — `NiagaraSimCaching` Scrubbable Particle Cache & LOD Freeze** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/FX/NiagaraSimCaching/`
  - *Win:* Bake heavy fluid/explosion particle caches for cinematic timelines or time-travel rewind (`RecallHistoryRing`) without re-simulating backward.
- **`#063` — `NiagaraNanite` Meshlet-Clustered Particle Debris Rendering** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/FX/NiagaraNanite/`
  - *Win:* Route particle mesh emitters straight through `VeloCluster`/`VisBuffer` indirect draw culling instead of separate forward instanced draws.
- **`#064` — `VectorVM` SIMD Bytecode Interpreter for CPU/GPU Particle Parity** (`foreplay-render`, `foreplay-core` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Source/Runtime/VectorVM/`
  - *Win:* Compile visual particle node graphs into register-based SIMD bytecode so gameplay-relevant particle positions (collisions, projectiles) match GPU visuals deterministically.
- **`#065` — `WaveFunctionCollapse` (`WFC`) 3D Adjacency Constraint World Solver** (`foreplay-core` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Experimental/WaveFunctionCollapse/`
  - *Win:* Extend Foreplay's existing `wfc_world.rs` with 3D multi-story socket rotation, symmetry reduction, backtracking recovery, and PCG graph integration for dungeons/interiors.
- **`#066` — `GeometryScripting` Runtime CSG Booleans, Remeshing & Auto-UVs** (`foreplay-polyamour` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Runtime/GeometryScripting/`
  - *Win:* Expose fast BVH-accelerated mesh booleans, voxel remeshing, hole filling, and box/atlas UV projection directly to `QuickJS`, `GdVm`, and `Polyamour` edit scripts.
- **`#067` — `DynamicWind` Volumetric Gust & Foliage/Cloth Field Coupling** (`foreplay-render`, `foreplay-physics` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Experimental/DynamicWind/`
  - *Win:* Advect a 3D turbulent wind grid from helicopters, explosions, and storm fronts that bends trees, grass, rain streaks, hair, and cloth simultaneously.
- **`#068` — `Interchange` (`USDCore` / `AxF` / `PSDImporter`) Universal Asset Pipeline** (`foreplay-porthost`, `foreplay-assets` · `GPL-3.0-only` / `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Interchange/` & `Plugins/Runtime/USDCore` & `Plugins/Experimental/PSDImporter`
  - *Win:* Losslessly ingest OpenUSD scenes, layered `.psd` UI/concept sheets, and measured `AxF` car-paint/fabric BRDF materials into `.fscn` and `Substrate` profiles.

### A.5 Next-Gen Audio, `Metasound`, `Harmonix` & Spatial Acoustics (`#069–#077`)

- **`#069` — `MetasoundGraphCore` Arbitrary Patchable Node DSP Graph Engine** (`foreplay-audio` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Runtime/Metasound/Source/{MetasoundGraphCore, MetasoundGenerator}` (extends `foreplay-audio::physical_metasound`)
  - *Win:* Generalize `physical_metasound.rs` fixed modal/waveguide/atmosphere voices into a dynamic user-patchable audio-rate + block-rate DSP node graph with feedback routing and voice pooling.
- **`#070` — `MetasoundFrontend` Live Graph Compilation, Versioning & Parameter Packs** (`foreplay-audio`, `foreplay-editor` · `MPL-2.0` / `GPL-3.0-only`)
  - *Source:* `UE_5.9/Engine/Plugins/Runtime/Metasound/Source/MetasoundFrontend/Public/`
  - *Win:* Hot-swap procedural audio graph connections mid-play while preserving voice state via typed parameter packs and graph linting.
- **`#071` — `MetasoundStandardNodes` Granular, WaveShaper, Envelope & Diffusion Nodes** (`foreplay-audio` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Runtime/Metasound/Source/MetasoundStandardNodes/`
  - *Win:* Ship 60+ clean-room audio building blocks (grain cloud, state-variable filter, wavefolder, Karplus-Strong delay, AD/AHDSR, stochastic random array).
- **`#072` — `HarmonixMidi` + `HarmonixDsp` Beat-Clock & Formant-Preserving Stretch** (`foreplay-audio` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Runtime/Harmonix/Source/{HarmonixMidi, HarmonixDsp}`
  - *Win:* Provide sample-accurate musical bar/beat/tick clocks, MIDI file scheduling, and phase-vocoder tempo-sync pitch/time stretching for dynamic action scores.
- **`#073` — `HarmonixMetasound` Rhythm-Game Input Quantization & Stem Mixing** (`foreplay-audio`, `foreplay-abilities` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Runtime/Harmonix/Source/HarmonixMetasound/`
  - *Win:* Drive melee parry windows, combat combos, and dynamic stem crossfades directly from calibrated musical beat phases (`Hi-Fi Rush` / `Crypt` style precision).
- **`#074` — `AudioGameplayVolume` Geometry-Bound Attenuation, Filter & Reverb Zones** (`foreplay-audio` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/AudioGameplayVolume/Source/AudioGameplayVolume/Public/`
  - *Win:* Automatically blend interior LPF occlusion, room IR reverb, and submix ducking as listener/sources cross convex portal/room volume boundaries.
- **`#075` — `AudioModulation` Runtime Bus Control LFOs, Ducking & Parameter Mixing** (`foreplay-audio` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Runtime/AudioModulation/`
  - *Win:* Sidechain explosions to compress dialogue/music cleanly and drive dynamic pitch/filter curves from vehicle RPM, speed, or health vitals.
- **`#076` — `AudioInsights` Profiler + `AudioSynesthesia` Real-Time Onset/Loudness Analysis** (`foreplay-audio`, `foreplay-editor` · `MPL-2.0` / `GPL-3.0-only`)
  - *Source:* `UE_5.9/Engine/Plugins/AudioInsights/` & `Plugins/Runtime/AudioSynesthesia/`
  - *Win:* Inspect active voice counts, DSP CPU microseconds, virtualized voices, and extract real-time Constant-Q / onset / LUFS descriptors for reactive VFX.
- **`#077` — `MotoSynth` Granular Engine RPM & `Phya` Physical Contact Surface Synth** (`foreplay-audio` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Experimental/{MotoSynth, Phya}`
  - *Win:* Synthesize smooth accelerating/decelerating engine roars from granular pitch-tracked loops plus continuous scrape/roll/impact contact audio directly from Rapier contact impulses.

### A.6 Gameplay, Cameras, Networking, `MassEntity`, `NNE` & Sequencer (`#078–#090`)

- **`#078` — `GameplayCameras` Node-Graph Camera Directors & Weighted Transition Stack** (`foreplay-core` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Cameras/GameplayCameras/Source/GameplayCameras/Public/{Directors, Nodes, Transitions, ValueInterpolators}`
  - *Win:* Upgrade `CameraModeStack` into a composable data-driven camera graph (boom spring arm, collision whisker probes, FOV speed curve, look-ahead framing, live edit preview).
- **`#079` — `GameplayTargetingSystem` Async Multi-Filter Target Selection Pipeline** (`foreplay-abilities` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Experimental/GameplayTargetingSystem/`
  - *Win:* Pipeline modular target selection presets (`AOE` sphere + cone + LOS raycast + faction/tag filter + distance/angle sort) shared across abilities, weapons, and AI.
- **`#080` — `InteractionInterface` Contextual Prompt, Hold-Progress & Multi-Actor Arbitration** (`foreplay-abilities`, `foreplay-core` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Experimental/InteractionInterface/`
  - *Win:* Unify door opening, item pickup, vehicle entry, and dialogue prompts with hold-time progress, priority focus scoring, and network-confirmed locks.
- **`#081` — `Iris` Schema-Driven Entity Reflection & Live UDP/QUIC `ReplicationSystem`** (`foreplay-net` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Experimental/Iris/Source/Iris/Public/Iris/` (extends `foreplay-net::iris_quantized`)
  - *Win:* Wire `iris_quantized.rs` (`BitPackWriter`, `DeltaEncodedPacket`, `IrisSpatialPrioritizer`) directly onto Bevy `Reflect` components and live multi-client UDP/QUIC socket loops.
- **`#082` — `ReplicationGraph` Spatial Grid, Dormancy & Connection-Prioritized Nodes** (`foreplay-net` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Runtime/ReplicationGraph/Source/Public/`
  - *Win:* Cull replicated actors into O(1) spatial hash cells with frequency throttling (`AlwaysRelevant`, `SpatialGrid2D`, `Dormant`) instead of O(N×M) connection loops.
- **`#083` — `NetworkPrediction` Generic Fixed-Tick Client Prediction & State Rewind** (`foreplay-net`, `foreplay-core` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Runtime/NetworkPrediction/`
  - *Win:* Extend rollback/prediction beyond `mover2` to arbitrary ECS gameplay components (vehicles, weapons, abilities, grappling hooks) via trait-based `Sync/Aux` state buffers.
- **`#084` — `AutoRTFM` Closed-Transaction Rollback Semantics for Gameplay Scripts** (`foreplay-core`, `foreplay-abilities` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Source/Runtime/AutoRTFM/Public/AutoRTFM.h`
  - *Win:* Allow speculative ability activation or AI dry-run checks inside a lightweight undo-log memory transaction that commits or aborts atomically on failure.
- **`#085` — `MassEntity` + `MassGameplay` Chunked Archetype Fragments & `MassLOD` Swapping** (`foreplay-core`, `foreplay-ai` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Source/Runtime/MassEntity/` & `Plugins/Runtime/MassGameplay/Source/{MassLOD, MassRepresentation, MassSimulation}`
  - *Win:* Simulate 50,000+ city pedestrians/cars/swarm creatures in tight cache-line chunks swapping seamlessly between `FullActor -> SimplePhysics -> VatMesh -> Off` by camera frustum & distance.
- **`#086` — `SignificanceManager` Global Frame-Time Budget Regulator** (`foreplay-core` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Runtime/SignificanceManager/`
  - *Win:* Compute normalized `[0..1]` significance per entity (visibility, distance, audio threat, combat focus) to throttle AI sensors, VFX, shadows, and ticks smoothly under load.
- **`#087` — `StateStream` Lock-Free Game-Thread to Render-Thread Snapshot Queue** (`foreplay-core`, `foreplay-render` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Source/Runtime/Experimental/StateStream/Public/`
  - *Win:* Decouple fixed-rate simulation ticks from variable render frame extraction using lock-free interpolated double-buffered state handles.
- **`#088` — `NNE` + `NNERuntimeRDG` Unified On-GPU Neural Inference Interface** (`foreplay-render`, `foreplay-ai` · `MPL-2.0`)
  - *Source:* `UE_5.9/Engine/Plugins/Experimental/{NNE, NNERuntimeRDG, NNERuntimeCoreML}`
  - *Win:* Run ONNX/safetensors/INT8/FP16 neural networks directly inside Foreplay's WGSL Render Dependency Graph (zero CPU bounce) or CoreML/Metal NPU.
- **`#089` — `LearningAgents` PPO / Imitation / Flow-Matching RL Training Loop** (`foreplay-ai`, `foreplay-harness` · `MPL-2.0` / `GPL-3.0-only`)
  - *Source:* `UE_5.9/Engine/Plugins/Experimental/LearningAgents/Source/`
  - *Win:* Train racing lines, combat spacing, and parkour policies against headless Rapier simulations using standardized `Interactor` observation/action encoders and shared replay buffers.
- **`#090` — `DaySequence` + `MovieRenderPipeline` + `LevelSnapshots` Production Suite** (`foreplay-render`, `foreplay-editor` · `MPL-2.0` / `GPL-3.0-only`)
  - *Source:* `UE_5.9/Engine/Plugins/Experimental/DaySequence/` · `MovieScene/MovieRenderPipeline` · `VirtualProduction/LevelSnapshots`
  - *Win:* Procedural day/weather condition tracks, high-sample anti-aliased path-traced EXR movie rendering for trailers, and non-destructive world-state snapshot diffing in `foreplay-editor`.

---

## 4. Section B (`#091–#165`): Unmined Local `j3games`, Sibling Repos & Remaining Rust Ports

> **Scope:** Unmined gameplay, physics, synthesis, world-building, and OS/AI architectures sitting directly on disk across `/Users/xmacbookm5/Projects/j3games` (~120 projects), `/Users/xmacbookm5/Projects/{Klank, pms-physicalmodelingsynthesis, Sex, SexChips, soma, suprasurfer, polyamour}`, and remaining open-source Rust ports/decomps.

### B.1 `raingame` (Havana & East Berlin Noir Transit/Investigation) (`#091–#102`)

- **`#091` — `casebook.js` Multi-Location Kit Ledger (`belt` / `home` / `car_trunk`)** (`foreplay-rpg` · `MPL-2.0`)
  - *Source:* `j3games/raingame/casebook.js` (`kitStore`, `trunkNear`, `reconcile`)
  - *Win:* Clean invariant-preserving item ownership model where every detective/field tool (`camera`, `rayo`, `eco`, `noche`, `tape`, `lamp`) exists in *exactly one* persistent physical locker (`belt`, safe house, or active vehicle trunk) with automatic orphan reconciliation.
- **`#092` — `streetrail.js` + `transit.js` Dual Streetcar & Municipal Bus Network** (`foreplay-core`, `foreplay-physics` · `MPL-2.0`)
  - *Source:* `j3games/raingame/{streetrail.js, transit.js}`
  - *Win:* Deterministic spline-guided multi-stop streetcars and city buses with player boarding/alighting state (`p.tram`), stop timetables, and world-space route destination plaques.
- **`#093` — `bystanders.js` Temperament-Driven Rain Shelter, Flinch & Disperse AI** (`foreplay-ai` · `MPL-2.0`)
  - *Source:* `j3games/raingame/bystanders.js`
  - *Win:* Zero-allocation deterministic pedestrian pool keyed independently of camera LOD (`temperament`, `alarm`, `fear`, `coast`), dynamically seeking overhangs/awnings during downpours and dispersing/ducking smoothly on nearby gunshots.
- **`#094` — `joinery.js` 11-Material Procedural Architectural Kit (`WOOD..LABEL`)** (`foreplay-polyamour`, `foreplay-core` · `MPL-2.0`)
  - *Source:* `j3games/raingame/joinery.js` (`workshop`, material IDs `0..=10`)
  - *Win:* Seeded procedural building/interior generator packing cut-atlas UVs, vertex tint, and per-material edge bevel/detail IDs (`WOOD`, `PAINT`, `STONE`, `LEATHER`, `SLATE`, `METAL`, `GLASS`, `BULB`, `CANE`, `RECORD`, `LABEL`) into single batched meshes.
- **`#095` — `patioGeometry.js` + `tradeGeometry.js` Caribbean & European Block Frontages** (`foreplay-core`, `foreplay-polyamour` · `MPL-2.0`)
  - *Source:* `j3games/raingame/{patioGeometry.js, tradeGeometry.js, barrio.js, storefront.js}`
  - *Win:* Parametric colonial colonnade, wrought-iron balcony, courtyard patio, shuttered shopfront, and East-Berlin prefabricated block rules generating walkable blocks with millimeter-exact thresholds.
- **`#096` — `pavement.js` + `wet.js` + `waterfield.js` Live WGSL Specular Puddle & Splash Integration** (`foreplay-render`, `foreplay-physics` · `MPL-2.0`)
  - *Source:* `j3games/raingame/{pavement.js, wet.js, waterfield.js}` (extends `StormDrainageGrid` + `weather_surface.rs`)
  - *Win:* Connect `StormDrainageGrid` and `weather_surface.rs` directly into `wgpu` screen-space specular puddle reflection, tire splash emitters, and periodic `240 m` city terrain lattices.
- **`#097` — `rooftops.js` + `halls.js` Seamless Street-to-Stairwell-to-Azotea Traversal** (`foreplay-core`, `foreplay-physics` · `MPL-2.0`)
  - *Source:* `j3games/raingame/{rooftops.js, halls.js}`
  - *Win:* Multi-floor interior stairwells, courtyard doorways, and irregular 44,800-tri mosaic rooftop relays with verified collision step clearances.
- **`#098` — `rivals.js` + `radio.js` Patrol Alert Rings, Compass Threat Arcs & Scanner Chatter** (`foreplay-ai`, `foreplay-fps` · `MPL-2.0`)
  - *Source:* `j3games/raingame/{rivals.js, radio.js}`
  - *Win:* Rooftop + street patrol state machines (`patrol -> search -> pursue -> engage`) paired with directional compass threat arcs and live police/rival radio dispatch audio cues.
- **`#099` — `exploration.js` + `lens.js` Diegetic Evidence Photography & Clue Validation** (`foreplay-rpg`, `foreplay-editor` · `MPL-2.0` / `GPL-3.0-only`)
  - *Source:* `j3games/raingame/{exploration.js, lens.js, shopPrints.js}`
  - *Win:* Viewfinder frustum-visibility + subject-coverage scoring for in-world detective photography quests, saving proof prints into persistent casebook galleries.
- **`#100` — `crush.js` + `bumpers.js` Vertex-Deforming Coachwork & Live Hinge Ragdoll Coupling** (`foreplay-physics`, `foreplay-render` · `MPL-2.0`)
  - *Source:* `j3games/raingame/{crush.js, bumpers.js, coachwork.js}` (extends `foreplay-physics::destruction_cloth_crush::CoachworkCrushRig`)
  - *Win:* Drive actual vertex-buffer chassis denting, shattering glass decals, and swinging detached Rapier door/hood joints directly from `CoachworkCrushRig` strain telemetry.
- **`#101` — `boats.js` + `litoral.js` + `rompeolas` Coastal Harbor & Seawall Wave Surge** (`foreplay-render`, `foreplay-physics` · `MPL-2.0`)
  - *Source:* `j3games/raingame/{boats.js, litoral.js, rompeolas/}`
  - *Win:* Seawall spray splashes (`Malecón`-style seawall breakwaters) coupled with moored harbor boat bobbing and tidal shoreline wetting.
- **`#102` — `llaves.js` + `luggage.js` + `verbena.js` Neighborhood Festival & Acoustic Ambience** (`foreplay-ai`, `foreplay-audio` · `MPL-2.0`)
  - *Source:* `j3games/raingame/{llaves.js, luggage.js, verbena.js}`
  - *Win:* Timed neighborhood street gatherings, dynamic ambient soundscape emitters, and trunk/luggage cargo physics.

### B.2 `rosebud` (Social Island Life, Household Sim & Multi-Hub UX) (`#103–#110`)

- **`#103` — Sims-Style Radial Interaction Wheel (`INTERACTION_UX.md`)** (`foreplay-core`, `foreplay-editor` · `MPL-2.0` / `GPL-3.0-only`)
  - *Source:* `j3games/rosebud/ROSEBUD_PLAN.md` (`docs/INTERACTION_UX.md`)
  - *Win:* Context-sensitive segmented pie-menu centered on hovered NPC/prop (`Talk`, `Invite`, `Craft`, `Sit`, `Rest`) with explicit consent confirmation and keyboard/touch parity.
- **`#104` — Household Needs, Pantry Inventory, Paid Shifts & Home Decorating Economy** (`foreplay-rpg` · `MPL-2.0`)
  - *Source:* `j3games/rosebud/ROSEBUD_PLAN.md`
  - *Win:* Four-vital sim loop (energy, hunger, hygiene, social), fridge/pantry supply consumption, shift-work income, and persistent furniture placement in claimable residences.
- **`#105` — Occupied-Seat Arbitration, Doorway Clearance & Surface-Grade Validator** (`foreplay-core`, `foreplay-physics` · `MPL-2.0`)
  - *Source:* `j3games/rosebud/ROSEBUD_PLAN.md`
  - *Win:* Seat reservation tokens (`can_sit`, `stand_exit_probe`), open-doorway vs furniture collision bounds, and automated walking-grade (`<= 0.22`) terrain verification gates.
- **`#106` — Non-Graphic Relationship, Consent, Rejection & Memory Graph** (`foreplay-ai`, `foreplay-rpg` · `MPL-2.0`)
  - *Source:* `j3games/rosebud/ROSEBUD_PLAN.md`
  - *Win:* Bidirectional affinity/trust graph with explicit invitation acceptance/refusal logic, cooldowns, social event thank-yous, and cross-session relationship memories.
- **`#107` — Courtyard Party & Scheduled Concert Event Coordinator** (`foreplay-ai`, `foreplay-core` · `MPL-2.0`)
  - *Source:* `j3games/rosebud/ROSEBUD_PLAN.md`
  - *Win:* Time-of-day event triggers (`Lunch`, `Sunset Sessions`) that invite NPC neighbors, spawn catering/seating interactions, and coordinate group dancing/mingling.
- **`#108` — Multi-World Breadcrumb Travel & Return-Route Portal Stack** (`foreplay-core`, `foreplay-ir` · `MPL-2.0`)
  - *Source:* `j3games/rosebud/src/travel/` & `ROSEBUD_PLAN.md`
  - *Win:* Preserve exact origin scene/coordinates/inventory across nested world transitions (island <-> club <-> mountain <-> temple) with guaranteed visible exit routing.
- **`#109` — Adult-Content / Age-Gate Session Guardrail Primitive** (`foreplay-core` · `MPL-2.0`)
  - *Source:* `j3games/rosebud/ROSEBUD_PLAN.md` (`Access`)
  - *Win:* Standardized engine-level age-gate/content-filter hook (`maturity_tier`, fade-to-black intimacy callback, streamer-safe mode toggle) built cleanly into `ProjectSettingsIr`.
- **`#110` — `rosebud` Browser-Capture Screenshot & E2E Gameplay Regression Spec** (`foreplay-verifier` · `GPL-3.0-only`)
  - *Source:* `j3games/rosebud/ROSEBUD_PLAN.md` (`scripts/life-browser-check.mjs`)
  - *Win:* Automated camera-height daylight/night screenshot & door/seat collision acceptance suite pattern for every Foreplay template world.

### B.3 `spider-city` (Vertical Superhero City & Pendulum Traversal) (`#111–#116`)

- **`#111` — Zero-Download Seeded 1,300-Building 8-District Metropolis Generator** (`foreplay-core`, `foreplay-polyamour` · `MPL-2.0`)
  - *Source:* `j3games/spider-city/src/world/` & `README.md`
  - *Win:* Sub-4-second deterministic city builder generating varied skyscrapers, rooftop water towers, plazas, street canyons, and 8 distinct architectural districts purely from math + seed.
- **`#112` — `spider-city` Automated Cornice Ray-Anchor Scorer, Rope Mesh & Point-Launch Camera** (`foreplay-physics`, `foreplay-core` · `MPL-2.0`)
  - *Source:* `j3games/spider-city/src/swinging/` (extends `foreplay-physics::destruction_cloth_crush::PendulumWebTether`)
  - *Win:* Pair `PendulumWebTether` with spatial-octree building-cornice anchor scoring, dynamic spring-curve web strand rendering, and FOV/camera bank swing juice.
- **`#113` — Omnidirectional Wall-Run, Wall-Crawl & Ledge-Vault Gravity Reorientation** (`foreplay-physics`, `foreplay-core` · `MPL-2.0`)
  - *Source:* `j3games/spider-city/src/player/`
  - *Win:* Smooth local up-vector quaternion slerp onto vertical building facades, window-ledge corner wraps, and upward sprint-leap transitions.
- **`#114` — 6-Archetype Aerial/Ground Melee Combo & Danger-Sense Dodge System** (`foreplay-abilities`, `foreplay-ai` · `MPL-2.0`)
  - *Source:* `j3games/spider-city/src/{combat, enemies}`
  - *Win:* Launcher -> air-juggle -> web-yank -> ground-slam combo state machine with radial offscreen danger-sense dodge flashes and archetype counter-states.
- **`#115` — Zero-Asset Boot-Time Procedural Texture, Material & SFX Synthesizer** (`foreplay-render`, `foreplay-audio` · `MPL-2.0`)
  - *Source:* `j3games/spider-city/src/{audio, world}`
  - *Win:* Generate crisp brick, window grid, concrete, neon signage textures and wind/web-snap/impact audio at boot with zero external `.png`/`.wav` downloads.
- **`#116` — Vertical-City Height-Fog, Helicopter Spotlight & Dynamic Weather Stack** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `j3games/spider-city/src/{weather, effects}`
  - *Win:* Street-canyon volumetric depth haze + wet skyscraper facade reflections + dynamic rain/thunder cycles tuned for high-speed vertical drops.

### B.4 `liquidcraft` (Voxel Hydrology, Non-Newtonian Fluids & Soft Liquid Meshing) (`#117–#122`)

- **`#117` — Dirty-Region Decoupled Voxel-Sim vs. Soft Liquid Surface Mesher** (`foreplay-core`, `foreplay-render` · `MPL-2.0`)
  - *Source:* `j3games/liquidcraft/ARCHITECTURE.md` & `src/voxels/`
  - *Win:* Keep deterministic integer voxel grids authoritative on fixed ticks while publishing bounded dirty-chunk events to asynchronous smooth-surface liquid meshers.
- **`#118` — Cellular Voxel Fluid Flow, Pressure Equalization & Conservation Rules** (`foreplay-physics`, `foreplay-core` · `MPL-2.0`)
  - *Source:* `j3games/liquidcraft/src/fluid/`
  - *Win:* Mass-conserving multi-level voxel water/lava/sludge spread with U-tube pressure propagation up connected pipes and overflow waterfalls.
- **`#119` — `oobleck` Shear-Thickening Non-Newtonian Fluid Physics** (`foreplay-physics` · `MPL-2.0`)
  - *Source:* `j3games/liquidcraft/src/oobleck/`
  - *Win:* Novel gameplay physics where fluid viscosity spikes solid on high-velocity impact (sprint across pools, bounce projectiles) and liquefies under slow sinking!
- **`#120` — `hydrology` + `hydrorig` Pumps, Valves, Waterwheels & Pipe Networks** (`foreplay-rpg`, `foreplay-physics` · `MPL-2.0`)
  - *Source:* `j3games/liquidcraft/src/{hydrology, hydrorig, fluid-transfer}`
  - *Win:* Constructible voxel hydraulic machines (rotary pumps, check valves, siphons, pressure turbines) transferring mixed liquids between vessels.
- **`#121` — Multi-Liquid Phase Mixing, Solidification & Boiling Vaporization** (`foreplay-physics` · `MPL-2.0`)
  - *Source:* `j3games/liquidcraft/src/{fluid, items, recipes}`
  - *Win:* Extend Foreplay's `ChemistryGrid` with voxel-scale liquid-liquid reactions (lava+water -> basalt/steam, acid corrosion, cryo-freezing bridges).
- **`#122` — Sub-Voxel Liquid Meniscus, Flow-Normal & Foam Shader** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `j3games/liquidcraft/src/shaders/` & `LIQUID_RENDERING.md`
  - *Win:* Smooth marching/dual-contour liquid silhouettes over integer voxel cells with advected flow-map streaks and edge foam.

### B.5 `planecrash2` (Trajectory Physics, Rotating Cabin Frame & AVBD Debris) (`#123–#128`)

- **`#123` — Fritsch–Carlson Monotone PCHIP Curve Trajectory Authoring** (`foreplay-core` · `MPL-2.0`)
  - *Source:* `j3games/planecrash2/src/flight/curves.js`
  - *Win:* Shape-preserving cubic Hermite curves (`pchip`) guaranteeing zero overshoot/ringing on cinematic flight paths, camera rails, and recoil envelopes.
- **`#124` — Rotating Body-Frame Apparent Gravity (`gBody = Rᵀ(g − a)`) & Coriolis Cabin Sim** (`foreplay-physics` · `MPL-2.0`)
  - *Source:* `j3games/planecrash2/src/flight/flight.js`
  - *Win:* Simulate loose cabin luggage, passengers, and drinks inside wildly pitching/rolling vehicles/aircraft/spaceships with exact Euler, centrifugal, and Coriolis terms without world-scale jitter.
- **`#125` — Augmented Vertex Block Descent (`AVBD`) Rigid/Soft Debris Solver** (`foreplay-physics` · `MPL-2.0`)
  - *Source:* `j3games/planecrash2/ARCHITECTURE.md` (`three-avbd`)
  - *Win:* High-stability penalty-augmented vertex block descent constraint solver resisting explosion under violent high-G impacts and stacked cabin debris.
- **`#126` — Post-Impact Floating Fuselage Ocean Probe Heave/Pitch/Roll Coupling** (`foreplay-physics`, `foreplay-render` · `MPL-2.0`)
  - *Source:* `j3games/planecrash2/src/flight/system.js`
  - *Win:* Critically damped 5-point sea-surface height sampler driving floating wrecks, rafts, and half-submerged cabins smoothly on GERSTNER/JONSWAP swells.
- **`#127` — Synchronized Disaster Beat-Timeline & Deterministic `t`-Seek Capture** (`foreplay-core`, `foreplay-verifier` · `MPL-2.0` / `GPL-3.0-only`)
  - *Source:* `j3games/planecrash2/src/director/timeline.js` & `flight/check.mjs`
  - *Win:* Fast-forward fixed `1/60s` simulation + physics verification assertions (`nzMin..nzMax`, `bankMax`, `machMax`) directly from CLI/harness.
- **`#128` — Cabin Structural Stress, Tear-Away Hull Sections & Water Ingress** (`foreplay-physics` · `MPL-2.0`)
  - *Source:* `j3games/planecrash2/src/{cabin, ocean}`
  - *Win:* Dynamic rising interior flood plane + doorway pressure differentials + flickering emergency cabin lighting coupled to hull breach state.

### B.6 `submariner` (Acoustic Stealth, Hydrophone & Compartment Sim) (`#129–#134`)

- **`#129` — Bearing-Only Passive Hydrophone with `ownShipMask` Self-Noise Occlusion** (`foreplay-audio`, `foreplay-fps` · `MPL-2.0`)
  - *Source:* `j3games/submariner/src/hydrophone-ui.js` (`ownShipMask`, `passiveResponse`)
  - *Win:* Authentic acoustic stealth where only bearing/confidence/source type reach the sonar operator—never cheating world coordinates—masked realistically by player speed, throttle, and active bilge pumps!
- **`#130` — Multi-Band Acoustic Filter Discrimination (`low` Screw / `mid` Machinery / `high` Cavitation)** (`foreplay-audio` · `MPL-2.0`)
  - *Source:* `j3games/submariner/src/hydrophone-ui.js` & `audio.js`
  - *Win:* Real-time bandpass synthesis synthesizing distinct propeller blade-rate rhythms, diesel/electric hums, and hull cavitation for player audio deduction.
- **`#131` — Multi-Station Submarine Crew & Interior Compartment Pump/Flooding Sim** (`foreplay-rpg`, `foreplay-ai` · `MPL-2.0`)
  - *Source:* `j3games/submariner/src/{interior.js, crew.js, crew-casualties.js, crew-intelligence.js}`
  - *Win:* Compartment watertight bulkhead graph, crew stamina/injury dispatch, quiet-running electrical power rationing, and ballast/trim valves.
- **`#132` — Periscope & Listening-Room Diegetic Station Switching** (`foreplay-core` · `MPL-2.0`)
  - *Source:* `j3games/submariner/src/{periscope-station.js, listening-station.js}`
  - *Win:* Seamless physical camera + input-layer takeover when manning periscopes, sonar dials, dive planes, or turrets without cutting world simulation.
- **`#133` — Crush-Depth Hull Creak, Depth-Charge Shockwaves & Thermal Layer Scattering** (`foreplay-audio`, `foreplay-physics` · `MPL-2.0`)
  - *Source:* `j3games/submariner/src/{ocean.js, combat.js}`
  - *Win:* Depth-dependent thermocline acoustic shadow zones + procedural hull groaning foley synced to hydrostatic pressure margin.
- **`#134` — Deterministic Patrol Campaign & Keepsake Progression State** (`foreplay-rpg` · `MPL-2.0`)
  - *Source:* `j3games/submariner/src/{campaign.js, keepsakes.js}`
  - *Win:* Persistent patrol logbook, supply scarcity across multi-day voyages, and emotional crew keepsakes surviving losses.

### B.7 `slowroads`, `zendrive`, `stereopolis` & Other `j3games` Goldmines (`#135–#148`)

- **`#135` — `slowroads` Infinite Spline Midline & Horizon Terrain Streaming (`Alea` PRNG)** (`foreplay-core` · `MPL-2.0`)
  - *Source:* `j3games/slowroads/_app/immutable/chunks/` (`DevMidlineGenerator`, `DriftmasMidlineGenerator`, `HillsHeightmap`)
  - *Win:* Stream endless zero-repeat scenic highways with continuous curvature banking, guardrails, bridge crossings, and procedural roadside conifers at < 1 ms/frame.
- **`#136` — `slowroads` Continuous Biome/Weather/Season Morphing Shader** (`foreplay-render` · `MPL-2.0`)
  - *Source:* `j3games/slowroads/`
  - *Win:* Real-time sun-angle, fog-density, foliage tint, and road-surface wetness interpolation across 100s of kilometers of continuous travel.
- **`#137` — `zendrive` Arcade Drift Slip-Angle Boost & Flow Track Scoring** (`foreplay-physics` · `MPL-2.0`)
  - *Source:* `j3games/zendrive/js/{car.js, physics.js, track.js, vfx.js}`
  - *Win:* Snappy counter-steer drift initiation, slip-angle heat multiplier, speed-pad chaining, and procedural ribbon race-track banking.
- **`#138` — `stereopolis` Marsh Hovercraft Air-Cushion & Wetland Foliage Flattening** (`foreplay-physics`, `foreplay-render` · `MPL-2.0`)
  - *Source:* `j3games/stereopolis/src/game/{hovercraft.js, hovercraft-handling.js}` & `src/world/{wetland-contact.js, wetland-splats.js}`
  - *Win:* Skirt-pressure hovercraft slide physics over water/mud + GPU contact splat buffer trampling reeds and leaving muddy wakes.
- **`#139` — `stereopolis` `leased-cast.js` Zero-Spike NPC Actor Pooling & `inertialize.js`** (`foreplay-core`, `foreplay-ai` · `MPL-2.0`)
  - *Source:* `j3games/stereopolis/src/game/{leased-cast.js, inertialize.js, wall-climb.js}`
  - *Win:* Pre-allocated NPC actor slot leasing + lightweight JS/Rust inertialization curves eliminating spawn/despawn frame hitches.
- **`#140` — `xirtus-humankit` Automated 5-Dialect Rigmap Validator & GLB LOD Pipeline** (`foreplay-assets`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Source:* `j3games/xirtus-humankit/{rigmaps/, pipeline/optimize.ts, pipeline/retarget.ts, runtime/lod.ts}`
  - *Win:* Cross-check `humanik`, `makehuman`, `metahuman`, `mixamo`, and `rigify` bone contracts at cook time and auto-generate 4-tier humanoid LODs + equipment anchors.
- **`#141` — `xverse` / `xmetaspace` Cross-World Portal Gate & Signed Passport Inventory** (`foreplay-core`, `foreplay-net` · `MPL-2.0`)
  - *Source:* `j3games/xverse/src/{gate.js, architecture-quality.js, shore-mesh.js}` & `xmetaspace/packages/{passport-core, xmeta-sdk}`
  - *Win:* Cryptographically signed portable avatar/gear passports crossing between independent user-created Foreplay worlds via seamless rendered portal previews.
- **`#142` — `xverse` `shore-mesh.js` & `landscape-brush.js` Runtime Sculpting Brushes** (`foreplay-polyamour`, `foreplay-editor` · `MPL-2.0` / `GPL-3.0-only`)
  - *Source:* `j3games/xverse/src/{shore-mesh.js, landscape-brush.js}`
  - *Win:* Automatic shoreline foam/sand apron mesh synthesis whenever terrain intersects water levels, editable live in-world.
- **`#143` — `valleygirlofdeath` Territory Reclamation, Slayer Gauge & Karma-Branched Powers** (`foreplay-rpg`, `foreplay-abilities` · `MPL-2.0`)
  - *Source:* `j3games/valleygirlofdeath/OPEN_WORLD_PLAN.md`
  - *Win:* Open-world district liberation state (changing sky/crowd/patrols visibly on capture) + environmental energy absorption + moral alignment skill branches.
- **`#144` — `mendalhop` `timemagic.js` Reversible Time-Clone Puzzles & `fractals.js` Worlds** (`foreplay-core`, `foreplay-render` · `MPL-2.0`)
  - *Source:* `j3games/mendalhop/js/{timemagic.js, fractals.js, flow.js}`
  - *Win:* Player spawns cooperative past-self time-clones that replay recorded inputs against deterministic puzzle switches inside fractal SDF arenas.
- **`#145` — `suprasurfer` Ground-Up Unified Tubular Barrel Mesh & Rider Flow (`DESIGN.md`)** (`foreplay-render`, `foreplay-physics` · `MPL-2.0`)
  - *Source:* `j3games/suprasurfer/DESIGN.md`
  - *Win:* Replace disjoint ocean+spline-wave seams with a single continuous parametric surfing wave surface where lip, curl, barrel wall, and flats share one vertex grid and one rider tube-carve motion model!
- **`#146` — `onslaught-shooter/heatsink` Thermal Ramjet Boost & Heat-Sink Drone Racing** (`foreplay-physics`, `foreplay-fps` · `MPL-2.0`)
  - *Source:* `j3games/onslaught-shooter/README.md` (`heatsink`, `gigacity`)
  - *Win:* Coupled thermal-throttle drone combat racing where rain cools overheated ramjets and high-risk close passes recharge shields, inside single-seed WebGPU megacities (`gigacity`).
- **`#147` — `onslaught-shooter/powder-rush` GPU Height-Field Snow Displacement & Carving Shaders** (`foreplay-render`, `foreplay-physics` · `MPL-2.0`)
  - *Source:* `j3games/onslaught-shooter/README.md` (`powder-rush`) + `foreplay-render::weather_surface`
  - *Win:* Upgrade `weather_surface.rs` 2D cell grid into live GPU tessellated snow-trench normal/height displacement textures with sparkling subsurface snow rim lighting.
- **`#148` — `onslaught-shooter/luminous-garden` Bioluminescent Soft-Body Creature Kinematics** (`foreplay-render`, `foreplay-core` · `MPL-2.0`)
  - *Source:* `j3games/onslaught-shooter/README.md` (`luminous-garden`, `cephalod`)
  - *Win:* Procedural spring-chain jellyfish/cephalopod bell propulsion + subsurface bioluminescent glow shaders reacting to ambient sound/currents.

### B.8 Sibling Repo Deep Integration (`Klank`, `PMS`, `Moan`, `Sex`, `SexChips`, `soma`) & Rust Ports (`#149–#165`)

- **`#149` — Wire `Klank` Zero-Alloc Modal + 2D Givens Waveguide Percussion into `foreplay-audio`** (`foreplay-audio` · `MPL-2.0`)
  - *Source:* `/Users/xmacbookm5/Projects/Klank/src/{klank.rs, dsp.rs, reverb.rs}`
  - *Win:* Replace sample-based footstep/impact/percussion banks with `Klank`'s 4 ZDF modal filters + 4 Bessel-weighted geometry overtones (`CircularMembrane`, `ChladniPlate`, `FreeBar`, `HollowShell`) + von Kármán tension stiffening + 2D Givens scattering.
- **`#150` — Wire `Klank` 5-Domain Deterministic `Wear` & 12-Room Acoustic Stage Model** (`foreplay-audio` · `MPL-2.0`)
  - *Source:* `/Users/xmacbookm5/Projects/Klank/src/{wear.rs, instrument.rs}`
  - *Win:* Age weapons, armor, footsteps, and instruments physically over gameplay duration (patina/detune/damping) using deterministic `Wear` states.
- **`#151` — Wire `pms-physicalmodelingsynthesis` Phase-Locked Stick-Slip Bowed Strings** (`foreplay-audio` · `MPL-2.0`)
  - *Source:* `/Users/xmacbookm5/Projects/pms-physicalmodelingsynthesis/crates/{pms-strings, pms-instruments, pms-reverb}`
  - *Win:* Synthesize expressive dynamic orchestral/folk string swells and horror dissonance tensions dynamically at runtime with zero multi-GB sample libraries.
- **`#152` — `PMS` NeSS 1D Webster Horn FDTD & Bernoulli Brass Lip Solver** (`foreplay-audio` · `MPL-2.0`)
  - *Source:* `/Users/xmacbookm5/Projects/pms-physicalmodelingsynthesis/README.md` & `docs/WINDS.md`
  - *Win:* Upgrade simple single-delay bore models to a true 1D Webster horn finite-difference solver + Bernoulli lip reed for rich procedural brass fanfares and alarms.
- **`#153` — Wire `Moan` (`moan-core`) Vocal Tract Formant & Phoneme Lip-Sync Synthesizer** (`foreplay-audio`, `foreplay-core` · `MPL-2.0`)
  - *Source:* `/Users/xmacbookm5/Projects/Sex/crates/moan-core/src/{vocal.rs, phonemes.rs, pronounce.rs}`
  - *Win:* Generate expressive crowd murmurs, monster roars, effort grunts, and procedural dialogue phonemes + viseme curves directly on-device without shipping GBs of voice lines.
- **`#154` — Wire `Moan` (`moan-core`) Non-Destructive Audio-to-MIDI & Time-Stretch (`stretch`/`warp`)** (`foreplay-audio`, `foreplay-editor` · `MPL-2.0` / `GPL-3.0-only`)
  - *Source:* `/Users/xmacbookm5/Projects/Sex/crates/moan-core/src/{audio_to_midi.rs, stretch.rs, warp.rs, voice_cleanup.rs}`
  - *Win:* Auto-extract beat/pitch transients from user audio stems inside Foreplay's Logic-style timeline and warp clips cleanly to game tempo.
- **`#155` — Port `Sex/crates/sex-3d` Advanced CAD, Retopo, Grease Pencil & Pipe DSL** (`foreplay-polyamour` · `MPL-2.0`)
  - *Source:* `/Users/xmacbookm5/Projects/Sex/crates/sex-3d/src/{cad_sketch.rs, hard_surface.rs, retopo.rs, grease_pencil, pipe_dsl.rs, print_prep.rs, uv_pro.rs}`
  - *Win:* Add parametric 2D-sketch-to-extrude CAD modeling, automated quad-dominant retopology, 3D storyboard Grease Pencil strokes, and node-graph `pipe_dsl` inside `foreplay-polyamour`.
- **`#156` — Wire `Sex/crates/drag-vmm` Hardware-Isolated Untrusted Mod/Server Hypervisor** (`foreplay-platform`, `foreplay-script` · `MPL-2.0`)
  - *Source:* `/Users/xmacbookm5/Projects/Sex/crates/drag-vmm/src/{vmm.rs, virtio.rs, policy.rs}`
  - *Win:* Execute untrusted multiplayer mods or user-generated scripts inside lightweight VMM/PKU sandboxes with strict memory/syscall policy enforcement.
- **`#157` — Integrate `Sex/crates/gaze-core` & `loom-core` Asset Triage, Contact Sheets & Dedup** (`foreplay-assets`, `foreplay-editor` · `MPL-2.0` / `GPL-3.0-only`)
  - *Source:* `/Users/xmacbookm5/Projects/Sex/crates/{gaze-core, loom-core}/src/`
  - *Win:* Content-addressed BLAKE3/FNV dedup (`loom-core`) + HDR develop/contact-sheet texture library browser (`gaze-core`) inside Foreplay's AssetLib workspace.
- **`#158` — Port `sex-3d/src/import_unity.rs` & `import_unreal.rs` + `compositor`** (`foreplay-porthost`, `foreplay-render` · `GPL-3.0-only` / `MPL-2.0`)
  - *Source:* `/Users/xmacbookm5/Projects/Sex/crates/sex-3d/src/{import_unity.rs, import_unreal.rs, compositor}`
  - *Win:* Import Unity `.prefab`/`.unity` transforms/meshes and build node-based render compositing (bloom, lens flare, halation, chromatic aberration) directly into Foreplay.
- **`#159` — Wire Real `Sex` SASOS PKU Canonical VA Protection Views (`PR #411`)** (`foreplay-platform` · `MPL-2.0`)
  - *Source:* `/Users/xmacbookm5/Projects/Sex/ARCHITECTURE.md` & `/Users/xmacbookm5/Projects/SexChips/INTEGRATION_READINESS.md`
  - *Win:* Replace mocked PKU handle fields with genuine SexOS canonical VA-to-PA `DomainId` grant/revoke views across runtime, AI harness, and Silk compositor.
- **`#160` — Wire `SexChips` Multi-ISA Hardware View HAL (Armv9 S1POE / RV64 Sv39 / Apple Silicon)** (`foreplay-platform` · `MPL-2.0`)
  - *Source:* `/Users/xmacbookm5/Projects/SexChips/{Sex_ArmV9, Sex_RiscV, Sex_Apple, INTEGRATION_READINESS.md}`
  - *Win:* Bring Foreplay's zero-copy capability ring-buffers onto Armv9 POE, RISC-V Sv39, and Apple Silicon unified memory boards cleanly.
- **`#161` — Integrate `soma` Contract (`soma.manifest/0.1`, `soma.craft/0.1`) Epoch Weight Bundles** (`foreplay-ai`, `foreplay-assets` · `MPL-2.0`)
  - *Source:* `/Users/xmacbookm5/Projects/soma/{soma-rs, soma-sleep}/CONTRACT.md`
  - *Win:* Load versioned, content-hashed unfused LoRA `.craft` weight deltas pinned to compact base models for specialized NPC factions/personalities.
- **`#162` — Integrate `soma-sleep` Offline/Idle Episodic Consolidation Loop** (`foreplay-ai`, `foreplay-harness` · `MPL-2.0` / `GPL-3.0-only`)
  - *Source:* `/Users/xmacbookm5/Projects/soma/soma-sleep/`
  - *Win:* Convert raw gameplay encounter logs (`episodes.jsonl`) during save/rest/idle cycles into consolidated memory summaries and compact policy updates.
- **`#163` — Deepen `veloren` Rust Voxel Chunk LOD & Server Climate/Erosion Sync** (`foreplay-core`, `foreplay-net` · `MPL-2.0`)
  - *Source:* Remaining RustPorts backlog (`veloren`)
  - *Win:* Streaming 256×256 km voxel LoD continents with deterministic atmospheric moisture/temperature/wind-field synchronization over network.
- **`#164` — `n64recomp`-Style Static Microcode / Legacy Shader-to-WGSL HLE Lifting** (`foreplay-porthost`, `foreplay-render` · `GPL-3.0-only` / `MPL-2.0`)
  - *Source:* Remaining RustPorts backlog (`n64recomp`, `zelda64recomp`)
  - *Win:* Extend `static_recomp_hal.rs` with fixed-function RSP/RDP/GXM/TEV combiner-to-WGSL AST synthesis so clean-room ports render natively in `wgpu 30`.
- **`#165` — `OpenTTD` Path-Based Rail Signals & `Factorio` Pipe Fluid-Box Networks** (`foreplay-rpg`, `foreplay-core` · `MPL-2.0`)
  - *Source:* Remaining RustPorts backlog (`OpenTTD`, `Factorio`)
  - *Win:* Upgrade `factory_waves.rs` with path-based block reservation rail switches and pressure-head fluid boxes updating at 60/120 Hz for mega-factories.

---

## 5. Section C (`#166–#240`): Leaner-Than-C++ Core Engine Reinvention (`64 KiB` Micro-Builds to `200 GB` AAA)

> **Scope:** Replacing V1 CPU prototypes/scaffolds with genuine hardware-wired WGSL/Vulkan/Metal/WebGPU compute pipelines, explicit SIMD SoA kernels, `<= 64–128 KiB` `no_std` WebGPU micro-builds, out-of-core `200 GB` streaming, and deep V2 optimization across all 24 crates.

### C.1 Upgrading V1 CPU Render Scaffolds to Real Hardware WGSL Pipelines (`#166–#178`)

- **`#166` — Wire `visbuf_pipeline.rs` to Real GPU Two-Pass Hi-Z + `MultiDrawIndirectCount`** (`foreplay-render` · `MPL-2.0`)
  - *Gap:* `visbuf_pipeline.rs` currently computes `VisBuffer` on CPU vectors (`wgpu_backend.rs` still draws per-mesh Forward+).
  - *Win:* Dispatch `hiz_cull_pass1.wgsl` -> `multi_draw_indexed_indirect_count` -> `hiz_downsample.wgsl` -> `hiz_cull_pass2.wgsl` entirely on GPU with zero CPU instance loops.
- **`#167` — Wire 64-Bit Atomic `VisBuffer` Software+Hardware Hybrid Rasterizer in WGSL** (`foreplay-render` · `MPL-2.0`)
  - *Gap:* Sub-pixel Nanite/VeloCluster micro-triangles currently lack WGSL atomic `VisBuffer` compute rasterization.
  - *Win:* Rasterize large meshlets via hardware `VS/FS` (`atomicMax` `u64` packed `(depth_u32, cluster_tri_u32)`) and sub-pixel meshlets via WGSL compute `atomicMax`, eliminating quad overdraw.
- **`#168` — Wire Single-Pass Workgroup `InlineFntc` Tile Material Shade (`unpack2x16float`)** (`foreplay-render` · `MPL-2.0`)
  - *Gap:* `neural_microframe.rs` evaluates `.fntc` on CPU slices; `ntc.rs` has tile decode WGSL not yet fused into VisBuffer shade.
  - *Win:* Load `12.28 KiB` `.fntc` MLP weights once into `var<workgroup>` per `8×8`/`16×16` screen tile, classify material IDs by tile bitmask, and evaluate 13 PBR channels with zero intermediate G-Buffer VRAM!
- **`#169` — Hardware `wgpu` Subgroup Wave-Ops (`enable subgroups;`) VisBuffer Compaction** (`foreplay-render` · `MPL-2.0`)
  - *Gap:* Cluster culling & tile classification use naive scalar loops instead of wave-level ballots/prefix sums.
  - *Win:* Use WGSL `subgroupBallot` / `subgroupExclusiveAdd` (with automatic fallback) for 4–8× faster GPU stream compaction on Apple Silicon, RDNA, and Ampere.
- **`#170` — Wire `lumen_zero.rs` + `cwbvh_batch_ray.rs` into Persistent WGSL Compute Raytracer** (`foreplay-render` · `MPL-2.0`)
  - *Gap:* `lumen_zero.rs` and `cwbvh_batch_ray.rs` are CPU reference implementations not called by `wgpu_backend.rs`.
  - *Win:* Execute 8-wide compressed `Cwbvh8` traversal (`80 B/node`) inside persistent-thread WGSL compute + 2×2 temporal checkerboard + `RestirReservoir` spatial/temporal reuse.
- **`#171` — Real-Time WGSL `RadianceCascades` 2D/3D Probe Hierarchy** (`foreplay-render` · `MPL-2.0`)
  - *Gap:* Mid-field `8..120 m` GI needs true GPU bilinear/trilinear cascade merging without probe light-leaking.
  - *Win:* Dispatch compute `RadianceCascades` interval ray-marching over sparse distance fields + Surface Cache hits with zero GI shimmer.
- **`#172` — GPU `RestirDi` + `RestirGi` Reservoir Temporal Validation & M-Clamping** (`foreplay-render` · `MPL-2.0`)
  - *Gap:* Current `wavefront_restir.rs` lacks motion-vector disocclusion rejection & Jacobian determinant bias correction.
  - *Win:* Clamp historical sample counts, verify visibility shadow rays on temporal reuse, and achieve unbiased multi-light direct/indirect lighting at 1 ray/pixel.
- **`#173` — Wire `velo_cluster.rs` Continuous QEM Meshlet DAG Simplifier (`foreplay-polyamour` -> `foreplay-render`)** (`foreplay-polyamour`, `foreplay-render` · `MPL-2.0`)
  - *Gap:* `velo_cluster.rs` defines LOD state structs, but actual edge-collapse QEM hierarchy DAG generation is missing.
  - *Win:* Build METIS/graph-partitioned `64-vert / 128-tri` meshlet groups merging `4->2->1` up a watertight LOD DAG with guaranteed screen-space geometric error thresholds.
- **`#174` — Automated Octahedral Impostor Baker & Zero-Pop Cross-Fade Shader** (`foreplay-render`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Gap:* `console_magic.rs` defines octahedral impostor concepts without an automated GPU atlas baker.
  - *Win:* Render `8×8` / `16×16` orthographic viewhemisphere albedo+normal+depth atlases at cook time so distant trees/buildings collapse to 2 triangles (`1` instanced indirect draw!).
- **`#175` — Wire `destructible_meshlet.rs` Dirty-Cluster GPU Buffer Sub-Allocation** (`foreplay-render`, `foreplay-physics` · `MPL-2.0`)
  - *Gap:* Runtime meshlet fractures need a lock-free GPU ring-allocator so rebuilding broken objects never stalls frames.
  - *Win:* Sub-allocate `MeshletPage` slots in a persistent GPU heap; fracture only re-uploads modified clusters (< 0.1 ms).
- **`#176` — Wire `vram_lean.rs` (`TransientVramAliaser`) to Real `wgpu` / Vulkan / Metal Placed Aliased Heaps** (`foreplay-render` · `MPL-2.0`)
  - *Gap:* `TransientVramAliaser` computes interval packing on CPU while `wgpu_backend.rs` allocates independent full-lifetime textures.
  - *Win:* Share physical GPU heap memory across disjoint passes (`VisBuffer` -> `ShadowWork` -> `ReSTIRScratch` -> `Bloom`), cutting transient VRAM usage by 45–60%.
- **`#177` — WGSL Vertex-Pulling `12-Byte` `QuantizedMeshletVertex` Unpacker** (`foreplay-render` · `MPL-2.0`)
  - *Gap:* Standard vertex buffers still consume 32–48 B/vert instead of `12 B/vert`.
  - *Win:* Pull packed `[u16;3]` + `[i8;2]` octahedral normal + `[u16;2]` UV directly from storage buffers inside WGSL, reducing memory bandwidth 4×.
- **`#178` — Upgrade `bobbin_jit.rs` to Real SPIR-V / WGSL Dead-Code Constant-Folder & Disk PSO Cache** (`foreplay-render` · `MPL-2.0`)
  - *Gap:* `bobbin_jit.rs` currently writes mock `BOBN` headers rather than compiling real shaders.
  - *Win:* Constant-fold Naga/WGSL specialization flags (`HAS_NORMAL_MAP`, `LIGHT_COUNT_TIER`, `USE_FNTC`) before driver compilation + persist `wgpu::PipelineCache` across boots for zero PSO hitches.

### C.2 CPU ECS, SIMD Batch Kernels & Zero-Alloc Lock-Free Runtime (`#179–#192`)

- **`#179` — Explicit SIMD (`wide` / NEON / AVX2) SoA Transform Hierarchy Propagation** (`foreplay-core` · `MPL-2.0`)
  - *Gap:* `SceneTree` updates transforms scalar entity-by-entity across Bevy queries.
  - *Win:* Pack `Transform3D` columns into `64-byte` aligned `f32x8` / `f32x4` lanes per depth level (`parent -> child`) propagating 100k transforms in < 0.25 ms.
- **`#180` — SIMD Batch Skinning Matrix Palette & Dual-Quaternion Evaluator** (`foreplay-core`, `foreplay-render` · `MPL-2.0`)
  - *Gap:* CPU-side animation evaluation scalar-loops over bones and clips.
  - *Win:* Evaluate 4–8 bone TRS/slerp blends simultaneously using SIMD lanes for massive crowd/AI simulations and software-fallback render paths.
- **`#181` — SIMD Broadphase Frustum Sphere/OBB Culling & Ray-Batch Acceleration** (`foreplay-core`, `foreplay-physics` · `MPL-2.0`)
  - *Gap:* Scalar frustum/physics culling burns CPU cycles on large open worlds.
  - *Win:* Test 8 bounding spheres against 6 frustum planes in 24 SIMD multiply-adds; cull 100k entities in < 0.1 ms.
- **`#182` — Lock-Free Work-Stealing Fiber Task Graph Over `foreplay-platform`** (`foreplay-platform`, `foreplay-core` · `MPL-2.0`)
  - *Gap:* Subsystems run mostly sequentially on the main thread without fine-grained fiber work-stealing.
  - *Win:* Chase-Lev work-stealing deque pinning real-time audio (`cpal`) and physics to dedicated cores while parallelizing AI, animation, PCG, and visibility.
- **`#183` — Lock-Free Triple-Buffered Frame Telemetry & Ring Profiling Counters** (`foreplay-platform`, `foreplay-core` · `MPL-2.0`)
  - *Gap:* Mutex-locked stats/counters risk priority inversion on audio/physics threads.
  - *Win:* Pre-allocated SPSC cache-line-padded telemetry rings feeding `foreplay-editor` without atomic contention.
- **`#184` — True Zero-Copy `mmap` / `rkyv`-Aligned `.fpck-v2` Cold-Boot Loader (`< 5 ms`)** (`foreplay-player`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Gap:* `zero_parse_boot.rs` validates byte slices in memory; runtime `.fscn` loading in `hydration.rs` still parses JSON/text.
  - *Win:* `mmap` `.sexpkg-zero` directly with 64-byte aligned `#[repr(C)]` `SceneSoaColumn`s + validated bounds—booting multi-GB worlds in `< 5 ms` with zero parser allocations!
- **`#185` — `IrScene` Binary Delta Patching for Live Hot-Reload & Save Files** (`foreplay-ir`, `foreplay-rpg` · `MPL-2.0`)
  - *Gap:* Full scene saves rewrite entire `.fscn` text structures.
  - *Win:* Store compact binary XOR/field-delta patches against base `.fpck-v2` slabs so quicksaves take `< 0.5 ms` and `< 50 KB`.
- **`#186` — Async Background IO Ring (`io_uring` / Apple `dispatch_io` / Web `ReadableStream`)** (`foreplay-platform` · `MPL-2.0`)
  - *Gap:* Synchronous `std::fs::read` blocks asset streaming threads on large packs.
  - *Win:* Non-blocking OS-native async page reads behind `foreplay-platform` feeding GPU staging rings smoothly.
- **`#187` — Cross-Architecture Deterministic Fixed-Point (`FixedQ47_16` + `libm`) Physics Mode** (`foreplay-physics`, `foreplay-core` · `MPL-2.0`)
  - *Gap:* `enhanced-determinism` Rapier still uses IEEE-754 floats; FMA differences across WebGPU/ARM/x86 can diverge long lockstep runs.
  - *Win:* Toggleable fixed-point `i64` / soft-float determinism mode guaranteeing bit-identical 10,000-tick multiplayer across WASM, macOS M-series, Windows, Linux, and SexOS.
- **`#188` — Deterministic Seeded PRNG Tree (`SplitMix64` / `Philox4x32` Per-Entity Streams)** (`foreplay-core` · `MPL-2.0`)
  - *Gap:* Shared global RNGs break determinism when entity iteration order changes.
  - *Win:* Counter-based `Philox` keyed by `(world_seed, tick, entity_gen_id)` so AI, loot, VFX, and PCG remain order-independent and rollback-safe.
- **`#189` — Incremental Dirty-Subtree Bitmask Propagation & Spatial Hash Index** (`foreplay-core` · `MPL-2.0`)
  - *Gap:* Checking unchanged static props wastes per-frame iteration time.
  - *Win:* Bitset-indexed dirty transform/bounds queues skip 99% of static scenery each tick in O(dirty) time.
- **`#190` — Generational Sparse-Set Archetype Compaction Without `Entity` Fragmentation** (`foreplay-core` · `MPL-2.0`)
  - *Gap:* Rapidly spawning/despawning bullets/debris fragments Bevy/ECS archetype chunks over hours of play.
  - *Win:* Pooled pre-warmed entity ring slabs for transient VFX/projectiles/debris keeping memory completely flat over 24-hour marathons.
- **`#191` — Release-Build Strict Zero-Heap-Alloc Enforcement Gate (`CountingAllocator`)** (`foreplay-verifier` · `GPL-3.0-only`)
  - *Gap:* Only selected render structs verify zero-alloc behavior; `hydration.rs` and gameplay loops can still allocate silently.
  - *Win:* Wrap CI steady-state playtest ticks (`tick 60..600`) in an atomic global-allocator guard failing immediately if `malloc`/`realloc` is called on hot paths!
- **`#192` — Automated `std::mem::size_of` Cache-Line Packing Lint Across Hot Components** (`foreplay-verifier` · `GPL-3.0-only`)
  - *Gap:* Component bloat silently ruins L1/L2 cache density as fields get added.
  - *Win:* Compile-time/test-time struct-size assertions (`TransformSoa == 64 B`, `CompactFrameV2 == 18 B`, `VatInstance == 64 B`).

### C.3 `<= 64–128 KiB` Ultra-Lean WebGPU & Micro-Runtime Profile (`#193–#208`)

- **`#193` — `no_std` + Minimal-Alloc Micro-Kernel Feature Profile (`foreplay-ir`, `foreplay-core`)** (`foreplay-ir`, `foreplay-core` · `MPL-2.0`)
  - *Gap:* `foreplay-core` pulls full `std`, `serde_json`, and Bevy reflection into every build, inflating WASM sizes to megabytes.
  - *Win:* Add `--no-default-features --features micro` compiling a fixed-arena ECS + transform + input loop in `< 18 KiB` WASM!
- **`#194` — `no_std` Micro-Render Profile (`wgpu` / WebGPU Raw JS-Bridge Import Shim)** (`foreplay-render`, `foreplay-platform` · `MPL-2.0`)
  - *Gap:* `wgpu-core` + `naga` inside WASM weighs ~1–3 MB alone.
  - *Win:* On browser micro-builds (`<= 64–128 KiB`), emit a thin `1.8 KiB` JS WebGPU command-ring import shim while keeping the exact same `RenderGraph` Rust API!
- **`#195` — `no_std` Micro-Physics (`Ballistic + Swept Capsule + Analytic SDF`) Mode** (`foreplay-physics` · `MPL-2.0`)
  - *Gap:* Full `rapier3d` adds hundreds of KiB to WASM even for simple arcade/skate/SDF games.
  - *Win:* Lightweight `micro_physics` feature providing swept-sphere/capsule SDF collision + spring suspension + Verlet chains in `< 12 KiB`.
- **`#196` — `no_std` Zero-Sample `Klank`/`PMS` Micro-Audio Worklet Profile** (`foreplay-audio` · `MPL-2.0`)
  - *Gap:* `symphonia` + `cpal` bloat tiny WebGPU builds when procedural audio suffices.
  - *Win:* Strip decoders via feature flag and emit a `< 8 KiB` WASM `AudioWorkletProcessor` running `Klank` + `PMS` waveguide synths directly.
- **`#197` — 64-KiB Demoscene Procedural Scene Mode (SDF + Analytic Materials + Palette LUTs)** (`foreplay-render`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Gap:* `console_magic.rs` defines 1-byte palette LUTs and analytic math materials without an end-to-end exporter mode.
  - *Win:* Compile entire stylized 3D worlds (`spider-city`/`suprasurfer`-style) into `< 64 KiB` self-contained WebGPU HTML/WASM cartridges!
- **`#198` — Automated `wasm-opt -Oz` + `lto="fat"` + `panic="abort"` + Brotli Size Gate** (`foreplay-export`, `foreplay-verifier` · `GPL-3.0-only`)
  - *Gap:* Current `wasm_webgpu.rs` packs `.fpck` into WASM without binary-size budget optimization or CI size enforcement.
  - *Win:* Strip formatting machinery (`core::fmt`), run `wasm-opt -Oz`, and assert hard `<= 64 KiB` / `<= 128 KiB` size caps in `foreplay-verifier`.
- **`#199` — Compile-Time WGSL Minifier, Constant Folder & Identifier Mangler** (`foreplay-export`, `foreplay-render` · `GPL-3.0-only` / `MPL-2.0`)
  - *Gap:* Multi-KB verbose WGSL strings inflate micro-builds and shader parse times.
  - *Win:* Strip comments/whitespace, dead uniforms, and shorten internal WGSL symbols at build time (60–75% smaller shader payload).
- **`#200` — Procedural Noise-Texture & Normal-Map Synthesizers Replacing `.png` Assets** (`foreplay-render`, `foreplay-polyamour` · `MPL-2.0`)
  - *Gap:* Even small games ship megabytes of tiled rock/wood/concrete textures.
  - *Win:* Bake or evaluate GPU Voronoi, Worley, Gabor, fBm, and woven-fabric PBR maps in `< 2 KB` of WGSL math.
- **`#201` — Byte-Compact Meshlet Quantization (`8-Byte` Ultra-Micro Vertex Variant)** (`foreplay-render` · `MPL-2.0`)
  - *Gap:* When micro-cartridges ship small bespoke meshes, `12-48 B/vert` still dominates payload size.
  - *Win:* Add `[u10;3]` quantized local pos + `[i8;2]` normal + `[u8;2]` UV (`8 B/vert`) + delta-varint index encoding for `5–8×` smaller mesh payloads.
- **`#202` — Fontless Vector Glyph / Signed-Distance-Field UI Renderer (`< 4 KiB` Text)** (`foreplay-render`, `foreplay-core` · `MPL-2.0`)
  - *Gap:* Bundling `cosmic-text` + `.ttf` font files adds `300 KB–2 MB` to WASM bundles.
  - *Win:* Micro-profile ships a single `3.5 KiB` MSDF/bezier glyph atlas or vector-stroke font renderer for crisp UI at any DPI.
- **`#203` — Dead Asset & Unused Node-Type Tree-Shaker at Export** (`foreplay-export` · `GPL-3.0-only`)
  - *Gap:* Export bundles often include full catalogs and unreferenced scene resources.
  - *Win:* Reachability trace from entry `.fscn` strips every unused `ClassDB` class, shader variant, mesh, audio clip, and script before packing `.fpck`.
- **`#204` — Live Browser HTTP `206` Range-Streaming & OPFS LRU Cache Runtime** (`foreplay-player`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Gap:* `range_streamer.rs` generates TypeScript manifests/configs, while native/WASM `foreplay-player` doesn't yet stream live `206` chunks via JS/OPFS.
  - *Win:* Boot AAA WebGPU games in `< 128 KiB` `BootCritical` payload and stream multi-GB world chunks silently on demand into OPFS!
- **`#205` — Progressive `.fntc` MLP Layer & Weight Streaming** (`foreplay-render`, `foreplay-player` · `MPL-2.0`)
  - *Gap:* Neural textures load all latent mip planes upfront.
  - *Win:* Stream low-res mip latents (`12 KB`) first so materials look plausible instantly while full 4K latent grids stream in asynchronously.
- **`#206` — Meshlet Delta-Zstd / LZ4 GPU-Friendly Page Compression** (`foreplay-export`, `foreplay-render` · `GPL-3.0-only` / `MPL-2.0`)
  - *Gap:* Raw meshlet geometry pages take significant disk/network bandwidth.
  - *Win:* Encode quantized vertex deltas + stripified meshlet triangles with fast LZ4/Zstd block decoding directly into staging buffers.
- **`#207` — Predictive Camera-Velocity Prefetcher for Range & Virtual Texture Pages** (`foreplay-core`, `foreplay-player` · `MPL-2.0`)
  - *Gap:* Reactive page faults cause single-frame blur or LOD pop during fast driving/flying.
  - *Win:* Extrapolate camera trajectory 1.5 seconds ahead along `ZoneGraph`/`slowroads`/velocity vectors to pre-stage `.fpck` & `.fntc` pages before arrival.
- **`#208` — Micro-Build Hardware Feature Degradation Ladder (`Tier 0..3` Auto-Scaler)** (`foreplay-render`, `foreplay-player` · `MPL-2.0`)
  - *Gap:* Games authored on desktop GPUs either crash WebGL/low-end adapters or require manual per-device tweaks.
  - *Win:* Single-scene automatic fallback ladder: `VisBuffer+LumenZero -> Forward+ -> AnalyticMath+VRS -> 64KB Retro-Clean` adapting seamlessly to adapter limits.

### C.4 `200 GB+` AAA Streaming, Cooker, Editor Telemetry & Remaining 24-Crate V2 Deepening (`#209–#240`)

- **`#209` — Out-of-Core `ClusterPageTable` VRAM Residency Eviction & Streaming Governor** (`foreplay-render` · `MPL-2.0`)
  - *Gap:* `ClusterPageTable` tracks cluster indices without real GPU VRAM residency limits/LRU eviction for `200 GB` worlds.
  - *Win:* Enforce strict configurable VRAM pool caps (e.g., 2 GB on handheld, 6 GB on laptop, 16 GB on desktop), transparently paging meshlet/FNTC/VT blocks from NVMe without stalls.
- **`#210` — `WorldPartition`-Grade Spatial Cell Streaming & HLOD Proxy Swapping** (`foreplay-core`, `foreplay-porthost` · `MPL-2.0` / `GPL-3.0-only`)
  - *Gap:* `sector_loader.rs` streams simple spirals without baked multi-tier Hierarchical LOD (`HLOD`) city/forest proxies.
  - *Win:* Merge far grid cells into baked instanced/impostor HLOD blocks so 100 km² horizons render cleanly at negligible entity/draw cost.
- **`#211` — Content-Addressed Parallel Asset Cooker (`foreplay-cook`)** (`foreplay-export`, `foreplay-assets` · `GPL-3.0-only` / `MPL-2.0`)
  - *Gap:* Exporting large projects re-processes unchanged meshes/textures linearly.
  - *Win:* Parallel Rayon/fiber asset cooker hashing `(source_bytes, import_settings, cooker_version)` into a local/shared DDC cache, cutting rebuilds 10–50×.
- **`#212` — GPU-Accelerated `.fntc` Encoder (`wgpu` Compute MLP Trainer)** (`foreplay-export`, `foreplay-render` · `GPL-3.0-only` / `MPL-2.0`)
  - *Gap:* Training `.fntc` neural material MLPs on CPU is slow for hundreds of 4K PBR texture sets.
  - *Win:* Train `.fntc` 12.28 KiB MLPs directly on GPU via WGSL compute AdamW + backward pass at 50–100× CPU speed!
- **`#213` — Automated Multi-Platform Cross-Compiler & Self-Contained Packaging (`macOS/Win/Linux/Web/SexOS`)** (`foreplay-export` · `GPL-3.0-only`)
  - *Gap:* `ProjectExporter` needs end-to-end signed `.app` notarization hooks, Steam Deck Flatpak/AppImage bundles, and one-click `.sexpkg-zero` image checks.
  - *Win:* Single CLI/Studio click outputs verified, checksummed distributable artifacts for all 6 target OSes simultaneously.
- **`#214` — `foreplay-editor` Live GPU Timestamp Flamegraph & Pass Inspector Dock** (`foreplay-editor`, `foreplay-render` · `GPL-3.0-only` / `MPL-2.0`)
  - *Gap:* Editor HUD shows coarse FPS rather than per-pass WGSL compute/raster timings and pipeline stalls.
  - *Win:* Issue `wgpu::Features::TIMESTAMP_QUERY` markers around every RenderGraph pass and render a Logic-Pro-crisp microsecond flamegraph + VRAM heap visualizer.
- **`#215` — `foreplay-editor` Overdraw, Quad-Waste, Meshlet-Cluster & VisBuffer Debug Modes** (`foreplay-editor`, `foreplay-render` · `GPL-3.0-only` / `MPL-2.0`)
  - *Gap:* Viewport debug views lack triangle-size, meshlet-ID, LOD-level, and shader-cost false-color modes.
  - *Win:* Toggleable viewport debug overlays (`MeshletIds`, `OverdrawHeat`, `HiZCulled`, `VramPageFaults`, `MotionVectors`, `GiIrradiance`) in Studio 3D tab.
- **`#216` — `foreplay-editor` Visual Node-Graph Editors (`Shader`, `Metasound`, `StateTree`, `PCG`, `ControlRig`)** (`foreplay-editor`, `foreplay-atlas` · `GPL-3.0-only`)
  - *Gap:* Bottom `Shader Editor` and `Atlas` tabs lack unified interactive bezier node-graph editing wired to live WGSL/DSP/AI compilers.
  - *Win:* One shared GPU-smooth `egui` node-graph canvas powering visual shaders, `Metasound` DSP, `StateTree`, `PCG`, and `ControlRig`—all emitting human-readable `.fscn` IR!
- **`#217` — `foreplay-editor` Live In-Viewport Vertex/Surface Snapping, Prefab Overrides & Spline Handles** (`foreplay-editor` · `GPL-3.0-only`)
  - *Gap:* Current W/E/R gizmos lack vertex-to-vertex snapping, terrain placement align-to-normal, and live Bezier road/river spline tangents.
  - *Win:* Pro-grade Maya/UE viewport ergonomics (`V` vertex snap, surface normal align, live `Curve3D`/river/rail spline handles, prefab property override diff indicators).
- **`#218` — Multi-User Real-Time Collaborative Editing via Scene CRDTs (`foreplay-editor`, `foreplay-net`)** (`foreplay-editor`, `foreplay-net` · `GPL-3.0-only` / `MPL-2.0`)
  - *Gap:* Only single-user local editing is supported today.
  - *Win:* Conflict-free replicated `EditorCommand` log + per-user Subtree Leases (`SubtreeLeaseManager`) allowing designers, modelers (`Polyamour`), and AI agents to co-edit one live world over LAN/WAN!
- **`#219` — Scaling `SceneCow` & Undo/Redo to `100,000+` Entity Open Worlds (`< 0.2 ms`)** (`foreplay-ir`, `foreplay-core` · `MPL-2.0`)
  - *Gap:* Deep tree clones in `UndoRedo` slow down once scenes cross tens of thousands of nodes.
  - *Win:* Persistent HAMT / radix-tree `IrScene` node map so Undo/Redo snapshots touch only O(log N) modified tree paths (`< 0.2 ms` even at 250k entities).
- **`#220` — `foreplay-editor` Live `ChaosVD` & Network Packet/Rollback Timeline Scrubber** (`foreplay-editor`, `foreplay-physics`, `foreplay-net` · `GPL-3.0-only` / `MPL-2.0`)
  - *Gap:* Debugging physics desyncs or rollback spikes requires reading log files.
  - *Win:* Scrub FCP Magnetic Timeline backwards to inspect exact Rapier contact normals, GAS tag states, and network rollback corrections overlaid directly in the 3D viewport.
- **`#221` — `foreplay-verifier` Real Headless GPU Pixel SSIM / FLIP Visual Regression Gate** (`foreplay-verifier`, `foreplay-render` · `GPL-3.0-only` / `MPL-2.0`)
  - *Gap:* Current `perceptual.rs` tests run mostly on CPU software rasterized buffers; hardware WGSL shader regressions could slip past.
  - *Win:* Render canonical `.fscn` test cameras on real headless `wgpu` Metal/Vulkan/Lavapipe adapters and assert `FLIP <= 0.04` / `SSIM >= 0.985` in CI.
- **`#222` — `foreplay-verifier` Cross-Backend Shader & Math Fuzzing (Metal vs Vulkan vs WebGPU)** (`foreplay-verifier` · `GPL-3.0-only`)
  - *Gap:* Subtle WGSL UB (`u32` overflow, workgroup barrier divergence, NaN propagation) breaks WebGPU even when Metal passes.
  - *Win:* Run `naga` strict validation + WGSL sanitizer checks + cross-backend golden image comparisons across all shaders.
- **`#223` — `foreplay-net` Production QUIC / WebTransport Unreliable Datagram Multiplexer** (`foreplay-net`, `foreplay-platform` · `MPL-2.0`)
  - *Gap:* `relay.rs` and `survival_server.rs` model logic cleanly over packet buffers without a real encrypted QUIC/WebTransport unreliable-datagram socket loop.
  - *Win:* Native + browser WebTransport multiplexed streams (reliable ordered RPC + unreliable unordered 60–1000 Hz state datagrams) with DTLS/TLS 1.3 encryption.
- **`#224` — `foreplay-net` Server-Authoritative Anti-Cheat & Lag-Compensated Hitbox Validation** (`foreplay-net`, `foreplay-fps` · `MPL-2.0`)
  - *Gap:* Client-reported hits/abilities need tight server sanity caps and bandwidth-bounded `HitboxHistoryRing` checks.
  - *Win:* Validate projectile travel cones, cooldowns, movement speed envelopes, and max rewind caps (`<= 250 ms`) strictly on authoritative server ticks.
- **`#225` — `foreplay-net` Seamless Server-Mesh Handover for Massive Open Worlds** (`foreplay-net`, `foreplay-core` · `MPL-2.0`)
  - *Gap:* Single-process servers cap out around a few hundred concurrent players in one region.
  - *Win:* Border-zone spatial ghosting handing `SpatialBubble` authority smoothly between adjacent server shards with zero player rubber-banding.
- **`#226` — `foreplay-gdscript` Cranelift / WASM AOT JIT for Hot Loop Speedups** (`foreplay-gdscript`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Gap:* `GdVm` tree/bytecode interpretation is ~20–50× slower than native Rust/C++ on tight procedural loops.
  - *Win:* Compile hot typed GDScript 2.0 functions (`@export` math/AI/procgen) via `aot_gdscript.rs` / Cranelift into native machine or WASM code automatically.
- **`#227` — `foreplay-gdscript` Full Debug Adapter Protocol (`DAP`) Breakpoints & Watch Eval** (`foreplay-gdscript`, `foreplay-editor` · `MPL-2.0` / `GPL-3.0-only`)
  - *Gap:* Breakpoint UI exists visually without live `GdVm` stack inspection, step-over/into, and live watch-expression evaluation.
  - *Win:* Full VSCode/Studio live debugging across GDScript coroutines, `await` frames, and QuickJS scripts.
- **`#228` — `foreplay-gdext` Live `dlopen` Real C++ Godot 4.4 Binary Plugin Interop (`Jolt`, `Steam`)** (`foreplay-gdext` · `MPL-2.0`)
  - *Gap:* `foreplay-gdext` provides ABI tables and manifest parsing; needs exhaustive ABI stress testing against real compiled Godot 4.4 C++ `.dylib`/`.so`/`.dll` addons.
  - *Win:* Load unmodified third-party Godot `GDExtension` plugins natively (wrapped optionally inside PKU/sandbox limits).
- **`#229` — `foreplay-script` Pre-Compiled QuickJS Bytecode Snapshots & Zero-Pause GC Pacing** (`foreplay-script` · `MPL-2.0`)
  - *Gap:* Parsing TypeScript/JS source at runtime adds startup lag and GC pauses mid-frame.
  - *Win:* Transpile TS -> QuickJS bytecode in `.fpck` at export time and bound GC incremental sweeps to idle end-of-frame slack microseconds.
- **`#230` — `foreplay-threejs` Live `three/webgpu` `TSL` Parity for `VeloCluster` & `.fntc` Shaders** (`foreplay-threejs` · `GPL-3.0-only`)
  - *Gap:* Three.js export currently emits standard PBR/TSL materials rather than Foreplay's `.fntc` inline neural material decoder & `klank` WebAudio worklets.
  - *Win:* Exported `three/webgpu` projects auto-emit TSL `Fn(...)` `.fntc` neural material nodes + procedural `Klank` AudioWorklets so web builds match native look/sound!
- **`#231` — `foreplay-threejs` Bidirectional Live HMR Sync (`Foreplay Studio <-> Vite Browser`)** (`foreplay-threejs`, `foreplay-editor` · `GPL-3.0-only`)
  - *Gap:* Round-trip relies on JSON export/import steps rather than live WebSocket HMR delta updates.
  - *Win:* Edit a `FeelSpec` knob or Polyamour mesh in Foreplay Studio and watch a connected Three.js browser viewport update instantaneously!
- **`#232` — `foreplay-porthost` Automated UE MaterialGraph / HLSL & Unity ShaderLab -> WGSL Transpiler** (`foreplay-porthost`, `foreplay-render` · `GPL-3.0-only` / `MPL-2.0`)
  - *Gap:* Porting UE/Unity worlds still requires manually rewriting complex custom material graphs into WGSL.
  - *Win:* Translate Unity HLSL/ShaderLab and UE `MaterialExpression` graphs into clean WGSL / `Substrate` IR nodes automatically during port scraping.
- **`#233` — `foreplay-porthost` Full `OpenMW` `.esm`/`.bsa` & `idTech` `.bsp`/`.map` Importers** (`foreplay-porthost` · `GPL-3.0-only`)
  - *Gap:* Legacy RPG/FPS BYO-ROM porting lacks native Bethesda `.esm` world-cell/dialogue/quest record & Quake/Source `.bsp` PVS importers.
  - *Win:* Direct clean-room legal-BYO-data import of classic `.bsp` PVS lighting/brushes and `.esm` RPG tables into `.fscn`.
- **`#234` — `foreplay-rpg` Deterministic Save-Game Schema Migration & Backward-Compatible Versioning** (`foreplay-rpg`, `foreplay-ir` · `MPL-2.0`)
  - *Gap:* Live-service/episodic updates can break player saves when `Inventory`/`QuestLog` fields evolve.
  - *Win:* Declarative schema version tags + automatic pure migration chain verified by `proptest` fuzzers against legacy save blobs.
- **`#235` — `foreplay-abilities` Visual Combo Timeline & Frame-Data Hitbox Editor Sync** (`foreplay-abilities`, `foreplay-editor` · `MPL-2.0` / `GPL-3.0-only`)
  - *Gap:* Startup/active/recovery frames, hyperarmor windows, and cancel triggers live in Rust structs rather than interactive timeline tracks.
  - *Win:* Author fighting/action frame-data (`openkumite`, `duel`) straight on Foreplay's FCP Magnetic Timeline with instant wireframe capsule preview.
- **`#236` — `foreplay-fps` Subsonic/Supersonic Bullet Crack, Suppression Vignette & Dual-Render Optics** (`foreplay-fps`, `foreplay-render` · `MPL-2.0`)
  - *Gap:* Ballistics computes penetration/ricochet cleanly, but lacks Picture-in-Picture / dual-FOV magnified scope rendering & acoustic crack delay.
  - *Win:* Render true PiP sniper scopes (via low-cost VRS/VisBuffer sub-view) + speed-of-sound crack/thump separation + suppression tunnel feedback.
- **`#237` — `foreplay-assets` Automated LOD, Impostor, Collision Convex & Physics Ragdoll Pre-Fitter** (`foreplay-assets`, `foreplay-polyamour` · `MPL-2.0`)
  - *Gap:* Newly imported `.glb`/`.fbx` props require manual collider and capsule tuning.
  - *Win:* Auto-run V-HACD convex decomposition + QEM LOD chain + bone-capsule ragdoll auto-fit on import in one background task.
- **`#238` — `foreplay-atlas` Causal Cross-Layer Dependency Tracer (`IR -> ECS -> WGSL -> GPU Cost`)** (`foreplay-atlas` · `GPL-3.0-only`)
  - *Gap:* `Atlas` tracks semantic links between nodes/scripts without attributing GPU/CPU frame budget cost back to source nodes.
  - *Win:* Answer "why did frame time spike at frame 412?" by highlighting exact entity/ability/shader nodes in the meaning graph.
- **`#239` — `foreplay-harness` Live Visual Feedback Loop (Screenshot + VisBuffer Pick + Error Heatmap to MCP)** (`foreplay-harness` · `GPL-3.0-only`)
  - *Gap:* MCP agents manipulate scenes blindly via JSON without inspecting rendered depth/normal/VisBuffer segmentation masks.
  - *Win:* Expose lightweight `foreplay/inspect_view` returning compact object-ID masks, bounding boxes, and lighting diagnostics to AI coding agents.
- **`#240` — Unified `foreplay-cli` Project Doctor, Migration Assistant & Benchmark Matrix** (`foreplay-harness`, `foreplay-verifier` · `GPL-3.0-only`)
  - *Gap:* Checks span multiple binaries (`verify-all-gates`, `foreplay-player`, `cargo test`) with no single UX summary for game teams.
  - *Win:* One `foreplay doctor` command auditing license purity, zero-alloc gates, VRAM budgets, broken `.fscn` refs, and target export readiness in seconds.

---

## 6. Section D (`#241–#320`): Wild Bets & Foreplay-Exclusive Moonshots

> **Thesis:** Unreal Engine 5, Unity, and Godot are shackled by legacy single-machine mutable OOP scene trees, multi-gigabyte uncompressed asset blobs, non-deterministic gameplay loops, and POSIX/driver bottlenecks. Foreplay's clean-room **IR-first + `Bevy 0.20` ECS + `Polyamour` + `wgpu` + `SexOS` + `Soma` + `Klank/PMS`** stack unlocks capabilities those engines **structurally cannot build**.

### D.1 Extreme-to-Consumer Hardware Transcoder ("Impossible Ports Engine") (`#241–#252`)

> *Goal:* Automatically transcode **`200 GB` / RTX 5090 24 GB** AAA projects down to **`2 GB` (or `< 128 MB` web stream)** running at **60–120 FPS** on a **Steam Deck, MacBook Air, WebGPU browser tab, or SexOS handheld**!

- **`#241` — End-to-End "Impossible Ports" Automated Hardware Budget Transcoder CLI** (`foreplay-export` · `GPL-3.0-only`)
  - *Inspiration:* Foreplay `.fntc` + `VeloCluster` + `Klank` + `neural_microframe` unified cooker.
  - *Win:* Input any massive scene + hardware target profile (`SteamDeck_15W`, `MacBookAir_8GB`, `WebGPU_Browser`, `SexOS_Handheld`) and automatically transcode textures, meshes, materials, lighting, and audio to hit strict RAM/VRAM/disk/frame-ms targets.
- **`#242` — Neural Material Synthesis Compression (`4K PBR Textures -> 12.28 KiB .fntc + Analytic Seed`)** (`foreplay-export`, `foreplay-render` · `GPL-3.0-only` / `MPL-2.0`)
  - *Inspiration:* Intel NTC (GDC 2025) + procedural material inversion.
  - *Win:* Collapse 40–100 GB of BC7 albedo/normal/roughness/AO/height texture packs by 10–30× into shared cross-material `.fntc` neural latents decoded directly inside `var<workgroup>`.
- **`#243` — Procedural Material Distillation (Replace Repeating PBR Tiles with Pure WGSL Math)** (`foreplay-export`, `foreplay-render` · `GPL-3.0-only` / `MPL-2.0`)
  - *Inspiration:* Substance graph fitting + `console_magic.rs`.
  - *Win:* Detect stone, brick, sand, wood, asphalt, and metal PBR sets at cook time and fit compact `< 1 KB` analytical WGSL noise/Voronoi generators matching SSIM > 0.96 with **0 VRAM texture bytes**!
- **`#244` — `VeloCluster` Extreme QEM DAG + Automated Octahedral Impostor Crowd/Foliage Collapse** (`foreplay-polyamour`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Inspiration:* Nanite DAG + `console_magic.rs` impostors.
  - *Win:* Automatically convert 50M-poly foliage, rocks, and background skyscrapers into `12 B/vert` near meshlets + 2-triangle normal-mapped octahedral impostors, cutting vertex VRAM by 8–15×.
- **`#245` — Audio-Bank Replacement Transcoder (`20 GB .wav Banks -> < 2 MB Klank/PMS/Moan Recipes`)** (`foreplay-export`, `foreplay-audio` · `GPL-3.0-only` / `MPL-2.0`)
  - *Inspiration:* `Klank` + `pms-physicalmodelingsynthesis` + `moan-core` analysis-by-synthesis.
  - *Win:* Analyze footsteps, impacts, gunshots, ambient loops, and crowd barks during transcoding; replace huge `.wav` banks with parameterized modal/waveguide synth presets + tiny exciter transients!
- **`#246` — Skeletal & Crowd Animation Distillation (`Multi-GB Clips -> VAT + ACL + Procedural Gait`)** (`foreplay-export`, `foreplay-assets` · `GPL-3.0-only` / `MPL-2.0`)
  - *Inspiration:* `ACLPlugin` + `VatCrowdBatcher` + `LocomotionClipCrafter`.
  - *Win:* Compress hero clips 12× via `ACL`, collapse distant NPC animations into 16-bit Vertex Animation Textures (`VAT`), and replace redundant walk/jog variants with `LocomotionClipCrafter` runtime style knobs.
- **`#247` — Lightmap & GI Baking Fallback for Zero-RT GPUs (`LumenZero -> Radiance Probes + SH`)** (`foreplay-export`, `foreplay-render` · `GPL-3.0-only` / `MPL-2.0`)
  - *Inspiration:* `LumenPT` offline bake -> `RadianceCache` L1/L2 spherical harmonics.
  - *Win:* Pre-bake multi-bounce RTGI from high-end cooker GPUs into tiny `< 15 MB` quantized SH light-probe volumes so weak integrated GPUs display near-identical lighting with zero ray tracing!
- **`#248` — Real-Time WGSL `30 -> 120 FPS` Motion-Vector Micro-Frame Extrapolation (`neural_microframe.rs` Live)** (`foreplay-render` · `MPL-2.0`)
  - *Inspiration:* Hardware optical flow / `TensorMicroFrameExtrapolator` + Late-Latch camera.
  - *Win:* Render heavy physics/GI frames natively at 30–60 FPS on Steam Deck/WebGPU while WGSL depth-aware motion-warp + late-latched camera/HUD crispness delivers silky 120–240 FPS visual cadence.
- **`#249` — Shader Complexity Distiller (`Substrate` 8-Slab Tree -> 1-Pass Mobile PBR)** (`foreplay-render`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Inspiration:* Automatic BSDF lobe folding & ALU energy-conserving approximation.
  - *Win:* Automatically collapse multi-layer coat/fuzz/anisotropy graphs into single simplified specular/diffuse approximations on TDP-constrained targets without broken visuals.
- **`#250` — Perceptual Importance Saliency Downscaler (`1080p VisBuffer` <-> `540p` Dynamic VRS + CAS/TAAU)** (`foreplay-render` · `MPL-2.0`)
  - *Inspiration:* Spatial-temporal super-resolution + contrast-adaptive VRS.
  - *Win:* Maintain razor-sharp HUD, UI, and focal-center edges at native resolution while dynamically scaling off-focus/high-motion zones under thermal throttling.
- **`#251` — Steam Deck / Laptop Battery & Thermal Governor (`TDP-Locked Frame Pacer`)** (`foreplay-platform`, `foreplay-core` · `MPL-2.0`)
  - *Inspiration:* Closed-loop PID frame-time & power telemetry governor.
  - *Win:* Smoothly trade VRS rate, GI probe bounce frequency, `SignificanceManager` LODs, and micro-frame extrapolation ratio *before* frame drops or fan spin-up occur!
- **`#252` — Streaming "Thin Client + Local Edge" Split-Game Mode (WebGPU 128 KiB Boot -> 200 GB World)** (`foreplay-export`, `foreplay-player` · `GPL-3.0-only` / `MPL-2.0`)
  - *Inspiration:* `Grand-V` HTTP `206` range streaming + transcoded `.fntc`/meshlet pages.
  - *Win:* Play an entire massive open world inside a browser link instantaneously (`< 128 KiB` first paint) with zero cloud pixel-streaming video compression artifacts!

### D.2 Hybrid 3D Gaussian Splatting (3DGS) + `VeloCluster` Meshlet + SDF Unified Renderer (`#253–#262`)

- **`#253` — WGSL GPU Radix-Sort 3D Gaussian Splat Rasterizer Integrated into `RenderGraph`** (`foreplay-render` · `MPL-2.0`)
  - *Inspiration:* Kerbl et al. 3DGS + WGSL subgroup radix sort + `UE_5.9/Plugins/GaussianSplat`.
  - *Win:* Sort and render 2–5 million 3D Gaussian splats in < 2 ms natively inside WebGPU/Metal/Vulkan alongside standard PBR meshes.
- **`#254` — Depth-Accurate Composite: 3DGS + 64-Bit `VisBuffer` Meshlets + Analytical SDFs** (`foreplay-render` · `MPL-2.0`)
  - *Inspiration:* Hybrid raster-splat-raymarch depth termination.
  - *Win:* Characters, vehicles, and crisp hard-surface props walk *behind and through* photoreal scanned 3DGS foliage/ruins with exact per-pixel depth occlusion and zero floating billboards!
- **`#255` — Relightable 3DGS (`SH + Diffuse Albedo + Normal + Roughness` G-Buffer Splats)** (`foreplay-render` · `MPL-2.0`)
  - *Inspiration:* Relightable 3D Gaussian Splatting (R3DG / GS-IR).
  - *Win:* Re-light photogrammetry 3DGS captures dynamically with Foreplay's sun, flashlights, muzzle flashes, `MegaLights`, and `LumenZero` indirect shadows!
- **`#256` — Hybrid 3DGS -> Collision Proxy + Acoustic Material Auto-Tagger** (`foreplay-polyamour`, `foreplay-physics`, `foreplay-audio` · `MPL-2.0`)
  - *Inspiration:* Alpha-density marching cubes -> V-HACD + material semantic classifier.
  - *Win:* Automatically extract walkable Rapier colliders, navmeshes, and acoustic absorption surfaces (`concrete`, `foliage`, `water`) straight from raw `.ply`/`.splat` scans.
- **`#257` — Rigged & Skinned 3DGS Avatars (`OwnSkinRetargeter` Binding Splats to Skeletons)** (`foreplay-assets`, `foreplay-render` · `MPL-2.0`)
  - *Inspiration:* GauHuman / 3DGS-Avatar LBS+residual deformation in WGSL compute.
  - *Win:* Animate real-person smartphone 3DGS captures on Foreplay's 54-joint humanoid skeleton with live garments and `locomotion_crafter` blending!
- **`#258` — 4D Temporal Gaussian Splats for Photoreal Smoke, Fire, Splash & Cloth** (`foreplay-render` · `MPL-2.0`)
  - *Inspiration:* 4D-GS spacetime covariance slicing in WGSL.
  - *Win:* Play back hyper-realistic volumetric splashes, pyrotechnics, and fluttering banners via compact 4D splat chunks at fixed GPU cost.
- **`#259` — Hierarchical LoD Octree 3DGS Streaming (`200 GB` City-Scale Scans)** (`foreplay-render`, `foreplay-player` · `MPL-2.0`)
  - *Inspiration:* Hierarchical 3DGS (Kerbl et al. 2024).
  - *Win:* Stream city-wide drone/phone Gaussian splat scans with seamless parent-splat merging so millions of distant splats collapse into crisp horizon blobs.
- **`#260` — Live Polyamour Splat-Sculpt & Eraser/Inpaint Brush (`foreplay-polyamour` + `foreplay-editor`)** (`foreplay-polyamour`, `foreplay-editor` · `MPL-2.0` / `GPL-3.0-only`)
  - *Inspiration:* Interactive splat pruning, clone-stamp, and SDF-cut booleans.
  - *Win:* Cut doorways, erase photogrammetry floaters, and blend clean procedural `PolyMesh` props right inside 3DGS levels in Studio.
- **`#261` — SDF + 3DGS Ray-March Hybrid Reflections & Shadow Casting** (`foreplay-render` · `MPL-2.0`)
  - *Inspiration:* 3DGS ray-tracing (3DGRT) over `Cwbvh8` bounding ellipsoids.
  - *Win:* Trace secondary mirror/water reflections and soft shadows through Gaussian splat primitives inside `LumenZero` / `gpu_pathtracer`.
- **`#262` — Smartphone Video -> Playable `.fscn` + 3DGS + NavMesh + Lights 5-Minute Pipeline** (`foreplay-porthost`, `foreplay-harness` · `GPL-3.0-only`)
  - *Inspiration:* End-to-end automated ingest wizard.
  - *Win:* Drop a `.ply` / video scan into Studio and automatically get a lit, walkable, colliding, acoustically-active `.fscn` level ready for gameplay!

### D.3 Speculative Multiverse & Counterfactual World Forking (`CoW` ECS Worlds) (`#263–#272`)

> *Why UE/Unity/Godot cannot do this:* Their `UObject`/`GameObject`/`Node` heaps are spaghetti-mutated in place with hidden C++ pointers and non-deterministic timers. Foreplay's pure Bevy `0.20` ECS + `SceneCow` + deterministic `Rapier` + `Philox` PRNG can **clone entire timelines in `O(1)` memory**!

- **`#263` — Sub-Millisecond `CoW` Multiverse World Forker (`16–64` Parallel Futures in `< 0.5 ms`)** (`foreplay-core`, `foreplay-physics` · `MPL-2.0`)
  - *Inspiration:* Copy-on-Write chunked ECS archetype pages + `SpatialBubble` isolation.
  - *Win:* Fork 16–64 independent future world snapshots sharing 99% unchanged read-only pages, stepping them concurrently across background worker threads!
- **`#264` — Playable Precognition, Time-Echo & Ghost-Timeline Combat Mechanics** (`foreplay-abilities`, `foreplay-render` · `MPL-2.0`)
  - *Inspiration:* Real physics/AI forward simulation rendered as translucent holographic previews.
  - *Win:* Players see *actual deterministic ghost outcomes* of throwing a grenade, leaping a chasm, or choosing a parry timing before committing, or fight across 2 live parallel timelines simultaneously!
- **`#265` — MCTS Counterfactual Boss & Squad AI ("Simulates Your Real Dodge Before Swinging")** (`foreplay-ai`, `foreplay-core` · `MPL-2.0`)
  - *Inspiration:* Monte Carlo Tree Search executing inside forked `CoW` physics/hitbox worlds.
  - *Win:* Instead of dumb scripted behavior trees, bosses/tactical squads fork 16 micro-futures in 0.4 ms testing feints, flank routes, and projectile leads against the player's actual `mover2` velocity and stamina!
- **`#266` — Instant Zero-Load "What-If" Branching Inside `foreplay-editor` & `foreplay-atlas`** (`foreplay-editor`, `foreplay-atlas` · `GPL-3.0-only`)
  - *Inspiration:* Git-like live simulation branches (`TimeTravelAtlasRecorder` v2).
  - *Win:* Keep 4 playable timeline branches live side-by-side in Studio (e.g., wet vs dry weather, different `FeelSpec` gravity, bridge intact vs collapsed) and scrub/diff them instantaneously!
- **`#267` — Zero-Stall Predictive Rollback Speculation for High-Latency Multiplayer (`400 ms`+) ** (`foreplay-net`, `foreplay-core` · `MPL-2.0`)
  - *Inspiration:* Multi-hypothesis rollback buffers (`left-dodge`, `neutral`, `right-dodge` forks).
  - *Win:* Pre-simulate the top 2–3 likely remote player inputs on background cores so when late packets arrive, swapping to the right timeline incurs **0 ms** resimulation hitch!
- **`#268` — Counterfactual Puzzle & Narrative Butterfly-Effect Causal Debugger** (`foreplay-rpg`, `foreplay-atlas` · `MPL-2.0` / `GPL-3.0-only`)
  - *Inspiration:* Deterministic branching quest/simulation DAG explorer.
  - *Win:* Designers test 100 narrative/dialogue permutations automatically in parallel headless worlds and verify no quest locks or dead-end NPC states exist.
- **`#269` — Speculative Fracture & Demolition Preview Before Triggering** (`foreplay-physics`, `foreplay-core` · `MPL-2.0`)
  - *Inspiration:* Off-thread `CoW` pre-fracture bake 10 frames ahead of imminent impact.
  - *Win:* When a fast missile approaches a bridge, a background fork pre-solves the initial impact shards so the collision frame itself has **zero frame spike**!
- **`#270` — Dual-Timeline Split-Screen & Portal-Through-Time Rendering** (`foreplay-render`, `foreplay-core` · `MPL-2.0`)
  - *Inspiration:* Two live ECS world pointers rendered into stencil-masked portals (`Titanfall 2` "Effect and Cause" on steroids!).
  - *Win:* Peer through a handheld time-lens directly into a simulated past/future world where objects and NPCs react independently in real time.
- **`#271` — Automated Desync Bisection Engine (`Binary-Search Frame Diverger`)** (`foreplay-verifier`, `foreplay-net` · `GPL-3.0-only`)
  - *Inspiration:* `git bisect` over forked `CoW` tick snapshots.
  - *Win:* Whenever two clients or native vs WASM runs diverge at tick `N`, automatically binary-search and diff the exact single entity/component/PRNG call causing desync.
- **`#272` — "Quantum Superposition" Stealth & AI Investigation Mechanics** (`foreplay-ai`, `foreplay-core` · `MPL-2.0`)
  - *Inspiration:* Forked belief-state worlds per NPC squad.
  - *Win:* Each NPC maintains an actual lightweight forked belief world of where the player *might* be based on observed footprints/sounds, splitting patrols intelligently to collapse uncertainty!

### D.4 On-Device `Soma` Episodic Memory & CoT-Distilled Micro-Brains (`#273–#282`)

- **`#273` — `< 2 MB` INT4 / Ternary (`1.58-Bit`) WGSL Compute Micro-Transformer Runtime** (`foreplay-ai`, `foreplay-render` · `MPL-2.0`)
  - *Inspiration:* BitNet b1.58 + WGSL subgroup matrix-vector multiply + `NNE`.
  - *Win:* Execute specialized `< 2 MB` ternary/INT4 policy & dialogue models in < 0.3 ms directly on the player's GPU (`0` cloud latency, `$0` API cost, offline forever).
- **`#274` — `Soma` Episodic Memory Ring + Semantic Retrieval Index Inside `foreplay-ai`** (`foreplay-ai`, `foreplay-rpg` · `MPL-2.0`)
  - *Inspiration:* `soma` architecture (`episodes.jsonl` + vector/tag recall).
  - *Win:* Every NPC remembers *who* stole from them, *how* you fought last Tuesday, and *which* promises you broke—retrieving top-K memories in < 50 µs!
- **`#275` — `Soma-Sleep` Idle/Campfire Weight-Delta Consolidation (`soma.craft/0.1`)** (`foreplay-ai` · `MPL-2.0`)
  - *Inspiration:* `/Users/xmacbookm5/Projects/soma/soma-sleep/` LoRA epoch consolidation.
  - *Win:* During in-game sleep/save/loading screens, compress raw session interaction traces into tiny `< 100 KB` LoRA/craft behavior adapters so companions genuinely evolve playstyle across a 40-hour campaign!
- **`#276` — Deterministic Seeded Micro-Brain Inference Compatible with Rollback** (`foreplay-ai`, `foreplay-core` · `MPL-2.0`)
  - *Inspiration:* Fixed-order quantized GEMV + deterministic `Philox` temperature sampling.
  - *Win:* Unlike flaky cloud LLMs, on-device `Soma` NPC decisions stay 100% deterministic under `SpatialBubbleRollback` and 1,000-frame replay checks!
- **`#277` — CoT-Proxy Distilled Tactical & Squad Reasoning Policies (`arXiv:2611.33148`)** (`foreplay-ai`, `foreplay-harness` · `MPL-2.0` / `GPL-3.0-only`)
  - *Inspiration:* `Soma` CoT-Proxy distillation from frontier engineering/gameplay trajectories.
  - *Win:* Tiny student micro-brains make multi-step tactical decisions (suppress -> flank -> smoke -> breach) trained offline from frontier reasoning traces without running expensive CoT tokens at runtime.
- **`#278` — Emergent Multi-Session Faction Gossip & Rumor Propagation Graph** (`foreplay-ai`, `foreplay-rpg` · `MPL-2.0`)
  - *Inspiration:* Compressed episodic packets passed between `WorldDirector` Lod0–Lod2 NPCs.
  - *Win:* Witnesses tell tavern patrons who tell guards—propagating distorted/partial reputation rumors realistically across districts without scripting every quest flag.
- **`#279` — Real-Time Intent & Natural-Language Squad Command Parser (Zero Cloud)** (`foreplay-ai`, `foreplay-core` · `MPL-2.0`)
  - *Inspiration:* Constrained grammar + INT4 encoder mapping player text/voice intents to `SmartObjects` / `GOAP` goals.
  - *Win:* Tell your AI wingman *"cover the stairwell while I flank the sniper"* and watch it ground those exact objects/lanes into executable `ZoneGraph` + `StateTree` actions.
- **`#280` — Dynamic Unscripted Bark & Contextual Dialogue Surface Realizer (`Moan` Lip-Sync Coupled)** (`foreplay-ai`, `foreplay-audio` · `MPL-2.0`)
  - *Inspiration:* Template-constrained micro-brain + `moan-core` phoneme/prosody synthesis.
  - *Win:* Infinite non-repetitive contextual battle callouts, shop banter, and bystander comments reacting to exact weather, injuries, and items carried!
- **`#281` — Per-Player Adaptive Anti-Cheese & Skill-Pacing "AI Director" (`Left 4 Dead` × `Soma`)** (`foreplay-ai` · `MPL-2.0`)
  - *Inspiration:* `foreplay-ai::encounter_director` (`EncounterPacingDirector`) + `Soma` player-habit embedding.
  - *Win:* Upgrade `EncounterPacingDirector` with `Soma` learned player-exploit counters so enemy squads adapt patrol angles, smoke, and feints when players abuse sniping/parry loops!
- **`#282` — Player-Inspectable "Mind Palace" Relationship & Memory Debug Lens** (`foreplay-editor`, `foreplay-ai` · `GPL-3.0-only` / `MPL-2.0`)
  - *Inspiration:* `foreplay-atlas` semantic graph visualization of live `Soma` NPC memory epochs.
  - *Win:* Click any NPC in Studio to read why they fled, attacked, or trusted the player, tracing back to exact episodic weights and sensory events.

### D.5 Differentiable Physics & Auto-Tuning `FeelSpec` Optimizer (`#283–#292`)

> *Upgrading `prover_10kx.rs` and `feel_autotuner.rs` from CPU scaffold stubs into a world-first physics/feel optimizer!*

- **`#283` — GPU/SIMD `10,000×` Speed Parallel Headless Rollout Farm (`prover_10kx.rs` V2)** (`foreplay-harness`, `foreplay-core` · `GPL-3.0-only` / `MPL-2.0`)
  - *Inspiration:* Isaac Gym / Brax vectorized rollouts implemented over `foreplay-physics` + `CoW` worlds.
  - *Win:* Simulate 10,000 full 5-second parkour/combat/vehicle episodes in < 2 seconds across all CPU cores (or WGSL batch physics).
- **`#284` — CMA-ES + Adjoint Gradient `FeelSpec` Auto-Tuner (`feel_autotuner.rs` V2)** (`foreplay-harness`, `foreplay-ir` · `GPL-3.0-only` / `MPL-2.0`)
  - *Inspiration:* Differentiable simulation + covariance matrix adaptation evolution strategy.
  - *Win:* Specify high-level design curves (*"8.5 m chasm clearable 95% of time with late coyote jump; snappy 0.14s rise, crisp 0.22s drop"*) and automatically solve `FeelSpecKnob` physics constants!
- **`#285` — Automated Vehicle Suspension, Tire Grip & Drift Feel Solver** (`foreplay-harness`, `foreplay-physics` · `GPL-3.0-only` / `MPL-2.0`)
  - *Inspiration:* Target cornering G-force, slip angle, and apex recovery time loss functions.
  - *Win:* Input desired lap/drift curve targets (`zendrive`/`CitySample`/`Burnout`) and synthesize spring rates, dampers, anti-roll bars, and downforce automatically.
- **`#286` — Weapon Recoil, Aim-Assist & TTK Fairness Pareto Optimizer** (`foreplay-harness`, `foreplay-fps` · `GPL-3.0-only` / `MPL-2.0`)
  - *Inspiration:* Headless M&K vs Gamepad bot duels across `DualRecoilRig` + `AimAssistEnvelope`.
  - *Win:* Mathematically verify and tune cross-input balance (controller aim assist vs mouse precision) before shipping competitive FPS patches!
- **`#287` — Boss Frame-Data & Melee Hitbox Balance Solver (`openkumite` / `duel`)** (`foreplay-harness`, `foreplay-abilities` · `GPL-3.0-only` / `MPL-2.0`)
  - *Inspiration:* Exhaustive state-space frame-trap & punish-window prover.
  - *Win:* Detect zero-counter infinite loops, unfair 2-frame unblockables, and dead-zone whiff bugs across every fighter matchup automatically.
- **`#288` — Automated Accessibility & Difficulty Auto-Calibrator** (`foreplay-harness`, `foreplay-core` · `GPL-3.0-only` / `MPL-2.0`)
  - *Inspiration:* Synthetic player reaction-time models (`180 ms` pro -> `450 ms` casual -> motor-assist).
  - *Win:* Automatically generate mathematically validated `Story`, `Balanced`, `Hardcore`, and `One-Handed` `FeelSpec` presets proven clearable on every level!
- **`#289` — Differentiable Cloth/Ragdoll Pose & Stunt Trajectory Fitting** (`foreplay-harness`, `foreplay-physics` · `GPL-3.0-only` / `MPL-2.0`)
  - *Inspiration:* PD muscle target optimization for `euphoria_ragdoll` & `PhysicsControl`.
  - *Win:* Solve PD muscle gains so characters land heroic superhero poses, survive stunts, or fall down stairs convincingly from arbitrary launch velocities.
- **`#290` — Procedural Level Geometry Mutation Driven by Fun-Curve Metrics** (`foreplay-harness`, `foreplay-polyamour` · `GPL-3.0-only` / `MPL-2.0`)
  - *Inspiration:* Mixed-initiative PCG adjusting jump heights, skate rail spacing, and cover sightlines to maximize flow telemetry.
  - *Win:* Co-optimize both level geometry (`Polyamour`) AND character `FeelSpec` jointly so skate lines and parkour routes never clip or stall momentum.
- **`#291` — Adversarial Softlock, Out-of-Bounds & Geometry-Clip Swarm Hunter** (`foreplay-verifier` · `GPL-3.0-only`)
  - *Inspiration:* Novelty-search / curiosity-driven RL + fuzzers attacking collisions.
  - *Win:* Unleash 1,000 curious bots at 10,000× speed overnight to discover every wall-clip seam, impossible ledge, and softlocked quest trigger before QA wakes up!
- **`#292` — Real-Time "Feel Mirror" Live Slider Sensitivity Preview in `foreplay-editor`** (`foreplay-editor`, `foreplay-harness` · `GPL-3.0-only`)
  - *Inspiration:* Immediate trajectory arc + Jacobian sensitivity heatmap in 3D viewport.
  - *Win:* Drag any physics/camera knob in Studio and immediately see 3D predicted jump/car/projectile trajectory ribbons update at 120 FPS!

### D.6 Zero-Sample Physical Acoustic Wavefield & Modal Foley Engine (`#293–#302`)

- **`#293` — Mesh-Eigenvalue Modal Audio Synthesis for Any Arbitrary `PolyMesh`** (`foreplay-polyamour`, `foreplay-audio` · `MPL-2.0`)
  - *Inspiration:* O'Brien/James tetrahedral eigenvalue solver feeding `physical_metasound::ModalResonatorBank` + `Klank` ZDF filters.
  - *Win:* Automatically solve resonant frequencies/decay modes directly from arbitrary fractured `PolyMesh` geometry (`0` hand-authored presets, `0` WAV files) whenever meshes slice or shatter!
- **`#294` — GPU Compute Ray-Traced Acoustic Diffraction, Occlusion & Convolution Reverb (`acoustic_raytrace.rs` V2)** (`foreplay-audio`, `foreplay-render` · `MPL-2.0`)
  - *Inspiration:* Steam Audio / Project Triton wavefield probes traced via `Cwbvh8`.
  - *Win:* Trace real-time sound rays alongside `LumenZero` light rays on GPU to compute accurate doorway diffraction, corner bending, material absorption, and dynamic multi-tap impulse responses!
- **`#295` — Continuous Physics-Coupled Contact Scrape, Roll & Friction Foley (`Phya` × `Klank`)** (`foreplay-audio`, `foreplay-physics` · `MPL-2.0`)
  - *Inspiration:* Continuous contact tangential impulse + surface micro-roughness spectra.
  - *Win:* Crate dragging, sword clashes, tire skids, and skate rail grinds evolve continuously with velocity, normal force, material pairing, and surface grit instead of looping canned `.wav`s!
- **`#296` — Real-Time Aerodynamic Wind Whistle, Rope Hum & Water Surf Waveguide Synth** (`foreplay-audio`, `foreplay-render` · `MPL-2.0`)
  - *Inspiration:* Vortex-shedding Karman street frequency (`f ≈ 0.2 v / d`) + filtered bubble/surf noise.
  - *Win:* Synthesize rushing air past skyscrapers/wings, whistling projectiles, and lapping waves directly from live `DynamicWind` & `OceanWaveField` velocities.
- **`#297` — Unified `Klank` + `PMS` + `Moan` Zero-Sample Orchestra & Soundscape Engine** (`foreplay-audio` · `MPL-2.0`)
  - *Inspiration:* Deep fusion of `/Users/xmacbookm5/Projects/{Klank, pms-physicalmodelingsynthesis, Sex/crates/moan-core}`.
  - *Win:* Ship an entire cinematic game score, interactive crowd voices, weapons, footsteps, and room acoustics inside `< 500 KB` of Rust DSP code!
- **`#298` — Sub-Sample Bullet/Explosion Shockwave Dispersion & Atmospheric Absorption** (`foreplay-audio` · `MPL-2.0`)
  - *Inspiration:* ISO 9613 atmospheric HF attenuation + speed-of-sound propagation delay buffer.
  - *Win:* Distant explosions arrive milliseconds/seconds late with crisp high frequencies eroded naturally into deep chest-thumping rumbles.
- **`#299` — Acoustic Material Authoring Coupled Directly to `Substrate` & `ChemistryGrid`** (`foreplay-audio`, `foreplay-ir` · `MPL-2.0`)
  - *Inspiration:* Unified physical material table (`Visual BSDF + Friction/Restitution + Acoustic Absorption/Modes`).
  - *Win:* Painting wet moss or rust onto metal in `foreplay-editor` simultaneously dampens its metallic ring, alters specular roughness, and lowers tire friction!
- **`#300` — Live Interactive Acoustic Wave-Field Visualizer in `foreplay-editor`** (`foreplay-editor`, `foreplay-audio` · `GPL-3.0-only` / `MPL-2.0`)
  - *Inspiration:* Real-time sound pressure heatmap & ray-path overlay in Studio 3D viewport.
  - *Win:* Designers actually *see* acoustic leaks, stealth sound cones, and reverb portals visually while placing walls or tuning stealth AI!
- **`#301` — Binaural Personalized HRTF & Dynamic Ear-Occlusion Muffling** (`foreplay-audio` · `MPL-2.0`)
  - *Inspiration:* Analytical head-shadowing ILD/ITD + pinna notch filter synthesis.
  - *Win:* Pinpoint enemy footsteps above/behind/underwater on standard stereo headphones with zero bloated KEMAR convolution tables, plus realistic concussion ringing/submersion damping.
- **`#302` — Audio-Driven Gameplay Sensors ("True Acoustic AI Perception")** (`foreplay-audio`, `foreplay-ai` · `MPL-2.0`)
  - *Inspiration:* Feeding actual synthesized acoustic SPL + masked frequency band (like `submariner`'s `ownShipMask`) to AI `SensoryPerception`.
  - *Win:* Enemies genuinely hear you masked by thunder, rain, or machinery—and quiet footsteps on carpet vs glass emerge purely from physics!

### D.7 SexOS Non-POSIX Capability Zero-Copy Ring-Buffer & Sub-100µs Direct Display Path (`#303–#310`)

- **`#303` — Sub-100 µs Input-to-Photon Bypass Path (`UsermodeHidRing -> Satin -> Silk Scanout`)** (`foreplay-platform`, `foreplay-render` · `MPL-2.0`)
  - *Inspiration:* `Sex` SASOS zero-syscall kernel architecture + late-latched camera matrix write in BAR1.
  - *Win:* Bypass POSIX epoll/compositor/swapchain queues completely on SexOS: poll HID ring -> late-latch camera right before scanout -> trigger `Silk` pageflip in `< 100 µs`!
- **`#304` — Real `Syscall 90` GPUDirect NVMe-to-BAR1 Page Lending Engine** (`foreplay-platform`, `foreplay-render` · `MPL-2.0`)
  - *Inspiration:* `sexos_runtime.rs` `SEXOS_SYSCALL_GPUDIRECT_LEND` wired to live SexOS kernel.
  - *Win:* Stream `200 GB` `.sexpkg-zero` meshlet/`Cwbvh8`/`.fntc` pages directly from NVMe into GPU BAR1 memory with zero CPU bounce-buffer copies or kernel page-cache pollution!
- **`#305` — Hardware PKU / Armv9 S1POE Capability Isolation for Untrusted Mods & AI Agents** (`foreplay-platform`, `foreplay-script` · `MPL-2.0`)
  - *Inspiration:* `Sex` `PR #411` canonical VA protection views + `SexChips` multi-ISA view HAL.
  - *Win:* Grant third-party mods, C++ `GDExtension`s, and live MCP agents zero-copy read access to selected ECS/VRAM views while hardware-faulting any rogue pointer touch outside their capability!
- **`#306` — `drag-vmm` Deterministic Micro-VM Hosting Untrusted Dedicated Servers & Anti-Cheat** (`foreplay-platform`, `foreplay-net` · `MPL-2.0`)
  - *Inspiration:* `/Users/xmacbookm5/Projects/Sex/crates/drag-vmm/`.
  - *Win:* Spin up instant `< 5 ms` micro-VMs per community lobby or mod session with hardware-enforced CPU/network/RAM quotas and deterministic clocks.
- **`#307` — Zero-Copy `SasStudioBus` Shared VRAM Between Game Runtime, `Polyamour` & `Silk`** (`foreplay-render`, `foreplay-editor` · `MPL-2.0` / `GPL-3.0-only`)
  - *Inspiration:* `neural_microframe.rs` `CoResidentVramBridge` wired to real SexOS PKU handles.
  - *Win:* Edit meshes in `Polyamour` (`sex-3d`), inspect frames in `foreplay-editor`, and preview live 120 Hz gameplay with zero PCIe readbacks or duplicate VRAM buffers!
- **`#308` — Single `.sexpkg-zero` Universal Binary Cartridge Running Identically on SexOS & POSIX** (`foreplay-player`, `foreplay-export` · `MPL-2.0` / `GPL-3.0-only`)
  - *Inspiration:* `zero_parse_boot.rs` `DualUniversal` dual-slab layout (AOT Bobbin + portable WGSL).
  - *Win:* Ship *one* game binary package: SexOS boots it zero-syscall via GPUDirect + `sm_86` SASS, while macOS/Linux/Windows/WebGPU mount the exact same geometry/scene slabs via `mmap`/HTTP `206` + WGSL!
- **`#309` — Hardware-Accelerated `SexChips` Multi-ISA Portability Suite (x86 PKU / Armv9 / RV64 / Apple)** (`foreplay-platform`, `foreplay-verifier` · `MPL-2.0` / `GPL-3.0-only`)
  - *Inspiration:* `SexChips/verify_all.py` multi-architecture integration gates.
  - *Win:* Run Foreplay's full engine & verifier seamlessly on x86_64 servers, Apple Silicon laptops, Armv9 handhelds, and RISC-V dev boards with verified capability isolation.
- **`#310` — SexOS Multi-Process Split-Privilege Studio (Crash-Proof Audio/Renderer/Script Domains)** (`foreplay-platform`, `foreplay-editor` · `MPL-2.0` / `GPL-3.0-only`)
  - *Inspiration:* `PDX_CALL_WAIT` 100 ns partner-domain handoff.
  - *Win:* Even if an experimental user shader, C++ extension, or script panics in its PKU domain, the Studio editor, audio engine, and unsaved `.fscn` state never crash or lose work!

### D.8 Semantic AI-Native Scene IR & Wild Moonshot Bets (`#311–#320`)

- **`#311` — Closed-Loop Single-Agent Game Studio (`IR + Polyamour + FeelSpec + MCP + Prover10kx`)** (`foreplay-harness`, `foreplay-atlas` · `GPL-3.0-only`)
  - *Inspiration:* Unifying `.fscn` + `.polyops` + `FeelSpec` + `foreplay/inspect_view` + `prover_10kx`.
  - *Win:* One agent receives a game pitch, greyboxes/sculpts meshes in `Polyamour`, synthesizes `.fntc` PBR & `Klank` SFX, wires GAS/`StateTree`, auto-tunes `FeelSpec` via 10,000× rollouts, and verifies zero softlocks—completely headlessly!
- **`#312` — Live "Directed Dream" Natural-Language Runtime World Mutation** (`foreplay-harness`, `foreplay-core`, `foreplay-polyamour` · `GPL-3.0-only` / `MPL-2.0`)
  - *Inspiration:* Streaming `EditorCommand` + `polyops` + `PCG` deltas safely mid-gameplay.
  - *Win:* Players or live dungeon-masters issue natural prompts (*"flood the plaza 0.5 m deep and spawn patrol boats"*) executed deterministically via validated `EditorCommand` transactions without breaking rollback!
- **`#313` — Portable Vendor-Free WGSL Neural Super-Resolution & Optical Flow (`ForeplaySR`)** (`foreplay-render` · `MPL-2.0`)
  - *Inspiration:* Pure WGSL compute temporal super-resolution + depth/motion-vector reprojection (`no DLSS/FSR/XeSS SDK lock-in`).
  - *Win:* Ship crisp spatial-temporal upscaling + 2×–4× micro-frame generation uniformly across WebGPU browsers, Apple Silicon, Steam Deck, AMD, NVIDIA, and SexOS!
- **`#314` — Cross-Engine Universal Cartridge (1 `.fscn` -> Native Binary + `64 KiB` WebGPU + Readable Three.js TS)** (`foreplay-export`, `foreplay-threejs` · `GPL-3.0-only`)
  - *Inspiration:* Unified IR preservation across three completely different runtime paradigms.
  - *Win:* No other engine on Earth compiles *one* semantic source project simultaneously into a native Metal/Vulkan/SexOS AAA build, a `64 KiB` WebGPU demopack, AND clean human-editable Vite + Three.js TypeScript!
- **`#315` — Zero-Trust Verified Deterministic Cloud/P2P Replay Proofs (`ZK` / Hash-Chained Tick Logs)** (`foreplay-net`, `foreplay-verifier` · `MPL-2.0` / `GPL-3.0-only`)
  - *Inspiration:* `OracleTraceSample` + deterministic `CompactReplayFrameV2` hash chains.
  - *Win:* Speedruns, esports tournaments, and leaderboard replays carry tiny `< 100 KB` verifiable input logs reproducible bit-for-bit on any referee machine to prove zero tampering!
- **`#316` — Real-Time Procedural Genre-Fusion Live-Shifter (`FPS <-> Skate <-> RTS <-> Flight`)** (`foreplay-core`, `foreplay-abilities` · `MPL-2.0`)
  - *Inspiration:* `ExperienceManager` FILO stack + `Battalion Wars` `tactical_hotswap` + `SkateHybridMode`.
  - *Win:* Step off a supersonic jet into third-person hover-skating, jump seamlessly into tactical squad RTS command overhead, and drop into 120 Hz arena FPS—all inside one continuous zero-load frame!
- **`#317` — "Living Blueprint" Bidirectional Code <-> Visual Graph <-> 3D Scene Sync (`Atlas` V2)** (`foreplay-atlas`, `foreplay-editor` · `GPL-3.0-only`)
  - *Inspiration:* 3JSE bidirectional semantic graph + Rust/TS/GDScript AST round-tripping.
  - *Win:* Edit a jump height slider in the 3D viewport, drag a Bezier node in `Atlas`, OR change the constant in TypeScript/GDScript/Rust—all four views stay mathematically synced!
- **`#318` — Synthetic Neural Training Ground: Export Headless Multi-Modal Datasets (`VisBuffer+Depth+Flow+Audio`)** (`foreplay-harness`, `foreplay-render` · `GPL-3.0-only` / `MPL-2.0`)
  - *Inspiration:* `foreplay-render` exact G-buffer/optical-flow/segmentation + `Soma` trajectory logger (`10,000×` headless).
  - *Win:* Use Foreplay itself as an ultra-fast synthetic robotics/embodied-AI simulator exporting pixel-accurate RGB-D, optical flow, acoustic waves, and contact forces directly to `NNE`/`Soma` trainers!
- **`#319` — Live Moddable `Polyamour` In-Game Player Workbench (Ship Studio Tools to Players Safely)** (`foreplay-polyamour`, `foreplay-player` · `MPL-2.0`)
  - *Inspiration:* `MPL-2.0` clean-room `Polyamour` + `WFC` + `Klank` compiled inside the shipping player runtime!
  - *Win:* Because `foreplay-polyamour` is `MPL-2.0` (not `GPL`), games built with Foreplay can legally ship full Blender-grade mesh sculpting, booleans, voxel hydrology, and procedural audio crafting directly to players inside closed-source commercial games!
- **`#320` — Mathematical Ship-Readiness Certificate ("Proof of Zero Softlocks, Zero Allocations & 100% Budget")** (`foreplay-verifier` · `GPL-3.0-only`)
  - *Inspiration:* Combining `proptest`, `prover_10kx`, `CountingAllocator`, hardware SSIM/FLIP, and license-boundary verifier into one final release seal.
  - *Win:* Every Foreplay game build earns a cryptographically signed engineering scorecard proving zero steady-state heap allocs, zero `GPL` contamination in `MPL-2.0` binaries, verified VRAM caps, and 10,000-rollout clearability!

---

## 7. Section E: Prioritized Execution Waves (Waves 16–25) & External Exhaustion Criteria

### E.1 Wave Roadmap (Waves 16 through 25)

| Wave | Codename & Focus | Included Item IDs | Primary Owner Track(s) | Exit Gate Verification |
| :--- | :--- | :--- | :--- | :--- |
| **Wave 16** | **GPU Hardware Reality Pass (`VisBuffer` + `VeloCluster` + `.fntc` + `LumenZero` Live)** | `#001–#016`, `#166–#178`, `#214–#215`, `#221–#222` | Carbon (High) + Verifier | Real `wgpu 30` hardware render pass issues `1` indirect draw (`MultiDrawIndirectCount`), zero-overdraw `VisBuffer` + inline `.fntc` workgroup decode + hardware SSIM/FLIP `>= 0.985` + GPU timestamp flamegraph dock. |
| **Wave 17** | **UE 5.9 Remaining Rendering & Deformer Frontiers (`Substrate`, `VSM`, `Hair`, `DeformerGraph`, `ControlRig`, `ACL`, `RigLogic`)** | `#017–#042`, `#057–#060` | Carbon (High) + Hydrogen | `Substrate` BSDF slab compiler, VSM persistent page cache, WGSL `DeformerGraph` dual-quat + morphs, `ControlRig` PBIK + SplineIK, `ACL` compressed tracks, `RigLogic` FACS DNA, and `Mutable` garment culling pass adversarial fuzzers. |
| **Wave 18** | **Zero-Sample Acoustics & Sibling DSP Fusion (`Klank` + `PMS` + `Moan` + `Metasound` + `Harmonix` + `AudioRaytrace`)** | `#069–#077`, `#149–#154`, `#293–#302` | Carbon (High) + Hydrogen | `Klank`, `PMS`, and `Moan` compiled cleanly inside `foreplay-audio` (`MPL-2.0`); mesh-eigenvalue modal shatter synthesis + GPU `Cwbvh8` acoustic raytracing + `Metasound`/`Harmonix` sample-accurate MIDI sync verified 0-alloc at 48/96 kHz. |
| **Wave 19** | **Exhaust `j3games` Goldmine (`raingame`, `rosebud`, `spider-city`, `liquidcraft`, `planecrash2`, `submariner`, `slowroads`, `stereopolis`, `suprasurfer` barrel)** | `#091–#148` | Hydrogen + Carbon | All 88%-remaining `j3games` gameplay systems ported cleanly into `foreplay-core`/`physics`/`ai`/`rpg`/`render`, plus 4 new playable flagship `.fscn` slices (`raingame_havana_casebook`, `spider_city_swing`, `liquidcraft_oobleck`, `submariner_horchraum`). |
| **Wave 20** | **UE 5.9 Physics, Destruction, Fluid, Networking & `NNE`/`MassEntity` Completion** | `#043–#056`, `#061–#068`, `#078–#090`, `#163–#165`, `#223–#225` | Carbon (High) + Hydrogen | `ChaosVehicles`/`ModularVehicle`, `ChaosFlesh` corotated XPBD, `ChaosCloth`, Voronoi + `Blast` fracture, `NiagaraFluids`, `Iris`/`ReplicationGraph`/QUIC, `MassEntity` 50k crowd chunking, `NNE` RDG inference, and `LearningAgents` RL verified. |
| **Wave 21** | **SIMD Core, `<= 64–128 KiB` `no_std` WebGPU & `200 GB` Out-of-Core Streaming (`fpck-v2` `mmap`)** | `#179–#213`, `#219–#220`, `#226–#240` | Carbon (High) + Hydrogen | `wide`/NEON SoA 100k transforms `< 0.25 ms`, `no_std` WebGPU micro-build proven `<= 64 KiB` / `<= 128 KiB`, `< 5 ms` `mmap` `.fpck-v2` cold boot, live HTTP `206` OPFS streaming, and `CountingAllocator` zero-alloc release gate passes! |
| **Wave 22** | **Hybrid 3DGS + `VeloCluster` + SDF Unified Renderer & `Polyamour` V2 (`sex-3d` CAD/Retopo)** | `#155`, `#157–#158`, `#253–#262` | Carbon (High) + Hydrogen | WGSL radix-sorted 3DGS composited depth-accurately with `VisBuffer` meshlets + relightable SH splats + rigged 3DGS avatars + `sex-3d` CAD sketch/retopo/grease-pencil + automated splat->collider pipeline verified. |
| **Wave 23** | **SexOS SASOS Hardware Path, `Soma` On-Device Micro-Brains & `CoW` Multiverse Forking** | `#156`, `#159–#162`, `#263–#282`, `#303–#310` | Carbon (High) + Verifier | Real `Sex` PKU canonical VA views + `Syscall 90` GPUDirect + `SexChips` Armv9/RV64/Apple HAL + `drag-vmm`; `16–64` `CoW` world forks in `< 0.5 ms` driving MCTS boss AI; `< 2 MB` INT4/ternary `Soma` WGSL NPC brains + sleep consolidation. |
| **Wave 24** | **Differentiable Physics, `10,000×` `FeelSpec` Optimizer & "Impossible Ports" `200 GB -> 2 GB` Transcoder** | `#241–#252`, `#283–#292` | Carbon + Hydrogen + Verifier | Real parallel `10,000×` CMA-ES `FeelSpec` optimizer tunes jump/vehicle/combat curves automatically; `Impossible Ports` CLI transcodes a multi-GB desktop scene into `< 150 MB` Steam Deck / WebGPU package running at 120 FPS via `.fntc` + impostors + `Klank` + micro-frames! |
| **Wave 25** | **Autonomous Closed-Loop Game Studio, Optional Mega-Media Scrape & V2 Final Hardening** | `#311–#320` + optional `City Sample` (100 GB) & `Electric Dreams` (54 GB) | All Tracks + Verifier | Single AI agent creates, models, rigs, scores, tunes, and mathematically proves a playable game slice headlessly via MCP + `.fscn`; all `320` items verified under `foreplay doctor` & expanded `foreplay-verifier` certificate! |

---

### E.2 Exact External Code Exhaustion Criteria ("When Do We Stop Scraping & Go 100% Internal V2?")

We formally declare **100% External Source Exhaustion** and lock **100% of engineering cycles onto Internal V2 Optimization, Reinvention & Game Shipping** once ALL FIVE criteria below turn green:

1. **Downloaded UE Marketplace / Fab Packs (`100%`):**
   - `MyProject/Plugins` (`Multipla` edge cases) audited AND optional mega-environment media packs (`City Sample` 100 GB + `Electric Dreams Env` 54 GB) either PCG-scraped into procedural schemas/JSON or formally archived as non-blocking media-only packs (`0` remaining unported engine mechanics).
2. **UE 5.9 (`961` Plugins + C++ Runtime) & UE 4.27 (`100%` Architecture Parity):**
   - Every core non-editor runtime paradigm in Sections `#001–#090` (`MegaLights`, `Substrate`, `Lumen` Surface Cache, `VSM`, `HairStrands`, `HeterogeneousVolumes`, `AVBOIT`, `VRS`, `Mutable`, `ControlRig`, `DeformerGraph`, `MLDeformer`, `ACL`, `RigLogic`, `ChaosVehicles`/`Flesh`/`Cloth`, `NiagaraFluids`, `Metasound`, `Harmonix`, `Iris`, `ReplicationGraph`, `MassEntity`, `NNE`, `LearningAgents`, `DaySequence`, `AutoRTFM`, `StateStream`) has either a clean-room `MPL-2.0` Rust equivalent or a deliberate, documented architectural supersession (e.g., `VeloCluster` over Nanite, `LumenZero` over raw Lumen, `Bobbin` over offline shader cook).
3. **`j3games` Archive (`100%` Mechanics Harvested):**
   - Every distinct game-mechanic cluster across `~120` local projects (`raingame`, `rosebud`, `spider-city`, `liquidcraft`, `planecrash2`, `submariner`, `slowroads`, `zendrive`, `stereopolis`, `xirtus-humankit`, `xverse`/`xmetaspace`, `valleygirlofdeath`, `mendalhop`, `suprasurfer`, `onslaught-shooter/*`) is extracted into reusable Foreplay crate modules & verified `.fscn`/template slices (`>= 95%` functional parity; remaining repos marked redundant/superseded in an exhaustion ledger).
4. **External Rust Ports & Decomps (`100%` Structural Patterns Captured):**
   - `veloren` voxel/climate, `n64recomp` microcode->WGSL HLE, `OpenMW` ESM/BSA, `idTech` BSP/PVS, and `OpenTTD`/`Factorio` logistics complete our `foreplay-porthost` & `foreplay-rpg` clean-room port toolkit.
5. **Sibling `SexOS` / `Soma` / `PMS` / `Klank` / `Moan` / `Polyamour` / `SexChips` Deep Integration (`100%` Live-Wired):**
   - **Zero CPU-only mocks remain** where live sibling engines exist: `Klank`, `PMS`, and `Moan` run natively inside `foreplay-audio`; `Sex` PKU / `Syscall 90` / `drag-vmm` + `SexChips` HAL run inside `foreplay-platform`; `soma` `.craft` sleep-consolidated brains run inside `foreplay-ai`; `sex-3d` CAD/retopo runs inside `foreplay-polyamour`.

> **Final Milestone Rule:** Once Criteria 1–5 are green, **external port scraping closes permanently**. Every subsequent commit focuses strictly on making Foreplay **faster (`< 1 ms` CPU, `1,000 FPS` GPU), smaller (`<= 64 KiB` WebGPU micro-builds & `200 GB -> 2 GB` Impossible Ports), smarter (`Soma` + `CoW` Multiverse + Differentiable `FeelSpec`), and rock-solid across real shipping games**.
