# 2026-12-18T18-55-00Z_fp_engine_raytracing_supremacy_plan

- **Timestamp:** `2026-12-18T18:55:00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-graphics-architecture`
- **Verifier:** `PASS` via `Verified all cited file paths, symbols, git/GitHub issue #6 state, and rayengine files directly via read_file, rg, and gh api; verified artifact creation.` (repaired=False)

## Task
Deeply research juggrnaute/rayengine, fp-engine/polymour RT modules, industry/academic SOTA (NVIDIA/AMD/Intel/PS/Xbox/UE5/RAGE/SIGGRAPH), and produce a Ray Tracing Supremacy Plan for team review on xirtus/Foreplay#6 before fanning out agents.

## Context
Repo: deluxeSoftware/fp-engine, crates: foreplay-render, foreplay-polyamour, foreplay-editor, foreplay-player

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audit fp-engine RT modules, live player/editor wiring, and xirtus/Foreplay#6 coordination rules before designing the architecture.
**Action:**
```
read_file(foreplay-render/src/{lib,wavefront_restir,cwbvh_batch_ray,gpu_pathtracer,neural_wavelet_gi,megalights_substrate,hybrid_rt_gi,lumen_zero,arbor_nanite_gpu,ntc,gpu_visbuf_3dgs_sr,gen2_moonshots,unified_pipeline,bobbin_jit,temple_gpu}.rs) && read_file(foreplay-polyamour/src/pathtracer.rs, foreplay-editor/src/tabs/polyamour_model.rs) && gh issue view 6 --comments
```
**Observation:**
```
Found rich unwired RT/GI primitives (80B Cwbvh8Node, Wavefront+ReSTIR DI, SoftwareOmm64, Tet-CWBVH8, CanopyGaussianSplat48, Haar-Wavelet SH, FNTC/KAN, Bobbin JIT) while live player runs Clustered Forward+ and polyamour_model.rs traces a 96x64 proxy box. Issue #6 requires single-home ownership and screen-wired proof.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Inspect juggrnaute/rayengine releases (v0.1.1-v0.1.7-alpha), HLSL shaders, and GPU scene contract via GitHub API, and synthesize NVIDIA/AMD/Intel/Sony/RAGE/UE5/SIGGRAPH 2024-2026 research.
**Action:**
```
gh api repos/juggrnaute/rayengine/{releases,contents/docs/path-tracing.md,contents/docs/decisions/0001-gpu-scene-contract.md,contents/shaders/...} && search_web(NVIDIA Mega Geometry/NRC/DXR1.2, AMD RDNA4/Project Amethyst/DGF, Intel TSNC/LinAlg/PSF, RAGE GTA6/UE5 MegaLights, SIGGRAPH 2025-2026 ReSTIR PG/3DGRT)
```
**Observation:**
```
Extracted decoupled LightPicking (27-44% faster camera pass), bounce-only SER, LightTree 0.125 defensive mixture, SM 6.10 INT8/FP16 RayDenoiser with SpecularMotionAt, GlassInFactor, moving-caster non-swaying foliage rule, and subpixel jitter stillness guard.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Write comprehensive Ray Tracing Supremacy Plan combining VisBuffer-first Hybrid Wavefront, Heterogeneous Unified-BVH8, Haar-NRC+ReSTIR PG, Multi-Physics Ray Sharing, ForeplayDenoiser+ForeplaySR, and Polyamour live bakers for Issue #6 consultation.
**Action:**
```
write_file(raytracing_supremacy_plan.md)
```
**Observation:**
```
Created raytracing_supremacy_plan.md with grounded workspace audit, research synthesis, 6 novel architectural leaps, 7-phase roadmap, and 5 open decisions for xirtus/Foreplay#6.
```

## Verifier Notes
Planning and architecture research only; no repository source code modified yet pending Issue #6 team review.
