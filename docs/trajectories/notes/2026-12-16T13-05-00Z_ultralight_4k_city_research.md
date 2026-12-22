# 2026-12-16T13-05-00Z_ultralight_4k_city_research

- **Timestamp:** `2026-12-16T13:05:00Z`
- **Teacher:** `google/gemini-4-neon` (`cot_access=summary`, `effort=medium`)
- **Domain:** `graphics-procedural-architecture`
- **Verifier:** `PASS` via `direct_source_and_web_verification` (repaired=False)

## Task
Research Leonxlnx/athenaion, modern vibe-coded & academic repos, and NVIDIA/Intel neural compression & GPU procedural techniques for 4K 200+ FPS ultralight maps, plus 12 additional moonshots.

## Context
Repo: deluxeSoftware/fp-engine (Rust, wgpu, VisBuffer, .fpck-v2, ForeplaySR)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect Leonxlnx/athenaion directly via GitHub raw API and check fp-engine existing V2 VisBuffer and 64KiB micro-cartridge docs to ground recommendations.
**Action:**
```
curl README.md, CONTRACT.md, footprints.js, city/plan.js, city/lots.js, city/house.js, core/materials.js, core/pipeline.js; read_file fp-engine V2 reports
```
**Observation:**
```
Verified athenaion is MIT-licensed ~45k LOC Three.js offline-accumulated world with tensor-field Jobard-Lefer street planner, SAT lot subdivision, Footprints occupancy hash, attribute-packed world-space shaders, and LTM/OkLCh grading. Verified fp-engine already has HardwareVisBufferDispatcher, .fntc workgroup MLP, 3DGS compositor, ForeplaySR, and .fpck-v2 Micro64KiBCartridge.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Search NVIDIA RTX Kit, Intel TSNC/Cooperative Vectors, AMD/HPG GPU Work Graphs, SIGGRAPH/ECCV compact 3DGS/meshlet repos, and 2025-2026 vibe-coded zero-asset WebGPU repos.
**Action:**
```
search_web across NVIDIA-RTX, Intel GameTechDev/arXiv:2506.06040, GPUOpen Work Graphs, Bloodwyn/gptree, Bloodwyn/compressed-meshlet-paper, zeux/meshoptimizer, YihangChen-ee/HAC-plus, city-super/Scaffold-GS & V3DG, LiYukeee/CityGo, OtherWorlds, lo-th/3.city
```
**Observation:**
```
Identified Intel TSNC (18x / ~94.4% reduction via BC1 latents + Cooperative Vectors), NVIDIA RTXNTC/RTXNS/RTXMG/RTXGI NRC (85-96% VRAM reduction), GPU Work Graphs zero-CPU proceduralism (HPG 2024/2025), HAC++ (>100x 3DGS compression), and compressed GTS meshlets.
```

## Verifier Notes
Verified athenaion source modules via raw GitHub fetch, fp-engine V2 architecture reports via read_file, and NVIDIA/Intel/SIGGRAPH/vibe-coded GitHub repos via search_web.
