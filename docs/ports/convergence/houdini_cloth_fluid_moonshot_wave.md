# Wave 28: Houdini-Vellum & Neural-Physics Fabric / Fluid Moonshot Wave

**Date:** 2026-12-18  
**Track:** Convergence (Track X) & Fernbank (Track F) — Clean-Room `MPL-2.0` Runtime + `GPL-3.0-only` Tooling/Verification  
**Goal:** Extract the highest-leverage physics, GPU compute, and rendering breakthroughs from the 19 evaluated cloth/fluid/graphics repositories into a unified, Rust-native, GPU-first architecture delivering **Houdini-Vellum-grade multiphysics & fabric realism** with **10×–1000× lower memory/compute budgets** on Steam Deck / iGPU / SexOS and desktop GPUs.

---

## 1. Repository Audit & Triage (19 Evaluated URLs)

| Repository | License | Verdict | Extracted Value for `fp-engine` |
| :--- | :--- | :--- | :--- |
| `wrong-nebula/tinyNeDO` | Apache-2.0 | **Core Target (A)** | 26.8 KB FP16 SRAM 3-level V-cycle neural deformable optimizer, deterministic 64-bit `(hi, lo)` fixed-point gradient scatter, lock-free `atomicMin` Planar-DAT (`VT+EE`), Cosserat elastic hair/rods, live tearing/elastoplasticity, `64³` solid-angle GPU Mesh-to-SDF baker, zero-readback rigid coupling, `< 0.3 ms` coarse-to-fine cage upsampler. |
| `zhojyu/nedo` & `nedo.pdf` | Apache-2.0 | **Core Target (A)** | Original NeDO incremental potential formulation, graph-network preconditioner architecture, Planar-DAT separator certification. |
| `scottstts/NeDO-Web-Sim` | Apache-2.0 | **Core Target (A)** | Clean-room WGSL multi-stage V-cycle dispatch, BVH trimesh broadphase, kinematic bone-pin attachment patterns. |
| `serdarozturk/three-drape` | Apache-2.0 | **Core Target (A/C)** | Topological mesh cutting (`cutAlong` + `splitEdges`), stencil-buffered multi-layer garment occlusion (`layerGarments`), per-vertex collider margins (preventing cloth slip through fingers), skinned collider sweep carry-over. |
| `Ni-zav/nedo-blender` | Apache-2.0 / Python | Reference | Blender authoring UX & preset stiffness curves. |
| `Simulation-Intelligence/BS-Cloth` | Apache-2.0 | **Moonshot Target (A)** | SIGGRAPH 2026 B-Spline Finite Elements for cloth: $C^1$-smooth bicubic control grids (**16×–64× fewer DOFs**), split membrane/bending quadrature, analytical curvature-continuous wrinkles on weak hardware. |
| `colingalbraith/ClothDD` | MIT | **Core Target (A)** | 12-color graph-colored XPBD constraint batching (zero atomics / race-free parallel Gauss-Seidel) + domain-decomposed solving. |
| `openxrlab/xrtailor` | Apache-2.0 | **Core Target (A)** | Swift vs. Quality dual-mode cloth presets, anisotropic warp/weft/shear tuning, SMPL/body binding. |
| `openfashion-labs/ac9_cloth_sim` | Python | Reference | 2D sewing pattern panel -> VBD garment draping workflow (extends `foreplay-persona::garment_cloth`). |
| `humansensinglab/OmniFabric` | Apache-2.0 | **Core Target (C)** | Canonical sewing-pattern UV square layout packing & coherent seam-aligned fabric texture synthesis. |
| `sciecode/sheen` | MIT | Reference | Lightweight GPGPU cloth compute shader ping-pong patterns. |
| `dgreenheck/threejs-particle-fluids` | MIT | **Core Target (B)** | Unified GPU PBF + XPBD cloth + Implicit Oriented-Particle Shape-Matching soft bodies + gas tracers in **one 30-bit Morton Z-curve (`part1by2`) spatial hash** (**2–2.8× faster on Apple Silicon**), Implicit Jacobi viscosity (`(I - dt ν L)v = v0`), **8³ brick-skipped Zhu-Bridson `SurfaceField` SDF** with meniscus wall-climb & motion-stretch, Beer-Lambert raymarched surface. |
| `scottstts/Threejs-Awesome-Graphics-Agent-Skills` | MIT | **Core Target (C)** | Modular `three/webgpu` + `three/tsl` shader patterns (wetness/porosity, silhouette POM, temporal stability) for `foreplay-threejs`. |
| `mmmovania/opencloth` | BSD-2-Clause | Baseline | Educational OpenGL solvers (already surpassed in `foreplay-physics::destruction_cloth_crush`). |
| `coreqode/awesome-cloth-simulation`, `ksons/awesome-cloth-simulation`, `dragonbook/awesome-cloth` | Lists | Reference | Literature indexes. |
| `danielmiessler/Fabric`, `FabricMC/fabric` | MIT / Apache-2.0 | **Skipped** | Unrelated AI prompt CLI and Minecraft mod loader. |

---

## 2. Moonshots & Rust-Native Upgrades ("100× Faster / 1000× Smaller / 10× Weaker Hardware")

1. **26.8 KB Neural-V-Cycle Physics (`foreplay-physics::neural_deform`)**: Replaces 100+ slow CPU XPBD iterations or 100 MB baked Alembic vertex caches with a `26.8 KB` FP16 multigrid neural optimizer + deterministic 64-bit `(hi, lo)` fixed-point scatter + lock-free Planar-DAT (`VT+EE`) zero-clipping guarantee + `< 0.3 ms` coarse-to-fine cage upsampler (`2K` physics cage -> `60K` mesh / `3DGS` splats).
2. **Bicubic B-Spline FEM Cloth + Analytical Micro-Wrinkles (`foreplay-physics::bspline_cloth`)**: Compresses a `128×128` (`16,384`-vertex) garment into a `16×16` (`256`-control-point) $C^1$-smooth bicubic B-spline cage (**64× fewer DOFs**) with split membrane/bending Gauss quadrature and strain-tensor micro-wrinkle normals — running smoothly on Steam Deck / SexOS / iGPUs.
3. **Unified Morton-Z Houdini Vellum + Brick-Skipped 3D SurfaceField (`foreplay-render::vellum_gpu`)**: Unifies PBF liquid, implicit viscosity, XPBD cloth, oriented-particle soft bodies, and smoke tracers in ONE 30-bit Morton Z-curve spatial hash (`2–2.8×` faster Apple Silicon cache locality), with `8³` brick-skipped Zhu-Bridson `SurfaceField` (`Rgba16Float`), meniscus wall-climb, velocity motion-stretch, and two-way fluid-cloth wetting/drag.
4. **Zero-VRAM Procedural Fabric Optics (`foreplay-render::fabric_optics`)**: Replaces multi-megabyte 4K weave texture sets (`0 bytes` of weave textures = **1000× smaller VRAM**) with analytical Estevez-Kulla Charlie microfiber sheen, anisotropic warp/weft specular (Silk, Linen, Denim, Velvet, Wool), seam topstitching, strain-driven micro-wrinkles, and wetness porosity darkening.
5. **Topological Garment Tailoring & `foreplay-threejs` WebGPU Export (`foreplay-persona::garment_cloth`, `foreplay-threejs::compiler`)**: Adds 12-color graph-colored XPBD batching, topological edge-path cutting (`cut_along_edge_path`), garment stencil layer ordering, and `three/webgpu` + `three/tsl` Charlie-sheen & Vellum fluid export.

---

## 3. Execution Lanes

- **Lane A (`foreplay-physics` + `foreplay-persona`):** `neural_deform.rs`, `bspline_cloth.rs`, and `garment_cloth.rs` graph-coloring + cutting + garment layering.
- **Lane B (`foreplay-render::vellum_gpu`):** Morton-Z unified Vellum multiphysics + implicit viscosity + oriented-particle shape matching + brick-skipped `SurfaceField` + raymarched liquid WGSL + Metal/Vulkan `wgpu 30` tests.
- **Lane C (`foreplay-render::fabric_optics` + `foreplay-threejs`):** Charlie sheen + anisotropic procedural weave WGSL + pattern UV packing + `foreplay-threejs` TSL fabric/vellum export.
- **Lane D (`foreplay-verifier::wave28_cloth_fluid_suites`):** Adversarial `proptest` invariants, zero-NaN / energy / momentum / zero-penetration / DOF-compression / license-boundary gates.
