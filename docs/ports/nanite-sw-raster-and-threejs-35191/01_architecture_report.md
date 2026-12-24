# Nanite-Superior Hybrid SW/HW Compute Rasterizer, Adaptive Cluster DAG Heuristics & Three.js PR #35191 Integration

> **Target Workspace:** `/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine`  
> **Reference Studied:** Three.js PR #35191 (`StandardDrawingPipeline`, `MeshletDrawingPipeline`, `VisibilityBufferDrawingPipeline`, `MeshletGeometryUtils` — **MIT**)  
> **License Boundary:**
> - `crates/foreplay-render` (`MPL-2.0`, zero `unsafe`, zero `todo!()`):
>   - [nanite_sw_raster.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-render/src/nanite_sw_raster.rs)
>   - [nanite_dag_heuristics.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-render/src/nanite_dag_heuristics.rs)
>   - Re-exports in [lib.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-render/src/lib.rs)
> - `crates/foreplay-threejs` (`GPL-3.0-only`):
>   - [compiler.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-threejs/src/compiler.rs)
>   - [lib.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-threejs/src/lib.rs)

---

## 1. Executive Summary

Three.js PR #35191 introduced a modular `renderer.drawingPipeline` architecture with GPU-driven meshlets (`MeshletDrawingPipeline`) and a portable WebGPU hybrid software/hardware visibility buffer (`VisibilityBufferDrawingPipeline`). While `foreplay-render` already surpassed PR #35191 on **virtualized geometry page-fault streaming & O(1) LRU VRAM pools** ([nanite_virtual_stream.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-render/src/nanite_virtual_stream.rs)), **2-pass Hi-Z culling** ([nanite_cluster_gpu.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-render/src/nanite_cluster_gpu.rs)), and **64-bit VisBuffer + `.fntc` neural material resolve + 3DGS compositing** ([gpu_visbuf_3dgs_sr.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-render/src/gpu_visbuf_3dgs_sr.rs)), PR #35191 highlighted **four concrete gaps** we closed with clean-room, hardware-verified Rust + `wgpu 30` WGSL implementations, plus direct web-export integration:

1. **Hybrid SW/HW Compute Rasterizer & Portable 32-Bit Atomic VisBuffer** ([nanite_sw_raster.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-render/src/nanite_sw_raster.rs)):
   - Workgroup-per-cluster compute rasterization for sub-pixel/micro-triangles (`256×` fixed-point subpixel integer edge functions + top-left fill rule), routing large and near-plane-crossing clusters atomically to a hardware `draw_indirect` queue.
   - Avoids 64-bit GPU atomic lock-in via **32-bit `atomicMax` on reverse-Z (`1.0 - ndc.z`) + two-pass payload write**, plus a **per-material / per-object bounding-box resolve planner** (`build_material_resolve_boxes`).
2. **Adaptive Cluster DAG Topology Profiler & Permissive/Sloppy LOD Fallback** ([nanite_dag_heuristics.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-render/src/nanite_dag_heuristics.rs)):
   - `O(V + E)` topology profiler (`MeshTopologyProfile`) detects open surfaces (`boundary_edge_ratio >= 0.4`, e.g., foliage cards) and faceted/hard-edged architecture (`hard_edge_ratio >= 0.25`), automatically selecting `OpenSurfaceLodChain` vs `LockedGroupDag` and `GlobalVertexPull` (`384` verts/cluster) vs `CompactLocalIndexed` (`128` verts/cluster).
   - 3-tier permissive/sloppy simplification fallback (`MIN_LOD_REDUCTION = 0.85`, `SLOPPY_ERROR_SCALE = 4.0`) prevents LOD chains from stalling on hard-edged buildings.
3. **Adaptive Hi-Z Occlusion Controller & Orthographic Shadow-Cascade GPU Cluster Culler** ([nanite_dag_heuristics.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-render/src/nanite_dag_heuristics.rs)):
   - `AdaptiveOcclusionController` tracks rolling Hi-Z payoff vs pass cost and auto-disables Hi-Z on open scenes (re-probing periodically or on camera jumps).
   - `OrthoShadowClusterCullerGpu` (`cs_cull_ortho_shadow_clusters`) computes exact distance-independent orthographic texel SSE, conservative `displacement_pad_m` frustum expansion, and parallel-ray local-space backface normal-cone culling.
4. **Opt-In Three.js WebGPU `DrawingPipeline` Export** ([compiler.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-threejs/src/compiler.rs)):
   - `ThreeJsDrawingPipelineMode` (`Standard`, `Meshlet`, `VisibilityBuffer`) with Vite-safe/TypeScript-safe dynamic import and automatic fallback to `StandardDrawingPipeline` on Three.js `0.186` or WebGL.

---

## 2. Architecture & Where Our Rust Implementation Surpasses PR #35191

| Capability | Three.js PR #35191 (JS/TSL) | Foreplay Engine (Rust + `wgpu 30` WGSL) |
| :--- | :--- | :--- |
| **Virtual Geometry Streaming** | All meshlets resident in GPU buffers | GPU page-fault emission + O(1) LRU VRAM pool + resident-ancestor fallback ([nanite_virtual_stream.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-render/src/nanite_virtual_stream.rs)) |
| **SW Compute Rasterizer Depth** | Disabled when `reversedDepthBuffer === true` | Native reverse-Z (`1.0 - ndc.z`) bit-cast to `u32` `atomicMax` with `0u` background, convertible 1:1 to `GpuVisBufferTexel` |
| **Cluster Size & Barrier Safety** | 64 tris/cluster (`MESHLET_SIZE = 64`) | Up to **128 tris/cluster** via uniform 2-pass stride in `@workgroup_size(64,1,1)` with Naga/Metal-compliant uniform `workgroupBarrier()` |
| **Payload Memory Model** | Non-atomic payload store | `array<atomic<u32>>` `atomicStore` eliminating cross-workgroup store-race UB on Metal/Vulkan |
| **WebGPU Storage Budget** | Separate indirect + stats buffers | Packed 48-byte `GpuSwRoutingHeader` (`GpuHwIndirectArgs` + `GpuSwHwRoutingCounters`) staying within the default **8 storage buffer** WebGPU limit |
| **Open-Surface & Faceted DAG** | WASM `meshopt` clusterizer/simplifier | Native zero-GC Rust `O(V + E)` `MeshTopologyProfile` + perpendicular border quadric penalties + 3-tier permissive/sloppy fallback |
| **Shadow Cascade Culling** | Shared culling path | Dedicated `cs_cull_ortho_shadow_clusters` with distance-independent ortho texel SSE, `displacement_pad_m` padding, and scale-invariant parallel-ray cone culling |
| **Verification** | Browser E2E screenshots | Deterministic CPU mirrors + live hardware Apple Metal `wgpu 30` compute execution with bit-exact parity tests |

---

## 3. Verification Matrix (Live Apple Silicon Metal `wgpu 30`)

| Crate / Suite | Command | Result |
| :--- | :--- | :--- |
| `foreplay-render` (SW/HW Raster + DAG Heuristics + VisBuffer/3DGS/SR) | `cargo test -p foreplay-render -- nanite_sw_raster nanite_dag_heuristics gpu_visbuf_3dgs_sr` | **34 passed, 0 failed** (`1.80s`, live Apple Metal GPU) |
| `foreplay-threejs` (`DrawingPipeline` modes + backcompat) | `cargo test -p foreplay-threejs` | **31 passed, 0 failed** (`0` clippy warnings) |
| Downstream workspace callers (`foreplay-verifier`, `foreplay-harness`, `foreplay-editor`, `foreplay-export`) | `cargo check -p foreplay-verifier -p foreplay-harness -p foreplay-editor -p foreplay-export` | **Clean check** (all 4 struct-literal callers reconciled with `..Default::default()`) |
| Static lint (`nanite_sw_raster.rs`, `nanite_dag_heuristics.rs`, `foreplay-threejs`) | `cargo clippy ... --all-targets -- -D warnings` | **0 warnings** in all new/modified modules |
