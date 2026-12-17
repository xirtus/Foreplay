# V2 Hardware GPU VisBuffer, Hybrid 3DGS & `ForeplaySR` — Architecture & Verification Report

> **Target Workspace:** `/Users/xmacbookm5/Projects/sexlife/Foreplay`  
> **Track:** `21A — V2 Hardware GPU VisBuffer, ForeplaySR & 3DGS Renderer Architect`  
> **Roadmap Coverage:** Waves 21 & 22 (`#166–#178`, `#253–#262`, `#313`)  
> **License Boundary:** `MPL-2.0` (`crates/foreplay-render`, zero `unsafe`, zero `todo!()`)  
> **Runtime Module:** [gpu_visbuf_3dgs_sr.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/gpu_visbuf_3dgs_sr.rs) | Re-exports: [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/lib.rs#L13-L102)

---

## 1. Executive Summary

V1 of `foreplay-render` introduced CPU reference implementations for Nanite-style meshlet DAGs ([meshlet.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/meshlet.rs)), 1-draw-call visibility buffering ([visbuf_pipeline.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/visbuf_pipeline.rs)), `.fntc` 13-channel neural material compression ([ntc.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/ntc.rs)), and Forward+ `wgpu 30.0.2` rasterization ([wgpu_backend.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/wgpu_backend.rs)).

Track 21A upgrades those V1 scaffolds into live hardware `wgpu 30.0.2` WGSL compute/render pipelines validated and executed directly on Apple Metal (with deterministic CPU software mirrors for headless driverless CI):

1. **Hardware Two-Phase Meshlet Culler + 64-Bit `VisBuffer` + Inline `.fntc` Resolve (`#166–#172`):**
   - [`GPU_VISBUF_CULL_RESOLVE_WGSL`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/gpu_visbuf_3dgs_sr.rs#L466) + [`GPU_VISBUF_RASTER_WGSL`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/gpu_visbuf_3dgs_sr.rs#L969) orchestrated by [`HardwareVisBufferDispatcher`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/gpu_visbuf_3dgs_sr.rs#L1045).
   - Zero CPU instance/meshlet loops: `cs_cull_meshlets_hiz` tests frustum planes, normal cones, and previous-frame Hi-Z mips on GPU, atomically compacting surviving clusters into indirect draw/dispatch buffers (`GpuIndirectDrawIndexedArgs`, `GpuDispatchIndirectArgs`, `GpuVisBufCullStats`).
   - A single `draw_indirect` hardware raster pass writes `Rg32Uint` 64-bit `(depth_bits, instance_id[14] | meshlet_id[12] | prim_id[6])` texels under `Depth32Float` depth testing, followed by zero-overdraw `cs_resolve_visbuffer_pbr` (1 shade per visible pixel, analytic barycentrics + `ddx`/`ddy` UV derivatives, and `var<workgroup>` 12,576 B FP16 `.fntc` MLP evaluation).

2. **Hybrid 3D Gaussian Splatting (3DGS) + `VisBuffer` Depth-Accurate Compositor (`#253–#260`):**
   - Full clean-room Kerbl et al. 3DGS math in Rust + [`HYBRID_3DGS_COMPOSITE_WGSL`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/gpu_visbuf_3dgs_sr.rs#L2716).
   - Computes $\Sigma = R(q)\operatorname{diag}(s^2)R(q)^T$, perspective Jacobian projection $\Sigma_{2D} = J W \Sigma W^T J^T + 0.3 I$, conic inverse $(a, b, c) = \Sigma_{2D}^{-1}$, $3\sigma$ screen bounding radius, Degree 0..=3 Spherical Harmonics (`16` RGB coefficients), $O(N)$ linear-time 32-bit IEEE float-to-sortable-uint radix sort (`radix_sort_splat_depth_keys`), and front-to-back alpha-transmittance compositing depth-tested against the opaque `VisBuffer` with early termination when $T < 1/255$.

3. **Portable Vendor-Free WGSL Super-Resolution (`ForeplaySR` — `#313`):**
   - [`ForeplaySrUpscaler`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/gpu_visbuf_3dgs_sr.rs#L3552) + [`FOREPLAY_SR_WGSL`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/gpu_visbuf_3dgs_sr.rs#L3307) upscaling `50%..75%` render resolution to `100%` output across all WebGPU/Metal/Vulkan/DX12/SexOS targets with zero proprietary SDK lock-in.
   - Integrates Halton `(2, 3)` sub-pixel jitter (`halton_jitter_2_3`), Karis reversible tonemapping, 4×4 Lanczos-2 sub-pixel reconstruction, motion-vector reprojection, YCoCg 3×3 neighborhood variance AABB clipping (`rgb_to_ycocg` / `ycocg_to_rgb`), and post-accumulation RCAS sharpening.

---

## 2. Architecture & Data-Flow Specification

```
  [GpuMeshletCullDesc[]] + [Prev Hi-Z Pyramid]
                 │
                 ▼  Pass 1: cs_cull_meshlets_hiz (@workgroup_size(64,1,1))
   Frustum 6-Plane + Normal Cone + Hi-Z Mip Test
                 │  atomicAdd -> GpuCullIndirectHeader + GpuIndirectDrawIndexedArgs[]
                 ▼
  [Single draw_indirect] vs_visbuf_raster / fs_visbuf_raster
   Depth32Float Z-Test -> Rg32Uint 64-bit VisBuffer (depth_bits, instance[14]|meshlet[12]|prim[6])
                 │
                 ▼  Pass 2: cs_resolve_visbuffer_pbr (@workgroup_size(8,8,1))
   12.28 KiB .fntc FP16 MLP -> var<workgroup> (unpack2x16float)
   Analytic Barycentrics + Analytic ddx/ddy UV + Cook-Torrance GGX PBR (0% pixel overdraw)
                 │
                 ▼  VisBuffer HDR RGBA + Normalized Depth [0, 1]
  [GaussianSplat3D[]] ──► cs_project_3dgs_splats (Sigma_2D + 0.3I, SH Deg-3, Sortable u32 Key)
                 │             └──► O(N) 4-pass 8-bit LSD Radix Sort (front-to-back)
                 ▼
  cs_composite_3dgs_visbuf (T_i = prod(1 - alpha_j), Skip if splat.ndc_z > vis_depth, Break T < 1/255)
                 │
                 ▼  50%..75% Render-Resolution Composite HDR + Motion Vectors
  ForeplaySrUpscaler (FOREPLAY_SR_WGSL)
   1. cs_foreplay_sr_taau: Halton(2,3) + Lanczos-2 + MV Reproject + YCoCg 3x3 Variance AABB Clip -> History
   2. cs_foreplay_sr_rcas: Contrast-Adaptive Sharpening -> Final 100% Display HDR RGBA
```

### 2.1 Subsystem 1: GPU-Driven VisBuffer Cull, Raster & Material Resolve (`#166–#172`)

| Component | Byte Stride / Budget | Key Responsibility |
| :--- | :--- | :--- |
| `GpuMeshletCullDesc` | `96 B` (`#[repr(C)]`, 16 B aligned) | World bounding sphere, normal cone axis/cutoff, AABB bounds, indirect draw & meshlet IDs. |
| `GpuIndirectDrawIndexedArgs` | `20 B` | Standard hardware indirect draw arguments (`index_count`, `instance_count`, `first_index`, `base_vertex`, `first_instance`). |
| `GpuDispatchIndirectArgs` | `12 B` | Compute `DispatchIndirect` triple emitted atomically alongside `DrawIndirect`. |
| `GpuVisBufferTexel` | `8 B` (`64-bit`) | `(u32 depth_bits, u32 payload)` with `instance_id[14] \| meshlet_id[12] \| prim_id[6]`. |
| `GpuVisBufVertex` / `GpuVisBufInstance` | `48 B` / `112 B` | Vertex-pulled geometry attributes + per-instance transform and PBR/`.fntc` routing flags. |
| `.fntc` `var<workgroup>` MLP | `12,576 B` (`12.28 KiB <= 16 KiB`) | `wg_w0[512]`, `wg_b0[32]`, `wg_w1[2048]`, `wg_b1[32]`, `wg_w2[512]`, `wg_b2[8]` unpacked via `unpack2x16float`. |

**Design Notes & WebGPU Baseline Compliance:**
- **Uniform Control Flow:** `cs_resolve_visbuffer_pbr` completes all cooperative `fntc_mlp_packed` loads and calls `workgroupBarrier()` unconditionally before viewport bounds checks (`gid.x >= width || gid.y >= height`), guaranteeing Naga/Metal barrier uniformity.
- **Analytic `ddx`/`ddy` Derivatives in Compute:** Since compute shaders lack quad `dpdx`/`dpdy`, `cs_resolve_visbuffer_pbr` computes exact screen-space barycentric gradients $(\partial \lambda^{screen}_k / \partial x, \partial \lambda^{screen}_k / \partial y)$ in NDC and differentiates the perspective-correct quotient $A(x,y) = f(x,y)/q(x,y)$ via $w_{\text{interp}}(\partial f - A \cdot \partial q)$ for mip/anisotropic micro-detail filtering.
- **Full 32-Bit Payload Addressability:** `GpuVisBufferTexel::is_empty` keys on `depth_bits >= VISBUF_CLEAR_DEPTH_BITS` (`0x3F80_0000`, `1.0_f32`), ensuring even maximum-ID payload `(16_383, 4_095, 63)` (`0xFFFF_FFFF`) round-trips cleanly at any geometry depth `< 1.0`.
- **Zero-Overdraw Accounting:** `cs_resolve_visbuffer_pbr` increments `out_resolve_stats.pixels_shaded` strictly for non-empty `VisBuffer` texels, maintaining `pixels_shaded == visible_visbuf_texels` (`overdraw_waste_ratio == 0.0`).

### 2.2 Subsystem 2: Hybrid 3DGS + `VisBuffer` Depth-Accurate Compositor (`#253–#260`)

- **3D Covariance & EWA Jacobian Projection:**
  - `GaussianSplat3D::covariance_3d()` builds $M = R(q)\operatorname{diag}(s_x, s_y, s_z)$ and $\Sigma = M M^T$, supporting both linear scales and `.ply` log-scale + opacity-logit ingestion (`GaussianSplat3D::from_log_scales`).
  - `project_and_sort_3dgs_splats` and WGSL `cs_project_3dgs_splats` transform world-space covariances via view rotation $W$ and perspective Jacobian $J$:
    $$\Sigma_{2D} = J W \Sigma W^T J^T + \begin{pmatrix} 0.3 & 0 \\ 0 & 0.3 \end{pmatrix}$$
    The `+ 0.3 I` low-pass filter guarantees $\det(\Sigma_{2D}) > 0$ even for sub-pixel splats, yielding valid conic inverses $(a, b, c) = \Sigma_{2D}^{-1}$ and $3\sigma$ bounding radii $\lceil 3 \sqrt{\lambda_{\max}} \rceil$.
- **Degree 0..=3 Spherical Harmonics:** `eval_sh_deg3_rgb` (and `eval_sh_deg3_wgsl`) evaluates all `16` SH basis functions ($l \in \{0, 1, 2, 3\}$) with `+ 0.5` offset clamped non-negative.
- **Linear-Time $O(N)$ Depth Sort:** `float_to_sortable_u32` maps IEEE-754 `f32` view depths to monotonic `u32` keys sorted in 4 stable 8-bit LSD passes (`radix_sort_splat_depth_keys`) with zero `partial_cmp` calls.
- **Depth-Accurate VisBuffer Compositing:** `composite_3dgs_over_visbuffer` and `cs_composite_3dgs_visbuf` test `splat.ndc_z > vis_depth[pixel]` to cull splats behind solid Nanite meshlets, blend front splats via $C \mathrel{+}= T \alpha c_{\text{splat}}$, $T \mathrel{*}= (1 - \alpha)$, terminate early once $T < 1/255$, and composite surviving transmittance $T \cdot C_{\text{VisBuffer}}$ over the shaded meshlets.

### 2.3 Subsystem 3: Portable Vendor-Free `ForeplaySR` Super-Resolution (`#313`)

- **Sub-Pixel Jitter & Color Space:** `halton_jitter_2_3(frame_idx)` generates a 16-sample low-discrepancy Halton `(2, 3)` sequence in `(-0.5, +0.5)` pixel offsets; `rgb_to_ycocg` and `ycocg_to_rgb` provide lossless reversible luminance/chroma separation inside Karis-tonemapped space (`c / (1 + luma)`).
- **Two-Stage WGSL Execution (`FOREPLAY_SR_WGSL`):**
  1. `cs_foreplay_sr_taau`: Reconstructs current low-res (`50%..75%`) frame via clamped 4×4 Lanczos-2 filtering, reprojects history via scaled motion vectors, applies Salvi ray-AABB clipping against the 3×3 YCoCg neighborhood mean $\pm \gamma \sigma$ (`variance_clip_gamma`), and stores the unsharpened temporal accumulation into `ForeplaySrHistoryBuffer` (preventing temporal sharpening feedback ringing).
  2. `cs_foreplay_sr_rcas`: Applies contrast-adaptive 5-tap RCAS sharpening (`lobe = -0.1875 * sharpness * (1 - contrast)`) to the accumulated buffer for crisp final output.

---

## 3. Verification & Hardware Execution Results

All checks were executed directly on this machine after the final edit using `wgpu 30.0.2` (Apple Metal backend on macOS) and Rust `clippy` with `-D warnings`:

- **Clippy Gate:** `cargo clippy -p foreplay-render --all-targets -- -D warnings` -> **0 warnings, 0 errors** (exit code `0`).
- **Test Gate:** `cargo test -p foreplay-render -- gpu_visbuf_3dgs_sr` -> **19 passed, 0 failed** (`1.99s`).

### Test Coverage Matrix (`19 / 19` Passing)

| Test Name | Hardware Metal Executed | Key Verified Invariant |
| :--- | :--- | :--- |
| `visbuf_64bit_payload_pack_unpack_roundtrip` | CPU | Lossless `(14 \| 12 \| 6)` bit packing including `(16383, 4095, 63)` max IDs |
| `gpu_visbuf_shader_modules_validate_on_wgpu_device` | Metal `wgpu` | `GPU_VISBUF_CULL_RESOLVE_WGSL` & `GPU_VISBUF_RASTER_WGSL` compile with zero validation errors |
| `live_hardware_metal_visbuf_cull_and_zero_overdraw_resolve_matches_cpu` | Metal `wgpu` | GPU frustum/backface/Hi-Z cull + single `draw_indirect` + `.fntc`/procedural resolve (`pixels_shaded == visible_pixels`, `0.0` overdraw, matches CPU) |
| `visbuf_empty_frustum_culls_all_and_shades_zero_pixels` | Metal `wgpu` | Frustum miss culls `100%` of meshlets (`pixels_shaded == 0`) |
| `visbuf_meshlet_builder_chunks_over_64_tris_cleanly` | CPU | Splits 162-tri grid into `<= 64`-tri meshlets preserving every triangle |
| `gs3d_covariance_3d_and_2d_positive_definite` | CPU | Symmetric 3D covariance and $\det(\Sigma_{2D}) > 0$ under $+0.3 I$ filter |
| `gs3d_log_scale_and_opacity_logit_conversion` | CPU | `.ply` `exp(log_scale)` and `sigmoid(opacity_logit)` ingestion |
| `gs3d_sh_degree_3_directional_shift_and_non_negative` | CPU | View-dependent SH degree 0..=3 color variation and `>= 0` radiance clamp |
| `gs3d_radix_sort_exactness_linear_order` | CPU | Stable $O(N)$ 4-pass LSD radix sort over `float_to_sortable_u32` keys |
| `gs3d_composite_visbuffer_occlusion_front_blend_and_early_termination` | CPU | Behind-wall splats occluded by `VisBuffer`, front translucent splats blend, dense stack triggers $T < 1/255$ cutoff |
| `hybrid_3dgs_shader_validates_on_wgpu_device` | Metal `wgpu` | `HYBRID_3DGS_COMPOSITE_WGSL` compiles both `cs_project_3dgs_splats` & `cs_composite_3dgs_visbuf` |
| `live_hardware_metal_3dgs_projection_execution` | Metal `wgpu` | GPU `cs_project_3dgs_splats` execution matches CPU EWA projection & SH RGB |
| `live_hardware_metal_hybrid_3dgs_composite_parity` | Metal `wgpu` | GPU `cs_composite_3dgs_visbuf` matches CPU composite within `< 1e-4` |
| `foreplaysr_halton_jitter_bounds_and_ycocg_bijection` | CPU | Halton `(2,3)` sequence bounded in `(-0.5, 0.5)` and lossless RGB <-> YCoCg |
| `foreplaysr_ycocg_disocclusion_anti_ghosting_clamp` | CPU | YCoCg 3×3 neighborhood variance AABB clamp eliminates ghost trails when bright object vanishes |
| `foreplaysr_rcas_sharpens_contrast_without_overshoot` | CPU | RCAS increases feature peak contrast without negative overshoot |
| `foreplaysr_shader_validates_on_wgpu_device` | Metal `wgpu` | `FOREPLAY_SR_WGSL` compiles both `cs_foreplay_sr_taau` & `cs_foreplay_sr_rcas` |
| `live_hardware_metal_foreplaysr_taau_rcas_parity` | Metal `wgpu` | Live 2-frame motion-compensated `48x48 -> 64x64` GPU TAAU+RCAS matches CPU within `< 1e-3` |
| `end_to_end_visbuf_plus_3dgs_plus_foreplaysr_metal_pipeline` | Metal `wgpu` | Full chained `32x32` VisBuffer -> 3DGS composite -> `2x` `ForeplaySR` `64x64` output on Apple Metal |
