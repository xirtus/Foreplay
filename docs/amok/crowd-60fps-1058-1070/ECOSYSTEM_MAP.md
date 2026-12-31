# Ecosystem Map — Wave 6 (`crowd-60fps-1058-1070`)

## Owning Crate & Runtime Boundary
- **Crate:** `crates/foreplay-people` (`MPL-2.0`, `#![forbid(unsafe_code)]`, `wgpu::Limits::default()` with opt-in `SHADER_F16` & `TIMESTAMP_QUERY`).
- **Zero Forbidden Overlaps:** Did NOT edit `Cargo.toml`, `Cargo.lock`, `jiggle.rs`, `jiggle_gpu.rs`, `shaders/jiggle.wgsl` (`PR #1191`), `attire.rs`, `wardrobe.rs` (`PR #1071`), `foreplay-showcase/` (`PR #1215`), or `foreplay-render/` (`PR #1227`).

## Single-Encoder Zero-Copy Dataflow (`100` Simultaneous People)
1. **Host Upload (Once per Frame):**
   - `MovingMusclesBatchGpu::prepare_frame`: `1,094,464 B` (`100p x 222` `BoneAffine` + `100p x 288 B` `PersonReadCtrl` + `64 B` uniform).
   - `ResidentFleshBatchGpu::prepare_frame_from_gpu_affines`: `4,848 B` (`100p x 48 B` `ResFrameCtrl` + `48 B` uniform; **zero CPU muscle upload**, **zero duplicate bone upload**).
   - `CrowdClothLodBatchGpu::prepare_step`: `54,528 B` (`100p x 17` capsules + uniforms; **zero wrap bone upload**).
2. **ONE `wgpu::CommandEncoder` -> ONE `queue.submit()`:**
   - **Stage 1 (`muscles_gpu.rs`):** `muscles_read_step` -> `muscles_project_tension` -> writes `thick_buf`, `tense_buf` (`0.295 ms`).
   - **Stage 2 (`flesh_gpu.rs` + `flesh_resident.wgsl`):**
     - Pass 0 `res_pack_affines` (`4/8` SB, `0 B` SRAM): reads `muscles.bone_affines_buffer()` + `muscles.pctrl_buffer()` -> writes `duals_buf` (`DualBone16`) + `fctrl.root_t`.
     - Passes 1–3 (`res_solve`, `res_reconstruct`, `res_hang`, `8/8` SB): reads `muscles.thick_buffer()` + `muscles.tense_buffer()` + `duals_buf` -> writes `1,843,900` deformed flesh verts (`0.916 ms`).
   - **Stage 3 (`cloth_lod_gpu.rs` + `nedo_gpu.rs` + `nedo_v2_gemm_f16.wgsl` + `cloth_lod_wrap.wgsl`):**
     - Hero (`20` people): `NedoClothBatchGpu::encode_step` (4 rounds real `NEDO0001`, `BM=64, BN=32, BK=32` `SHADER_F16` GEMM in `6,144 B` SRAM + `3.15 MB` SLC-resident `vec4<f16>` `tmp_mlp` + 16-sweep early-out capsule SDF -> `12.709 ms`).
     - Wrap (`80` people): `cloth_lod_wrap` (`5/8` SB, `0 B` SRAM) reads `muscles.bone_affines_buffer()` + `muscles.pctrl_buffer()` zero-copy + 32-sweep early-out 17-capsule SDF (`0.194 ms`).
3. **Downstream Consumers:**
   - `foreplay-render` / `foreplay-showcase` can bind `flesh.positions_buffer()`, `cloth_lod.hero_positions_buffer()`, and `cloth_lod.wrap_positions_buffer()` directly as GPU vertex buffers without any CPU readback.
   - Note: when `use_pctrl == true` with non-identity `place`, `wrap_positions_buffer()` is in world space while `hero_positions_buffer()` remains in local pose space (documented on `CrowdClothLodBatchGpu::prepare_step`).
