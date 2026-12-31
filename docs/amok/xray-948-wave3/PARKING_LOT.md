# Honest Parking Lot & Residual Risks — `xray-948-wave3`

Final fresh `GAP_AUDITOR` returned **`VERDICT: SHIP (0 P0 / 0 P1)`**. The following P2 items are honestly parked for follow-up waves:

1. **Two Stale Prose/Metadata Strings (`P2-R1`, `P2-R2`):**
   - `crates/foreplay-render/src/rays_house/haar_nrc.rs:521-522` doc comment still mentions `sample_count.div_ceil(64)` for `cs_hash_update` (live code & both dispatch sites run race-free `4` workgroups x `16` bucket-sharded lanes).
   - `crates/foreplay-editor/src/main.rs:773` `zero_copy.basis` receipt string for `ViewMode3D::TesseraVisBuf` still mentions a frame-0 CPU copy even though `viewport_3d.rs` now runs frame-0 zero-copy (`0` readbacks).
2. **Targeted Regression Tests for Two Hardened Edge Cases (`P2-R3`):**
   - Add dedicated unit assertions for duplicate `stable_instance_id` eviction (`rays_house/pipeline.rs:5244-5263`) in `rays_house_pass_fusion.rs` and stamping an already-`-0.35 m`-clamped cell (`mst_ground_system.rs:446,519`) in `staging_ring_and_ground.rs`.
3. **Interactive OS Desktop `eframe::run_native` Window Capture (`P2-P1`):**
   - Headless same-device `egui_wgpu::Renderer` host tests (`stock_host_gpu_driven_same_device_zero_copy_frames` and `stock_host_same_device_registration_measures_zero_copy_frames`) deterministically verify `0` readbacks, `> 10,000` rendered pixels, resize cleanup, and mismatched-device guards; full OS window capture remains an on-device interactive check.
4. **Cross-Pipeline FrameEncoder & `GpuStagingRing` Long Tail (`P2-PF1`, `P2-MP1` — Wave 4):**
   - Expose `RayPipeline::encode_pre_tonemap_into_encoder` so `UnifiedSceneRenderer` can fuse RaysHouse directly into its shared `FrameEncoder` (eliminating the last inter-pipeline submit boundary) and route RaysHouse per-frame uniform uploads + MultiMesh/`.gdshader` writes through `GpuStagingRing`.
   - Wire `foreplay-showcase/src/render.rs:2924-2941` (`#1055` G7) to call `GroundDeformField::cells()` directly once `PR #1215` merges (kept untouched here for zero merge collision).
5. **Hardware Note:**
   - All headless `wgpu` tests & `--release` ECS benchmarks were verified live on **Apple M5 (Metal UMA)**. x17 RTX 3070 / Vulkan timing baselines wait on `#958`.
6. **Intentional Skip (`SKIP_OBLIGATION`):**
   - Legacy `WGSL_HAAR_NRC_TRAIN_COMPUTE` constant (`haar_nrc.rs:470-480`) is retained purely for legacy regression tests and is no longer dispatched in production or `dispatch_wgpu_train`.
