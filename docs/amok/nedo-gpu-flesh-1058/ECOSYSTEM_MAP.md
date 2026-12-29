# Ecosystem Map — `nedo-gpu-flesh-1058`

| In-House Asset / Crate | How Wave 5 Reuses & Integrates It |
|---|---|
| `foreplay-drape` (`xirtus/savile` @ `c9202781`, MPL-2.0) | Consumes `NedoNet::from_bytes`, `as_flat_weights()` (`113,574` params), `MeshGraph::from_cloth`, `NedoHistory`, `Sewn`, `Fabric`, and `energy_and_grad` / `forward_into` as live CPU parity oracles without modifying `Cargo.toml` or `savile`. |
| `nedo_weights_v2.bin` (`454,328 B`, Colab T4 600-step v2) | Loaded directly onto GPU in `NedoNetGpu` & `NedoClothBatchGpu` (off-git local artifact; CI-safe graceful skip / deterministic fallback). |
| `foreplay-anatomy` (`AnatomyAsset::capsules()`) | Reuses the existing `17` `#[repr(C)]` `Capsule` crowd primitives (`816 B/person`) anchored to `name_id` bones for O(1) analytic GPU body-cloth SDF collision (zero BVH!). |
| `foreplay-people::dual_pack` (`DualBone16`, `16 B/bone`) | Wired directly into `ResidentFleshBatchGpu` bone upload & WGSL `decode_dual16` (cuts bone upload `2×`, `86×` vs legacy `30.6 MB`). |
| `foreplay-people::flesh_lod` (`FleshLodPlan` / `LodTier`) | Wired natively into `ResidentFleshBatchGpu::step_mats_lod` & `flesh_resident.wgsl` so distant/idle crowd members run 60 Hz/0 Hz and skip `res_hang` on GPU. |
| `foreplay-people::jiggle_modal_gpu` (`create_headless_device`, `make_pipe`, `PersonTensionMap`) | Reused verbatim by `muscles_gpu.rs` and `nedo_gpu.rs` — zero duplicated `wgpu` boilerplate. |
| `foreplay-showcase::play::flesh` (`GameFleshBatch`) | Upgraded with `step_laid_lod` and verified against `DualBone16` upload bounds. |
