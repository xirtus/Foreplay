# Ecosystem Map — `xray-948-wave3`

| In-House Primitive / Tool | How Wave 3 Wires & Amplifies It |
|---|---|
| `foreplay_core::frame_upload_arena::FrameUploadArena` (landed in `#1175` M5, previously 0 callers) | Wired directly into `foreplay-render::gpu_scratch::GpuStagingRing` and `UnifiedSceneRenderer` to collapse per-frame staging writes to `<= 1` `queue.write_buffer` + coalesced `copy_buffer_to_buffer` blit. |
| `foreplay_sim::direct_pipeline::CachedSystemRunner` (landed in `#1175` M3, previously 0 callers) | Wired across all 4 production `Schedule::run` worlds (`FluidEcsWorld`, `EngineEcsWorld`, `SimWorld`, `HyperDemoWorld`) with bit-exact digest parity. |
| `foreplay_editor::TesseraGpuDrivenViewState::{composite_texture, render_frame_gpu_only}` (already built, previously unused by `viewport_3d.rs`) | Wired into `draw_tessera_gpu_driven_viewport` + `tessera_eframe_host` for 0-readback native `egui::TextureId` presentation. |
| `foreplay_render::GroundDeformField` (`mst_ground_system.rs`) | Upgraded with O(1) converged fast-path, partial-row `write_texture`, and `pub fn cells(&self)` ready for `#1055` G7 once `#1215` merges. |
| `scripts/frame_call_xray_v2.py` & `.github/workflows/xray-ratchet.yml` | Re-run before & after Wave 3 to prove exact workspace-wide reductions in pass splits, submits, error scopes, `1x1x1` dispatches, and hot clones. |
