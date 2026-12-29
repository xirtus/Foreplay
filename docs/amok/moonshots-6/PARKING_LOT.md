# Parking Lot & Deferred Items — 6 Moonshots (`gemini/amok-6-moonshots`)

- **M1 Site 3 (`TesseraVisBufGpuDriven`, `viewport_3d.rs:3067`):** Has live `composite_texture()` + `render_frame_gpu_only()`, but `main.rs:650,1022` gates on `gpu_driven_tex_set` and hardcodes CPU-copy receipt text (`main.rs:666,674,776`). Left untouched cleanly rather than breaking host receipts.
- **M2 (`patches/wgpu-core-elide-empty-prepass.patch`):** Verified via `patch --dry-run -p1` (`7/7` files, `0` fuzz/offset) against cached `wgpu-core 30.0.2`. Kept as opt-in patch rather than silently mutating `Cargo.lock`; opt-in `[patch.crates-io]` instructions are in `M2_WGPU_PREPASS_REPORT.md`.
- **M3 (`direct_pipeline.rs`) & M5 (`frame_upload_arena.rs`):** Exported from `foreplay-sim` / `foreplay-core` ready for caller adoption; live `SimWorld` / `queue.write_buffer` call-site migrations are separate follow-up waves to avoid colliding with `#1056`/`#992`.
- **M4 residual P2 notes (non-blocking):** same-file `Range<usize>` struct still suppresses `[app.nodes.clone()]`; `_cond_checks_dirty_state` regex can match compound `if !ctx.is_ready() || state.preset == preset`.
- **Pending GitHub Actions CI (`pr-ci`):** Pushing `gemini/amok-6-moonshots` runs full cross-crate Linux CI without contending on the 16 GiB Mac `/tmp/foreplay_cargo.lock`.
