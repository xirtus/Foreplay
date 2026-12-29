# Ecosystem Map — 6 Moonshots (`#948`)

- **Reused Crates & Tools:**
  - `foreplay-core` (`MPL-2.0`): pure-Rust shared primitives (hosts `FrameUploadArena` so all 28 crates can reuse it with zero `wgpu` dependency).
  - `foreplay-sim` (`MPL-2.0`): hosts `direct_pipeline!` generalizing `CausalEcsWorld`'s `1.50×` direct-dispatch win (PR `#1163`).
  - `foreplay-editor` (`MPL-2.0`): `egui-wgpu` native texture presentation probe for `viewport_3d.rs` (`L2788, L2906, L2984`).
  - `scripts/frame_call_xray.py` & `.github/workflows/xray-ratchet.yml` (PR `#1163`): baseline scanner compared directly against `frame_call_xray_v2.py`.
  - `scripts/handover.py`: fleet coordination CLI hardened against phantom `/tmp/wt-*` local-only handovers.
  - Cached `~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/wgpu-core-30.0.2`: exact upstream source verified for `M2` patch dry-run.
- **Explicitly Untouched:** `rays_house/` (`#992`), `foreplay-render` (`#1056`/`#992`), `causal_ecs.rs` (PR `#1163`), `Cargo.toml`, 3D model shapes (Claude Dec 31), Colab `pixsoma-cine-t4`.
